"""Decode-time PMI debiasing, occupied-code constrained beam search,
reverse SID->members resolution, eligibility filtering, and cheap generation baselines (§3.4, §4.3, §5.1).
"""
from __future__ import annotations

import time
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .data_utils import duckdb_connect, get_device, normalize_path
from .vocab import BOS, K, MAKE_REQ_TOK, VocabSpec


class ReverseIndex:
    """Sorted reverse SID -> member players index for open-vocabulary resolution."""

    def __init__(self, sid_df: pd.DataFrame, pop: Mapping[int, float], k: int = K) -> None:
        self.k = int(k)
        c1 = sid_df["c1"].to_numpy(dtype=np.int64)
        c2 = sid_df["c2"].to_numpy(dtype=np.int64)
        c3 = sid_df["c3"].to_numpy(dtype=np.int64)
        keys = c1 * (self.k * self.k) + c2 * self.k + c3
        uids = sid_df["uid_id"].to_numpy(dtype=np.int64)

        order = np.argsort(keys, kind="stable")
        self.keys = keys[order]
        self.uids = uids[order]
        self.pop_arr = pd.Series(self.uids).map(pd.Series(pop)).fillna(0.0).to_numpy(dtype=np.float64)

        uk, idx, cnt = np.unique(self.keys, return_index=True, return_counts=True)
        self.occ_keys = uk
        self.occ_sizes = cnt
        self.occ_pop = np.add.reduceat(self.pop_arr, idx)
        self.size_of: dict[int, int] = dict(zip(uk.tolist(), cnt.tolist()))
        self.pop_of: dict[int, float] = dict(zip(uk.tolist(), self.occ_pop.tolist()))

        # Prefix lookup structures for occupied-code constrained beam decoding (§5.1).
        occ_c1 = uk // (self.k * self.k)
        occ_c2 = (uk // self.k) % self.k
        occ_c3 = uk % self.k
        self.occ_l1 = np.zeros(self.k, dtype=bool)
        self.occ_l1[occ_c1] = True
        self.occ_l2: dict[int, np.ndarray] = {}
        self.occ_l3: dict[tuple[int, int], np.ndarray] = {}
        for a, b, c in zip(occ_c1.tolist(), occ_c2.tolist(), occ_c3.tolist()):
            if a not in self.occ_l2:
                self.occ_l2[a] = np.zeros(self.k, dtype=bool)
            self.occ_l2[a][b] = True
            pair = (a, b)
            if pair not in self.occ_l3:
                self.occ_l3[pair] = np.zeros(self.k, dtype=bool)
            self.occ_l3[pair][c] = True

    def key(self, code: tuple[int, int, int]) -> int:
        return int(code[0]) * (self.k * self.k) + int(code[1]) * self.k + int(code[2])

    def unkey(self, key: int) -> tuple[int, int, int]:
        return (int(key) // (self.k * self.k), (int(key) // self.k) % self.k, int(key) % self.k)

    def members(self, code: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        k = self.key(code)
        lo = int(np.searchsorted(self.keys, k, side="left"))
        hi = int(np.searchsorted(self.keys, k, side="right"))
        return self.uids[lo:hi], self.pop_arr[lo:hi]


@torch.no_grad()
def score_sid_logprob(
    model: torch.nn.Module,
    prefix: Sequence[int],
    cand_sids: Sequence[tuple[int, int, int]],
    k: int = K,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Compute exact conditional log-likelihood log p_theta(c | H) = sum_l log p(c_l | H, c_<l)."""
    if not cand_sids:
        return np.zeros(0, dtype=np.float32)
    dev = get_device(device)
    vocab = VocabSpec(k=k)
    prefix_list = list(prefix)
    rows = [prefix_list + vocab.encode_sid(*sid) for sid in cand_sids]
    x = torch.as_tensor(rows, dtype=torch.long, device=dev)
    seq_len = x.shape[1]
    use_amp = dev.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp):
        logits = model(x)
    logp = torch.log_softmax(logits.float(), dim=-1)
    b = torch.arange(x.shape[0], device=dev)
    scores = (
        logp[b, seq_len - 4, x[:, seq_len - 3]]
        + logp[b, seq_len - 3, x[:, seq_len - 2]]
        + logp[b, seq_len - 2, x[:, seq_len - 1]]
    )
    return scores.cpu().numpy()


class PeerGenDecoder:
    """3-level beam decoder with PMI debiasing and occupied-code constraint (§3.4, §5.1)."""

    def __init__(
        self,
        model: torch.nn.Module,
        k: int = K,
        reverse_index: ReverseIndex | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.k = int(k)
        self.vocab = VocabSpec(k=self.k)
        self.rev = reverse_index
        self.dev = get_device(device or next(model.parameters()).device)

        s1, s2, s3 = self.vocab.s1, self.vocab.s2, self.vocab.s3
        with torch.no_grad():
            lg1 = self.model(torch.tensor([[BOS, MAKE_REQ_TOK]], device=self.dev))[0, -1]
            self.u1 = torch.log_softmax(lg1[s1 : s1 + self.k].float(), dim=-1)

            x2 = torch.tensor([[BOS, MAKE_REQ_TOK, s1 + c] for c in range(self.k)], device=self.dev)
            self.u2 = torch.log_softmax(self.model(x2)[:, -1, s2 : s2 + self.k].float(), dim=-1)
        self.u3_cache: dict[tuple[int, int], torch.Tensor] = {}

    @torch.no_grad()
    def _uncond_l3(self, pairs: list[tuple[int, int]]) -> torch.Tensor:
        s1, s2, s3 = self.vocab.s1, self.vocab.s2, self.vocab.s3
        missing = [p for p in pairs if p not in self.u3_cache]
        if missing:
            x = torch.tensor(
                [[BOS, MAKE_REQ_TOK, s1 + a, s2 + b] for a, b in missing],
                device=self.dev,
            )
            lp = torch.log_softmax(self.model(x)[:, -1, s3 : s3 + self.k].float(), dim=-1)
            for p, row in zip(missing, lp):
                self.u3_cache[p] = row
        return torch.stack([self.u3_cache[p] for p in pairs], dim=0)

    @torch.no_grad()
    def decode(
        self,
        prefix: Sequence[int],
        topn: int = 100,
        lam: float = 0.0,
        b1: int = 96,
        keep: int | None = None,
        constrain_occupied: bool = True,
    ) -> list[tuple[tuple[int, int, int], float]]:
        """Beam-decode top-N Semantic ID triples with optional PMI debiasing & occupied constraint."""
        s1, s2, s3 = self.vocab.s1, self.vocab.s2, self.vocab.s3
        k = self.k
        b1_eff = min(b1, k)
        keep_eff = keep or topn * 4
        prefix_list = list(prefix)

        x = torch.tensor([prefix_list], dtype=torch.long, device=self.dev)
        lp1 = torch.log_softmax(self.model(x)[0, -1, s1 : s1 + k].float(), dim=-1)
        if lam != 0.0:
            lp1 = lp1 - lam * self.u1
        if constrain_occupied and self.rev is not None:
            mask1 = torch.as_tensor(self.rev.occ_l1, device=self.dev)
            lp1 = lp1.masked_fill(~mask1, -1e9)
            b1_eff = min(b1_eff, int(mask1.sum().item()))
        if b1_eff == 0:
            return []

        v1, i1 = lp1.topk(b1_eff)
        seqs2 = torch.tensor(
            [prefix_list + [s1 + int(c)] for c in i1.tolist()],
            dtype=torch.long,
            device=self.dev,
        )
        lp2 = torch.log_softmax(self.model(seqs2)[:, -1, s2 : s2 + k].float(), dim=-1)
        if lam != 0.0:
            lp2 = lp2 - lam * self.u2[i1]
        if constrain_occupied and self.rev is not None:
            empty = np.zeros(k, dtype=bool)
            mask2 = torch.as_tensor(
                np.stack([self.rev.occ_l2.get(int(c), empty) for c in i1.tolist()]),
                device=self.dev,
            )
            lp2 = lp2.masked_fill(~mask2, -1e9)

        tot2 = v1[:, None] + lp2
        n_keep = min(keep_eff, tot2.numel())
        if constrain_occupied and self.rev is not None:
            n_valid2 = int((tot2 > -1e8).sum().item())
            n_keep = min(n_keep, n_valid2)
        if n_keep == 0:
            return []

        vv2, ii2 = tot2.reshape(-1).topk(n_keep)
        bc1 = [int(i1[int(j) // k]) for j in ii2.tolist()]
        bc2 = [int(j) % k for j in ii2.tolist()]

        seqs3 = torch.tensor(
            [prefix_list + [s1 + a, s2 + b] for a, b in zip(bc1, bc2)],
            dtype=torch.long,
            device=self.dev,
        )
        lp3 = torch.log_softmax(self.model(seqs3)[:, -1, s3 : s3 + k].float(), dim=-1)
        if lam != 0.0:
            lp3 = lp3 - lam * self._uncond_l3(list(zip(bc1, bc2)))
        if constrain_occupied and self.rev is not None:
            empty = np.zeros(k, dtype=bool)
            mask3 = torch.as_tensor(
                np.stack([self.rev.occ_l3.get((a, b), empty) for a, b in zip(bc1, bc2)]),
                device=self.dev,
            )
            lp3 = lp3.masked_fill(~mask3, -1e9)

        tot3 = vv2[:, None] + lp3
        n_out = min(topn, tot3.numel())
        if constrain_occupied and self.rev is not None:
            n_valid3 = int((tot3 > -1e8).sum().item())
            n_out = min(n_out, n_valid3)
        if n_out == 0:
            return []

        vv3, ii3 = tot3.reshape(-1).topk(n_out)
        out: list[tuple[tuple[int, int, int], float]] = []
        for sc, j in zip(vv3.tolist(), ii3.tolist()):
            bidx, c3 = j // k, j % k
            out.append(((bc1[bidx], bc2[bidx], c3), float(sc)))
        return out


def resolve_candidates(
    src_uid: int,
    codes: Sequence[tuple[int, int, int]],
    rev_index: ReverseIndex,
    scorer_fn: Callable[[int, np.ndarray], np.ndarray],
    friends: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    mcap: int = 5000,
    rng: np.random.Generator | None = None,
    kmax: int = 7000,
    tgt_uid: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float | int | bool]]:
    """Expand decoded SID codes through ReverseIndex, filter ineligible users, and rank."""
    rng = rng or np.random.default_rng(0)
    cand_parts: list[np.ndarray] = []
    pop_parts: list[np.ndarray] = []
    cidx_parts: list[np.ndarray] = []

    for ci, code in enumerate(codes):
        mem, mp = rev_index.members(code)
        if len(mem) == 0:
            continue
        if len(mem) > mcap:
            pick = rng.choice(len(mem), size=mcap, replace=False)
            mem, mp = mem[pick], mp[pick]
        cand_parts.append(mem)
        pop_parts.append(mp)
        cidx_parts.append(np.full(len(mem), ci, dtype=np.int64))

    if not cand_parts:
        empty = np.zeros(0, dtype=np.int64)
        return (
            {"head": empty, "codeorder+head": empty, "codeorder+pop": empty},
            {"pool": 0, "tgt_in_pool": False},
        )

    cand = np.concatenate(cand_parts)
    cpop = np.concatenate(pop_parts)
    cidx = np.concatenate(cidx_parts)

    ok = cand != int(src_uid)
    if friends is not None and len(friends) > 0:
        ok &= ~np.isin(cand, friends)
    if active_mask is not None:
        in_bounds = cand < len(active_mask)
        act = np.zeros(len(cand), dtype=bool)
        act[in_bounds] = active_mask[cand[in_bounds]]
        ok &= act

    cand, cpop, cidx = cand[ok], cpop[ok], cidx[ok]
    tgt_in = bool(tgt_uid is not None and (cand == int(tgt_uid)).any())
    diag: dict[str, float | int | bool] = {"pool": int(len(cand)), "tgt_in_pool": tgt_in}
    if len(cand) == 0:
        return {"head": cand, "codeorder+head": cand, "codeorder+pop": cand}, diag

    scores = np.asarray(scorer_fn(int(src_uid), cand), dtype=np.float64)
    rankings = {
        "head": cand[np.argsort(-scores, kind="stable")][:kmax],
        "codeorder+head": cand[np.lexsort((-scores, cidx))][:kmax],
        "codeorder+pop": cand[np.lexsort((-cpop, cidx))][:kmax],
    }
    if tgt_in and tgt_uid is not None:
        j = int(np.where(cand == int(tgt_uid))[0][0])
        diag["pct_head"] = float((scores > scores[j]).mean())
        diag["pct_pop"] = float((cpop > cpop[j]).mean())
        diag["tgt_code_rank"] = int(cidx[j])
    return rankings, diag


def make_cheap_generators(
    rev_index: ReverseIndex,
    topn: int = 100,
) -> dict[str, object]:
    """Construct Popularity, epsilon-greedy, Uniform random, and pop-sampling generators."""
    order = np.argsort(-rev_index.occ_pop)
    n_occ = len(rev_index.occ_keys)
    n_emit = min(topn, n_occ)
    pop_codes = [rev_index.unkey(int(k)) for k in rev_index.occ_keys[order[:n_emit]]]
    occ = rev_index.occ_keys
    probs = rev_index.occ_pop / max(float(rev_index.occ_pop.sum()), 1.0)

    def popularity_gen(src: int, hist: Sequence[int], rng: np.random.Generator) -> list[tuple[int, int, int]]:
        return list(pop_codes)

    def uniform_gen(src: int, hist: Sequence[int], rng: np.random.Generator) -> list[tuple[int, int, int]]:
        picks = rng.choice(n_occ, size=n_emit, replace=False)
        return [rev_index.unkey(int(k)) for k in occ[picks]]

    def eps_greedy_gen(eps: float):
        n_rand = int(round(eps * n_emit))

        def _gen(src: int, hist: Sequence[int], rng: np.random.Generator) -> list[tuple[int, int, int]]:
            rnd = [rev_index.unkey(int(k)) for k in occ[rng.choice(n_occ, size=n_rand, replace=False)]] if n_rand > 0 else []
            rnd_set = set(rnd)
            head = [c for c in pop_codes if c not in rnd_set][: n_emit - len(rnd)]
            return head + rnd

        return _gen

    def pop_sampling_gen(src: int, hist: Sequence[int], rng: np.random.Generator) -> list[tuple[int, int, int]]:
        n_pos = int((probs > 0).sum())
        if n_pos >= n_emit:
            picks = rng.choice(n_occ, size=n_emit, replace=False, p=probs)
            return [rev_index.unkey(int(k)) for k in occ[picks]]
        return list(pop_codes)

    return {
        "popularity": popularity_gen,
        "uniform": uniform_gen,
        "eps_greedy": eps_greedy_gen,
        "pop_sampling": pop_sampling_gen,
    }


def eval_fof_2hop(
    data_dir: str | os.PathLike[str],
    ev: Sequence[tuple[int, int, np.ndarray]],
    pop: Mapping[int, float],
    n_users: int,
    ks: Sequence[int] = (2000, 7000),
    directed: bool = True,
) -> dict[str, float]:
    """Evaluate 2-hop Friend-of-Friend heuristic with directed or symmetric adjacency (§4.3)."""
    t0 = time.time()
    srcs = sorted({int(u) for u, _, _ in ev})
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="fof")
    try:
        con.execute("CREATE OR REPLACE TABLE ss AS SELECT UNNEST(?) AS u", [srcs])
        if directed:
            fr_df = con.execute(
                f"SELECT g.uid_id AS a, g.friend_id AS b "
                f"FROM read_parquet('{root}/graph_snapshot.parquet') g "
                f"SEMI JOIN ss ON g.uid_id = ss.u WHERE g.friend_id > 0"
            ).df()
        else:
            fr_df = con.execute(
                f"SELECT g.uid_id AS a, g.friend_id AS b "
                f"FROM read_parquet('{root}/graph_snapshot.parquet') g "
                f"SEMI JOIN ss ON g.uid_id = ss.u WHERE g.friend_id > 0 "
                f"UNION ALL "
                f"SELECT g.friend_id AS a, g.uid_id AS b "
                f"FROM read_parquet('{root}/graph_snapshot.parquet') g "
                f"SEMI JOIN ss ON g.friend_id = ss.u WHERE g.uid_id > 0"
            ).df()
        friends = {int(k): v.to_numpy(dtype=np.int64) for k, v in fr_df.groupby("a")["b"]}
        one_hop = sorted({int(x) for u in srcs for x in friends.get(u, [])})
        if one_hop:
            con.execute("CREATE OR REPLACE TABLE ff AS SELECT UNNEST(?) AS f", [one_hop])
            if directed:
                nb_df = con.execute(
                    f"SELECT g.uid_id AS f, g.friend_id AS b "
                    f"FROM read_parquet('{root}/graph_snapshot.parquet') g "
                    f"SEMI JOIN ff ON g.uid_id = ff.f "
                    f"WHERE g.friend_id > 0 AND g.friend_id <= {int(n_users)}"
                ).df()
            else:
                nb_df = con.execute(
                    f"SELECT f, b FROM ("
                    f"  SELECT g.uid_id AS f, g.friend_id AS b "
                    f"  FROM read_parquet('{root}/graph_snapshot.parquet') g SEMI JOIN ff ON g.uid_id = ff.f "
                    f"  UNION ALL "
                    f"  SELECT g.friend_id AS f, g.uid_id AS b "
                    f"  FROM read_parquet('{root}/graph_snapshot.parquet') g SEMI JOIN ff ON g.friend_id = ff.f"
                    f") t WHERE b > 0 AND b <= {int(n_users)}"
                ).df()
            nb_map = {int(k): v.to_numpy(dtype=np.int64) for k, v in nb_df.groupby("f")["b"]}
        else:
            nb_map = {}
    finally:
        con.close()

    kmax = max(ks)
    hit = {k: 0 for k in ks}
    hit_ne = {k: 0 for k in ks}
    hit_all = 0
    hit_all_12 = 0
    sizes: list[int] = []
    n_nonempty = 0

    for u, d, _ in ev:
        u, d = int(u), int(d)
        fr = friends.get(u)
        if fr is None or len(fr) == 0:
            sizes.append(0)
            continue
        parts = [nb_map[int(f)] for f in fr if int(f) in nb_map]
        if not parts:
            sizes.append(0)
            continue
        cand, common = np.unique(np.concatenate(parts), return_counts=True)
        hit_all_12 += int((cand == d).any() or (fr == d).any())
        ok = (cand != u) & ~np.isin(cand, fr)
        cand, common = cand[ok], common[ok]
        sizes.append(len(cand))
        if len(cand) == 0:
            continue
        n_nonempty += 1
        cp = np.array([pop.get(int(x), 0.0) for x in cand], dtype=np.float64)
        ranked = cand[np.lexsort((-cp, -common))][:kmax]
        hit_all += int((cand == d).any())
        for k in ks:
            h = int((ranked[:k] == d).any())
            hit[k] += h
            hit_ne[k] += h

    n = max(len(ev), 1)
    sz = np.asarray(sizes, dtype=np.float64)
    ne = sz > 0
    out: dict[str, float] = {
        "nonempty_share": n_nonempty / n,
        "mean_size_nonempty": float(sz[ne].mean()) if ne.any() else 0.0,
        "hit_all_2hop": hit_all / n,
        "hit_all_1or2hop": hit_all_12 / n,
        "elapsed_s": time.time() - t0,
    }
    for k in ks:
        out[f"Hit@{k}"] = hit[k] / n
        out[f"Hit@{k}|nonempty"] = hit_ne[k] / max(n_nonempty, 1)
    return out
