"""Baseline models and scorers: Popularity (fair), Adamic-Adar, BPR-MF, Two-Tower,
LightGCN, GraFRank (req/surv), FROG (req/surv), and SASRec-SID / HSTU-SID.
"""
from __future__ import annotations

import os
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_utils import build_dpo_pairs, duckdb_connect, get_device, normalize_path
from .vocab import K

DIM = 32


def fair_pop_scorer(
    data_dir: str | os.PathLike[str],
    cutoff: Mapping[int, float],
) -> Callable[[int, np.ndarray], list[int]]:
    """Leak-free popularity: count acceptances strictly before each anchor's cutoff timestamp."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="fairpop")
    try:
        ack_file = os.path.join(str(data_dir), "events_l1", "ack.parquet")
        src = (
            f"read_parquet('{root}/events_l1/ack.parquet')"
            if os.path.exists(ack_file)
            else f"read_parquet('{root}/events_l1/*.parquet')"
        )
        adf = con.execute(
            f"SELECT dst_id, EPOCH(ts) AS te FROM {src} WHERE etype_id = 2 AND dst_id > 0"
        ).df()
    finally:
        con.close()

    ack_times = {int(k): np.sort(v.to_numpy(dtype=np.float64)) for k, v in adf.groupby("dst_id")["te"]}
    empty = np.zeros(0, dtype=np.float64)

    def score_fn(u: int, cand: np.ndarray) -> list[int]:
        tc = float(cutoff.get(int(u), 1e18))
        return [int(np.searchsorted(ack_times.get(int(x), empty), tc)) for x in cand]

    return score_fn


def adamic_adar_scorer(
    edges: np.ndarray,
    pairs: np.ndarray | None = None,
) -> Callable[[int, np.ndarray], list[float]]:
    """Adamic-Adar common-neighbor heuristic over undirected snapshot (+ training pairs)."""
    nb: dict[int, set[int]] = {}
    blocks = [edges, edges[:, ::-1]]
    if pairs is not None and len(pairs) > 0:
        blocks.extend([pairs, pairs[:, ::-1]])
    for a, b in np.concatenate(blocks, axis=0):
        nb.setdefault(int(a), set()).add(int(b))
    deg = {k: len(v) for k, v in nb.items()}
    empty: set[int] = set()

    def score_fn(u: int, cand: np.ndarray) -> list[float]:
        nu = nb.get(int(u), empty)
        return [
            float(sum(1.0 / np.log(max(deg.get(z, 2), 2)) for z in (nu & nb.get(int(x), empty))))
            for x in cand
        ]

    return score_fn


class BPRMF(nn.Module):
    """Matrix factorization with sparse gradient embeddings."""

    def __init__(self, n_users: int, d: int = DIM) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_users, d, sparse=True)
        self.bias = nn.Embedding(n_users, 1, sparse=True)
        nn.init.normal_(self.emb.weight, std=0.05)
        nn.init.zeros_(self.bias.weight)

    def score(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (self.emb(u) * self.emb(v)).sum(dim=-1) + self.bias(v).squeeze(-1)


def train_bpr(
    pairs: np.ndarray,
    n_users: int,
    steps: int = 400,
    bs: int = 8192,
    lr: float = 0.05,
    max_cap: int = 8_000_000,
    device: str | torch.device | None = None,
) -> tuple[Callable[[int, np.ndarray], np.ndarray], np.ndarray, np.ndarray]:
    dev = get_device(device)
    n = min(int(n_users), max_cap)
    model = BPRMF(n).to(dev)
    opt = torch.optim.SparseAdam(model.parameters(), lr=lr)
    P = torch.from_numpy(pairs).to(dev) % n
    if len(P) > 0:
        eff_bs = min(bs, len(P))
        for _ in range(steps):
            idx = torch.randint(0, len(P), (eff_bs,), device=dev)
            b = P[idx]
            neg = torch.randint(1, max(2, n), (eff_bs,), device=dev)
            loss = -F.logsigmoid(model.score(b[:, 0], b[:, 1]) - model.score(b[:, 0], neg)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        E = model.emb.weight.detach().cpu().numpy()
        bias = model.bias.weight.detach().squeeze(-1).cpu().numpy()

    def score_fn(u: int, cand: np.ndarray) -> np.ndarray:
        c_idx = np.asarray(cand, dtype=np.int64) % n
        return E[c_idx] @ E[int(u) % n] + bias[c_idx]

    return score_fn, E, bias


class LightGCN(nn.Module):
    """2-layer LightGCN over normalized symmetric subgraph adjacency."""

    def __init__(self, n_nodes: int, edges: np.ndarray, d: int = DIM, layers: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_nodes, d)
        nn.init.normal_(self.emb.weight, std=0.05)
        idx = torch.from_numpy(np.concatenate([edges, edges[:, ::-1]], axis=0).T).long()
        deg = torch.zeros(n_nodes).scatter_add_(0, idx[0], torch.ones(idx.shape[1]))
        w = 1.0 / (deg[idx[0]].clamp(min=1.0).sqrt() * deg[idx[1]].clamp(min=1.0).sqrt())
        self.register_buffer("A", torch.sparse_coo_tensor(idx, w, (n_nodes, n_nodes)).coalesce())
        self.layers = layers

    def propagate(self) -> torch.Tensor:
        x = self.emb.weight
        out = x
        for _ in range(self.layers):
            x = torch.sparse.mm(self.A, x)
            out = out + x
        return out / (self.layers + 1)


def train_lightgcn(
    pairs: np.ndarray,
    edges: np.ndarray,
    ev: Sequence[tuple[int, int, np.ndarray]],
    steps: int = 100,
    bs: int = 4096,
    lr: float = 0.01,
    max_nodes: int = 2_000_000,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, dict[int, int], Callable[[int, np.ndarray], np.ndarray]]:
    dev = get_device(device)
    eval_nodes: set[int] = set()
    for u, _, cand in ev:
        eval_nodes.add(int(u))
        eval_nodes.update(int(x) for x in cand)
    train_nodes = sorted(set(pairs.ravel().tolist()) - eval_nodes)
    ordered = sorted(eval_nodes) + train_nodes
    keep_arr = np.asarray(ordered[:max_nodes], dtype=np.int64)
    remap = {int(u): i for i, u in enumerate(keep_arr)}
    n = max(1, len(keep_arr))

    e_sub = np.array(
        [[remap[int(a)], remap[int(b)]] for a, b in edges if int(a) in remap and int(b) in remap],
        dtype=np.int64,
    )
    if len(e_sub) == 0:
        e_sub = np.zeros((1, 2), dtype=np.int64)
    p_sub = np.array(
        [[remap[int(a)], remap[int(b)]] for a, b in pairs[:500_000] if int(a) in remap and int(b) in remap],
        dtype=np.int64,
    )
    if len(p_sub) == 0:
        p_sub = np.zeros((1, 2), dtype=np.int64)

    model = LightGCN(n, e_sub).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    P = torch.from_numpy(p_sub).to(dev)
    eff_bs = min(bs, len(P))

    for _ in range(steps):
        Z = model.propagate()
        b = P[torch.randint(0, len(P), (eff_bs,), device=dev)]
        neg = torch.randint(0, n, (eff_bs,), device=dev)
        loss = -F.logsigmoid((Z[b[:, 0]] * Z[b[:, 1]]).sum(-1) - (Z[b[:, 0]] * Z[neg]).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        Z_np = model.propagate().detach().cpu().numpy()

    def score_fn(u: int, cand: np.ndarray) -> np.ndarray:
        iu = remap.get(int(u))
        if iu is None:
            return np.zeros(len(cand), dtype=np.float32)
        idx = [remap.get(int(x), -1) for x in cand]
        scores = Z_np[[max(i, 0) for i in idx]] @ Z_np[iu]
        scores[np.array([i < 0 for i in idx], dtype=bool)] = -1e9
        return scores

    return Z_np, remap, score_fn


class TwoTower(nn.Module):
    def __init__(self, fdim: int, d: int = DIM) -> None:
        super().__init__()
        self.qu = nn.Sequential(nn.Linear(fdim, 128), nn.ReLU(), nn.Linear(128, d))
        self.qv = nn.Sequential(nn.Linear(fdim, 128), nn.ReLU(), nn.Linear(128, d))


def _mapped_pairs(pairs: np.ndarray, lut: Mapping[int, int], limit: int = 200_000) -> np.ndarray:
    sub = pairs[:limit]
    rows = [[lut[int(a)], lut[int(b)]] for a, b in sub if int(a) in lut and int(b) in lut]
    return np.asarray(rows, dtype=np.int64)


def train_twotower(
    pairs: np.ndarray,
    X: np.ndarray,
    lut: Mapping[int, int],
    steps: int = 400,
    bs: int = 4096,
    lr: float = 1e-3,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, Callable[[int, np.ndarray], list[float]]]:
    dev = get_device(device)
    model = TwoTower(X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    P = _mapped_pairs(pairs, lut)
    Xt = torch.from_numpy(X).to(dev)
    Pt = torch.from_numpy(P).to(dev)
    if len(Pt) > 0:
        eff_bs = min(bs, len(Pt))
        for _ in range(steps):
            b = Pt[torch.randint(0, len(Pt), (eff_bs,), device=dev)]
            qu = F.normalize(model.qu(Xt[b[:, 0]]), dim=-1)
            qv = F.normalize(model.qv(Xt[b[:, 1]]), dim=-1)
            loss = F.cross_entropy(qu @ qv.T / 0.1, torch.arange(len(b), device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        U = F.normalize(model.qu(Xt), dim=-1).cpu().numpy()
        V = F.normalize(model.qv(Xt), dim=-1).cpu().numpy()

    def score_fn(u: int, cand: np.ndarray) -> list[float]:
        iu = lut.get(int(u))
        if iu is None:
            return [-1e9] * len(cand)
        return [float(U[iu] @ V[lut[int(x)]]) if int(x) in lut else -1e9 for x in cand]

    return U, V, score_fn


class GraFRankLite(nn.Module):
    """Dual-modality (profile + behavior) neighbor-attentive encoder."""

    def __init__(self, fdim: int, n_prof: int = 14, d: int = DIM) -> None:
        super().__init__()
        self.n_prof = min(n_prof, max(1, fdim - 1))
        beh_dim = max(1, fdim - self.n_prof)
        self.f1 = nn.Linear(self.n_prof, d)
        self.f2 = nn.Linear(beh_dim, d)
        self.a1 = nn.Linear(2 * d, d)
        self.a2 = nn.Linear(2 * d, d)
        self.att = nn.Linear(d, 1)

    def encode(self, x: torch.Tensor, xnb: torch.Tensor) -> torch.Tensor:
        p = self.n_prof
        h1 = torch.tanh(self.a1(torch.cat([self.f1(x[:, :p]), self.f1(xnb[:, :p])], dim=-1)))
        h2 = torch.tanh(self.a2(torch.cat([self.f2(x[:, p:]), self.f2(xnb[:, p:])], dim=-1)))
        m = torch.stack([h1, h2], dim=1)
        w = torch.softmax(self.att(m), dim=1)
        return F.normalize((w * m).sum(dim=1), dim=-1)


def grafrank_scorer(E: np.ndarray, lut: Mapping[int, int]) -> Callable[[int, np.ndarray], list[float]]:
    def score_fn(u: int, cand: np.ndarray) -> list[float]:
        iu = lut.get(int(u))
        if iu is None:
            return [-1.0] * len(cand)
        return [float(E[iu] @ E[lut[int(x)]]) if int(x) in lut else -1.0 for x in cand]

    return score_fn


def train_grafrank(
    pairs: np.ndarray,
    X: np.ndarray,
    Xnb: np.ndarray,
    lut: Mapping[int, int],
    steps: int = 400,
    bs: int = 2048,
    lr: float = 1e-3,
    n_prof: int = 14,
    device: str | torch.device | None = None,
) -> np.ndarray:
    dev = get_device(device)
    model = GraFRankLite(X.shape[1], n_prof=n_prof).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Pt = torch.from_numpy(_mapped_pairs(pairs, lut)).to(dev)
    Xt, Nt = torch.from_numpy(X).to(dev), torch.from_numpy(Xnb).to(dev)
    if len(Pt) > 0 and len(Xt) > 0:
        eff_bs = min(bs, len(Pt))
        for _ in range(steps):
            b = Pt[torch.randint(0, len(Pt), (eff_bs,), device=dev)]
            neg = torch.randint(0, len(Xt), (eff_bs,), device=dev)
            eu = model.encode(Xt[b[:, 0]], Nt[b[:, 0]])
            ep = model.encode(Xt[b[:, 1]], Nt[b[:, 1]])
            en = model.encode(Xt[neg], Nt[neg])
            loss = -F.logsigmoid(((eu * ep).sum(-1) - (eu * en).sum(-1)) / 0.1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        E = np.concatenate(
            [model.encode(Xt[i : i + 65536], Nt[i : i + 65536]).cpu().numpy() for i in range(0, len(Xt), 65536)]
        )
    return E


def train_grafrank_surv(
    X: np.ndarray,
    Xnb: np.ndarray,
    surv_pairs_idx: np.ndarray,
    steps: int = 400,
    bs: int = 2048,
    lr: float = 1e-3,
    n_prof: int = 14,
    device: str | torch.device | None = None,
) -> np.ndarray:
    dev = get_device(device)
    model = GraFRankLite(X.shape[1], n_prof=n_prof).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Pt = torch.from_numpy(surv_pairs_idx).to(dev)
    Xt, Nt = torch.from_numpy(X).to(dev), torch.from_numpy(Xnb).to(dev)
    if len(Pt) > 0:
        eff_bs = min(bs, len(Pt))
        for _ in range(steps):
            b = Pt[torch.randint(0, len(Pt), (eff_bs,), device=dev)]
            eu = model.encode(Xt[b[:, 0]], Nt[b[:, 0]])
            ec = model.encode(Xt[b[:, 1]], Nt[b[:, 1]])
            er = model.encode(Xt[b[:, 2]], Nt[b[:, 2]])
            loss = -F.logsigmoid(((eu * ec).sum(-1) - (eu * er).sum(-1)) / 0.1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        E = np.concatenate(
            [model.encode(Xt[i : i + 65536], Nt[i : i + 65536]).cpu().numpy() for i in range(0, len(Xt), 65536)]
        )
    return E


class FROGLite(nn.Module):
    """Profile/behavior + 8-neighbor tower with interaction MLP (FROG reimplementation)."""

    def __init__(self, fdim: int, d: int = DIM) -> None:
        super().__init__()
        self.tower = nn.Sequential(nn.Linear(2 * fdim, 128), nn.ReLU(), nn.Linear(128, d))
        self.match = nn.Sequential(nn.Linear(3 * d, 64), nn.ReLU(), nn.Linear(64, 1))

    def emb(self, x: torch.Tensor, xnb: torch.Tensor) -> torch.Tensor:
        return self.tower(torch.cat([x, xnb], dim=-1))

    def logit(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.match(torch.cat([a, b, a * b], dim=-1)).squeeze(-1)


def frog_scorer(
    model: FROGLite,
    E: torch.Tensor,
    lut: Mapping[int, int],
) -> Callable[[int, np.ndarray], np.ndarray]:
    dev = E.device

    @torch.no_grad()
    def score_fn(u: int, cand: np.ndarray) -> np.ndarray:
        iu = lut.get(int(u))
        if iu is None:
            return np.zeros(len(cand), dtype=np.float32)
        idx = [lut.get(int(x), -1) for x in cand]
        good = torch.tensor([max(i, 0) for i in idx], dtype=torch.long, device=dev)
        s = model.logit(E[iu].unsqueeze(0).expand(len(cand), -1), E[good]).cpu().numpy()
        s[np.array([i < 0 for i in idx], dtype=bool)] = -1e9
        return s

    return score_fn


def train_frog(
    pairs: np.ndarray,
    X: np.ndarray,
    Xnb: np.ndarray,
    lut: Mapping[int, int],
    steps: int = 400,
    bs: int = 2048,
    lr: float = 1e-3,
    device: str | torch.device | None = None,
) -> tuple[FROGLite, torch.Tensor]:
    dev = get_device(device)
    model = FROGLite(X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Pt = torch.from_numpy(_mapped_pairs(pairs, lut)).to(dev)
    Xt, Nt = torch.from_numpy(X).to(dev), torch.from_numpy(Xnb).to(dev)
    if len(Pt) > 0 and len(Xt) > 0:
        eff_bs = min(bs, len(Pt))
        for _ in range(steps):
            b = Pt[torch.randint(0, len(Pt), (eff_bs,), device=dev)]
            neg = torch.randint(0, len(Xt), (eff_bs,), device=dev)
            eu = model.emb(Xt[b[:, 0]], Nt[b[:, 0]])
            ep = model.emb(Xt[b[:, 1]], Nt[b[:, 1]])
            en = model.emb(Xt[neg], Nt[neg])
            lp, ln = model.logit(eu, ep), model.logit(eu, en)
            loss = F.binary_cross_entropy_with_logits(
                torch.cat([lp, ln]),
                torch.cat([torch.ones_like(lp), torch.zeros_like(ln)]),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        E = torch.cat([model.emb(Xt[i : i + 65536], Nt[i : i + 65536]) for i in range(0, len(Xt), 65536)])
    return model, E


def train_frog_surv(
    X: np.ndarray,
    Xnb: np.ndarray,
    surv_pairs_idx: np.ndarray,
    steps: int = 400,
    bs: int = 2048,
    lr: float = 1e-3,
    device: str | torch.device | None = None,
) -> tuple[FROGLite, torch.Tensor]:
    dev = get_device(device)
    model = FROGLite(X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Pt = torch.from_numpy(surv_pairs_idx).to(dev)
    Xt, Nt = torch.from_numpy(X).to(dev), torch.from_numpy(Xnb).to(dev)
    if len(Pt) > 0:
        eff_bs = min(bs, len(Pt))
        for _ in range(steps):
            b = Pt[torch.randint(0, len(Pt), (eff_bs,), device=dev)]
            eu = model.emb(Xt[b[:, 0]], Nt[b[:, 0]])
            ec = model.emb(Xt[b[:, 1]], Nt[b[:, 1]])
            er = model.emb(Xt[b[:, 2]], Nt[b[:, 2]])
            loss = -F.logsigmoid(model.logit(eu, ec) - model.logit(eu, er)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        E = torch.cat([model.emb(Xt[i : i + 65536], Nt[i : i + 65536]) for i in range(0, len(Xt), 65536)])
    return model, E


def survival_pairs_idx(
    data_dir: str | os.PathLike[str],
    lut: Mapping[int, int],
    before: float | None,
    max_pairs: int = 400_000,
    multi: int = 6,
    pos_mode: str = "survive",
) -> np.ndarray:
    """Convert survival preference pairs into feature-table row indices (u, chosen, rejected)."""
    df = build_dpo_pairs(data_dir, max_pairs=max_pairs, multi=multi, before=before, pos_mode=pos_mode)
    rows = []
    for r in df.itertuples(index=False):
        u, c, j = lut.get(int(r.src_id)), lut.get(int(r.chosen)), lut.get(int(r.rejected))
        if u is not None and c is not None and j is not None:
            rows.append((u, c, j))
    return np.asarray(rows, dtype=np.int64)


# ---------------- Sequential Semantic-ID Baselines (SASRec-SID / HSTU-SID) ----------------
def sid_to_seq_tokens(c1: int, c2: int, c3: int, k: int = K) -> tuple[int, int, int]:
    """Offset SID triple to 1-indexed tokens in [1, 3*K]; 0 is PAD."""
    return (1 + int(c1), 1 + k + int(c2), 1 + 2 * k + int(c3))


class SidSeqModel(nn.Module):
    """SASRec-SID or HSTU-SID sequential model with additive 3-bank SID item embeddings."""

    def __init__(self, d: int = 64, n_layer: int = 2, kind: str = "sasrec", max_len: int = 64, k: int = K) -> None:
        super().__init__()
        self.sid_emb = nn.Embedding(1 + 3 * k, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.kind = kind
        if kind == "sasrec":
            layer = nn.TransformerEncoderLayer(
                d, 2, 4 * d, dropout=0.1, batch_first=True, norm_first=True
            )
            self.enc = nn.TransformerEncoder(layer, n_layer)
        else:
            self.uvqk = nn.ModuleList([nn.Linear(d, 4 * d) for _ in range(n_layer)])
            self.out = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layer)])
            self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layer * 2)])
        nn.init.normal_(self.sid_emb.weight, std=0.05)

    def item(self, sid3: torch.Tensor) -> torch.Tensor:
        return self.sid_emb(sid3).sum(dim=-2)

    def forward(self, seq3: torch.Tensor) -> torch.Tensor:
        seq_len = seq3.shape[1]
        x = self.item(seq3) + self.pos(torch.arange(seq_len, device=seq3.device))[None, :, :]
        if self.kind == "sasrec":
            mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=seq3.device), diagonal=1)
            return self.enc(x, mask=mask)
        for i, (uvqk, out_proj) in enumerate(zip(self.uvqk, self.out)):
            u, v, q, k = uvqk(self.ln[2 * i](x)).chunk(4, dim=-1)
            att = F.silu(q @ k.transpose(-1, -2)) / seq_len
            causal = torch.tril(torch.ones(seq_len, seq_len, device=seq3.device)).bool()
            att = att.masked_fill(~causal, 0.0)
            x = x + out_proj(self.ln[2 * i + 1](att @ v) * F.silu(u))
        return x


def build_dst_sid_sequences(
    data_dir: str | os.PathLike[str],
    srcs: Iterable[int],
    cutoff: Mapping[int, float] | None = None,
    splits: Sequence[str] | None = ("train",),
    sid_file: str = "sid.parquet",
    max_len: int = 64,
    k: int = K,
) -> dict[int, list[tuple[int, int, int]]]:
    """Extract chronological target SID sequences per source (strictly < cutoff or restricted to splits)."""
    src_list = [int(x) for x in set(srcs)]
    if not src_list:
        return {}
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="dstseq")
    seqs: dict[int, list[tuple[int, int, int]]] = {}
    split_clause = ""
    if splits:
        split_sql = ",".join(f"'{s}'" for s in splits)
        split_clause = f" AND e.split IN ({split_sql})"
    try:
        con.execute("CREATE OR REPLACE TABLE su AS SELECT UNNEST(?) AS u", [src_list])
        q = f"""
            SELECT e.src_id, EPOCH(e.ts) AS te, s.c1, s.c2, s.c3
            FROM read_parquet('{root}/events_l1/*.parquet') e
            SEMI JOIN su u ON e.src_id = u.u
            JOIN read_parquet('{root}/{sid_file}') s ON e.dst_id = s.uid_id
            WHERE e.src_id > 0 AND e.dst_id > 0{split_clause}
            ORDER BY e.src_id, e.ts
        """
        cur = -1
        lst: list[tuple[int, int, int]] = []
        for batch in con.execute(q).fetch_record_batch(200_000):
            d = batch.to_pydict()
            for u, te, c1, c2, c3 in zip(d["src_id"], d["te"], d["c1"], d["c2"], d["c3"]):
                if u != cur:
                    if cur >= 0 and lst:
                        seqs[cur] = lst[-max_len:]
                    cur = int(u)
                    lst = []
                tc = None if cutoff is None else cutoff.get(cur)
                if tc is not None and (te is None or float(te) >= tc):
                    continue
                lst.append(sid_to_seq_tokens(c1, c2, c3, k=k))
        if cur >= 0 and lst:
            seqs[cur] = lst[-max_len:]
    finally:
        con.close()
    return seqs


def train_sid_seq(
    kind: str,
    rows: np.ndarray,
    item_pool: np.ndarray,
    steps: int = 4000,
    d: int = 64,
    bs: int = 512,
    lr: float = 1e-3,
    max_len: int = 64,
    k: int = K,
    device: str | torch.device | None = None,
) -> SidSeqModel:
    """Train SASRec-SID or HSTU-SID on target SID sequences."""
    dev = get_device(device)
    model = SidSeqModel(d=d, kind=kind, max_len=max_len, k=k).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.from_numpy(rows)
    pool = torch.from_numpy(item_pool)
    if len(Xt) > 0 and len(pool) > 0:
        eff_bs = min(bs, len(Xt))
        for _ in range(steps):
            b = Xt[torch.randint(0, len(Xt), (eff_bs,))].to(dev)
            inp, tgt = b[:, :-1], b[:, 1:]
            h = model(inp)
            pos = model.item(tgt)
            neg_idx = torch.randint(0, len(pool), tgt.shape[:2])
            neg = model.item(pool[neg_idx].to(dev))
            w = (tgt.sum(dim=-1) > 0).float()
            loss = -(F.logsigmoid((h * pos).sum(-1) - (h * neg).sum(-1)) * w).sum() / w.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    return model
