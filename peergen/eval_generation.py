"""Open-vocabulary candidate generation evaluation (Table 3), PMI-lambda sweep &
person-level exposure/bias audit (Table 6 / Fig. 5b), and open-corpus ANN retrieval
comparison (Table 7).
"""
from __future__ import annotations

import argparse
import os
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .baselines import (
    build_dst_sid_sequences,
    sid_to_seq_tokens,
    survival_pairs_idx,
    train_frog_surv,
    train_grafrank_surv,
    train_lightgcn,
    train_sid_seq,
    train_twotower,
)
from .data_utils import (
    build_histories_cutoff,
    build_sid_map,
    duckdb_connect,
    feat_matrix,
    funnel_time_quantile,
    get_device,
    load_dataset,
    load_survival_anchors,
    nb_mean_features,
    normalize_path,
)
from .decoding import (
    PeerGenDecoder,
    ReverseIndex,
    eval_fof_2hop,
    make_cheap_generators,
    resolve_candidates,
)
from .model import build_peergen_from_cfg
from .train_unified import load_unified_scorer
from .vocab import K, MAKE_REQ_TOK, VocabSpec


def gini(counts: Sequence[float] | np.ndarray) -> float:
    """Compute Gini coefficient over non-negative exposure counts."""
    arr = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(arr)
    if n == 0 or arr.sum() <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * idx - n - 1.0).dot(arr) / (n * arr.sum()))


def _load_friends_and_flags(
    data_dir: str | os.PathLike[str],
    srcs: Sequence[int],
    feat_df: pd.DataFrame,
    n_users: int,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="genflags")
    try:
        con.execute("CREATE OR REPLACE TABLE ss AS SELECT UNNEST(?) AS u", [[int(x) for x in set(srcs)]])
        fr = con.execute(
            f"SELECT g.uid_id AS a, g.friend_id AS b FROM read_parquet('{root}/graph_snapshot.parquet') g "
            f"SEMI JOIN ss ON g.uid_id = ss.u "
            f"UNION ALL "
            f"SELECT g.friend_id AS a, g.uid_id AS b FROM read_parquet('{root}/graph_snapshot.parquet') g "
            f"SEMI JOIN ss ON g.friend_id = ss.u"
        ).df()
    finally:
        con.close()

    friends = {int(k): v.to_numpy(dtype=np.int64) for k, v in fr.groupby("a")["b"]}
    f = feat_df.fillna(0)
    uid_f = f["uid_id"].to_numpy(dtype=np.int64)
    beh = np.zeros(len(f), dtype=bool)
    for col in ("active_days", "req_out", "req_in", "visit_out", "visit_in", "chat_msgs", "intim_out", "intim_in"):
        if col in f.columns:
            beh |= f[col].to_numpy() > 0
    active = np.zeros(n_users + 1, dtype=bool)
    active[uid_f] = beh
    exposed = np.zeros(n_users + 1, dtype=bool)
    if "exposed_as_cand" in f.columns:
        exposed[uid_f] = f["exposed_as_cand"].to_numpy() > 0
    return friends, active, exposed


def eval_generator_suite(
    ev: Sequence[tuple[int, int, np.ndarray]],
    hist: Mapping[int, list[int]],
    sidmap: Mapping[int, tuple[int, int, int]],
    rev: ReverseIndex,
    generators: Mapping[str, Callable[[int, Sequence[int], np.random.Generator], Sequence[tuple[int, int, int]] | None]],
    scorer_fn: Callable[[int, np.ndarray], np.ndarray],
    friends: Mapping[int, np.ndarray],
    pop: Mapping[int, float],
    exposed: np.ndarray,
    n_users: int,
    topn: int = 100,
    person_ks: Sequence[int] = (2000, 7000),
    audit_k: int = 100,
    mcap: int = 5000,
    rank_mode: str = "head",
    active_mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Run code-level and person-level generation + exposure/bias audit (Tables 3 & 6)."""
    order = np.argsort(-rev.occ_pop)
    head_codes = {rev.unkey(int(k)) for k in rev.occ_keys[order[: min(100, len(order))]]}
    head_persons = set(sorted(pop, key=lambda u: -pop[u])[: min(100, len(pop))])
    kmax = max(max(person_ks), audit_k)

    results: dict[str, dict[str, float]] = {}
    for gname, gen_fn in generators.items():
        rng = np.random.default_rng(0)
        hit_c10 = 0
        hit_c100 = 0
        exp_c: dict[tuple[int, int, int], int] = {}
        tot_c = 0
        hit_p = {k: 0 for k in person_ks}
        exp_p: dict[int, int] = {}
        tot_p = 0
        n_ok = 0

        for u, d, _ in ev:
            u, d = int(u), int(d)
            h = hist.get(u)
            tgt = sidmap.get(d)
            if not h or tgt is None:
                continue
            codes = gen_fn(u, h, rng)
            if codes is None:
                continue
            codes = list(codes)[:topn]
            n_ok += 1
            if tgt in codes[:10]:
                hit_c10 += 1
            if tgt in codes[:topn]:
                hit_c100 += 1
            for cc in codes:
                exp_c[cc] = exp_c.get(cc, 0) + 1
                tot_c += 1

            rk, _ = resolve_candidates(
                u,
                codes,
                rev,
                scorer_fn,
                friends=friends.get(u),
                active_mask=active_mask,
                mcap=mcap,
                rng=rng,
                kmax=kmax,
                tgt_uid=d,
            )
            arr = rk[rank_mode]
            for k in person_ks:
                if (arr[:k] == d).any():
                    hit_p[k] += 1
            for pid in arr[:audit_k].tolist():
                exp_p[pid] = exp_p.get(pid, 0) + 1
                tot_p += 1

        if n_ok == 0:
            continue
        head_c = sum(v for cc, v in exp_c.items() if cc in head_codes)
        pw = np.array(list(exp_p.values()), dtype=np.float64)
        pp = np.array([pop.get(pid, 0.0) for pid in exp_p], dtype=np.float64)
        ex = np.array([exposed[pid] if pid <= n_users else False for pid in exp_p], dtype=bool)
        tp = max(tot_p, 1)

        metrics: dict[str, float] = {
            "code_hit10": hit_c10 / n_ok,
            f"code_hit{topn}": hit_c100 / n_ok,
            "code_cov": float(len(exp_c)),
            "code_head_share": head_c / max(tot_c, 1),
            "person_gini": gini(pw) if len(pw) else 0.0,
            "never_shown": float(pw[~ex].sum() / tp) if len(pw) else 0.0,
            "gt60_acc": float(pw[pp > 60].sum() / tp) if len(pw) else 0.0,
            "distinct_people": float(len(exp_p)),
            "person_head_share": sum(v for pid, v in exp_p.items() if pid in head_persons) / tp,
            "n": float(n_ok),
        }
        for k in person_ks:
            metrics[f"person_hit{k}"] = hit_p[k] / n_ok
        results[gname] = metrics
    return results


def build_open_corpus(
    lut: Mapping[int, int],
    sidmap: Mapping[int, tuple[int, int, int]],
    ev: Sequence[tuple[int, int, np.ndarray]],
    pop: Mapping[int, float],
    n_corpus: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]], dict[tuple[int, int, int], int], dict[int, int], dict[int, list[int]]]:
    """Construct open-corpus index C of n_corpus players union all survived targets (Table 7)."""
    rng = np.random.default_rng(seed)
    n_rows = len(lut)
    samp = np.arange(n_rows) if n_corpus >= n_rows else rng.choice(n_rows, size=n_corpus, replace=False)
    keep = set(int(i) for i in samp)
    inv = {i: u for u, i in lut.items()}
    for _, d, _ in ev:
        row = lut.get(int(d))
        if row is not None:
            keep.add(int(row))

    cidx = np.array(sorted(keep), dtype=np.int64)
    row2pos = {int(r): j for j, r in enumerate(cidx)}
    code_of: dict[tuple[int, int, int], int] = {}
    pl_code = np.full(len(cidx), -1, dtype=np.int64)
    for j, r in enumerate(cidx):
        code = sidmap.get(int(inv[int(r)]))
        if code is not None:
            pl_code[j] = code_of.setdefault(code, len(code_of))

    code_list: list[tuple[int, int, int]] = [(-1, -1, -1)] * len(code_of)
    for code, ci in code_of.items():
        code_list[ci] = code

    rev: dict[int, list[tuple[float, int]]] = {}
    for j, r in enumerate(cidx):
        ci = int(pl_code[j])
        if ci >= 0:
            rev.setdefault(ci, []).append((float(pop.get(int(inv[int(r)]), 0.0)), j))
    rev_sorted = {ci: [j for _, j in sorted(items, key=lambda t: -t[0])] for ci, items in rev.items()}
    return cidx, pl_code, code_list, code_of, row2pos, rev_sorted


def eval_open_corpus_retrieval(
    data_dir: str | os.PathLike[str],
    pretrain_ckpt: str | os.PathLike[str],
    dpo_ckpt: str | os.PathLike[str] | None = None,
    n_cases: int = 1000,
    steps: int = 400,
    after_frac: float | None = 0.7,
    n_corpus: int = 300_000,
    topn: int = 1000,
    mcap: int = 500,
    ctx_cap: int = 96,
    ks: Sequence[int] = (100, 500, 1000),
    device: str | torch.device | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compare open-vocabulary PeerGen against ANN embedding retrievers (Table 7)."""
    dev = get_device(device)
    pt_cfg = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)["cfg"]
    vocab = VocabSpec(k=int(pt_cfg.get("k", K)), max_len=int(pt_cfg.get("max_len", 512)))

    after = None if after_frac is None else funnel_time_quantile(data_dir, after_frac)
    anchors = load_survival_anchors(data_dir, after=after, n_cases=n_cases)
    dataset = load_dataset(data_dir, n_cases=1000, fast=True)
    sidmap = build_sid_map(dataset["sid"])
    cutoff = {a[0]: a[3] for a in anchors}
    hist = build_histories_cutoff(data_dir, cutoff, max_len=vocab.max_len, vocab=vocab)
    X, lut = feat_matrix(dataset["feat"])
    Xnb = nb_mean_features(dataset["edges"], X, lut)

    ev = [
        (src, pos, negs)
        for src, pos, negs, _ in anchors
        if src in hist and pos in sidmap and pos in lut and src in lut
    ][:n_cases]
    if not ev:
        return {}

    pop = dict(zip(dataset["pop"]["dst_id"].to_numpy(), dataset["pop"]["n"].to_numpy()))
    cidx, pl_code, code_list, code_of, row2pos, rev_c = build_open_corpus(
        lut, sidmap, ev, pop, n_corpus=n_corpus
    )
    n_codes = len(code_list)
    pl_code_t = torch.from_numpy(pl_code).to(dev)
    cidx_t = torch.from_numpy(cidx).to(dev)

    anchor_rows = [lut[u] for u, _, _ in ev]
    tgt_pos = [row2pos[lut[d]] for _, d, _ in ev]
    tgt_code = [int(pl_code[row2pos[lut[d]]]) for _, d, _ in ev]

    def _recall_mrr(ranks: Sequence[int]) -> dict[str, float]:
        r = np.asarray(ranks, dtype=np.float64)
        out = {f"R@{k}": float((r <= k).mean()) for k in ks}
        out["MRR"] = float((1.0 / r).mean())
        return out

    def _ann_eval(Vfull: torch.Tensor, Ufull: torch.Tensor, cmask: torch.Tensor | None = None) -> dict[str, dict[str, float]]:
        Vc = Vfull[cidx_t]
        cr, pr = [], []
        for idx_k, u_row in enumerate(anchor_rows):
            ps = Vc @ Ufull[u_row]
            if cmask is not None:
                ps = ps + cmask
            jt = tgt_pos[idx_k]
            pr.append(int((ps > ps[jt]).sum().item()) + 1)

            cs = torch.full((n_codes,), -1e30, device=dev)
            ps_masked = ps.masked_fill(pl_code_t < 0, -1e30)
            cs.scatter_reduce_(0, pl_code_t.clamp(min=0), ps_masked, reduce="amax", include_self=True)
            ct = tgt_code[idx_k]
            cr.append(int((cs > cs[ct]).sum().item()) + 1)
        return {"code": _recall_mrr(cr), "play": _recall_mrr(pr)}

    res: dict[str, dict[str, dict[str, float]]] = {}
    pop_vec = torch.tensor(
        [pop.get(int(u), 0.0) for u in sorted(lut, key=lambda p: lut[p])],
        dtype=torch.float32,
        device=dev,
    )
    res["Popularity"] = _ann_eval(pop_vec.unsqueeze(1), torch.ones((len(lut), 1), device=dev))

    U_tt, V_tt, _ = train_twotower(dataset["pairs"], X, lut, steps=steps, device=dev)
    res["Two-Tower"] = _ann_eval(torch.from_numpy(V_tt).to(dev), torch.from_numpy(U_tt).to(dev))

    P_surv = survival_pairs_idx(data_dir, lut, before=after)
    if len(P_surv) > 0:
        Gs = train_grafrank_surv(X, Xnb, P_surv, steps=max(steps // 2, 50), device=dev)
        res["GraFRank_surv"] = _ann_eval(torch.from_numpy(Gs).to(dev), torch.from_numpy(Gs).to(dev))
        _, FEs = train_frog_surv(X, Xnb, P_surv, steps=max(steps, 100), device=dev)
        FEs = FEs.detach().float()
        res["FROG_surv (tower)"] = _ann_eval(FEs, FEs)

    Z, remap, _ = train_lightgcn(dataset["pairs"], dataset["edges"], ev, steps=max(steps // 4, 50), device=dev)
    Zfull = np.zeros((len(lut), Z.shape[1]), dtype=np.float32)
    valid_row = np.zeros(len(lut), dtype=bool)
    for p, i in lut.items():
        ri = remap.get(int(p))
        if ri is not None:
            Zfull[i] = Z[ri]
            valid_row[i] = True
    cmask = torch.where(
        torch.from_numpy(valid_row[cidx]).to(dev),
        torch.zeros(len(cidx), device=dev),
        torch.full((len(cidx),), -1e30, device=dev),
    )
    res["LightGCN"] = _ann_eval(torch.from_numpy(Zfull).to(dev), torch.from_numpy(Zfull).to(dev), cmask)

    def _peergen_eval(ckpt_file: str | os.PathLike[str]) -> dict[str, dict[str, float]]:
        ck = torch.load(ckpt_file, map_location=dev, weights_only=False)
        cfg = ck["cfg"]
        m = build_peergen_from_cfg(cfg).to(dev)
        m.load_state_dict(ck["model"])
        dec = PeerGenDecoder(m, k=int(cfg.get("k", K)), device=dev)
        cr, pr = [], []
        for idx_k, (u, d, _) in enumerate(ev):
            tgt = sidmap[d]
            decoded = [c for c, _ in dec.decode(hist[u][-ctx_cap:] + [MAKE_REQ_TOK], topn=topn, constrain_occupied=False)]
            cr.append(decoded.index(tgt) + 1 if tgt in decoded else 10**9)

            pos = 10**9
            run = 0
            tci = code_of.get(tgt)
            for c in decoded:
                ci = code_of.get(c)
                members = (rev_c.get(ci, []) if ci is not None else [])[:mcap]
                if ci == tci and tci is not None and tgt_pos[idx_k] in members:
                    pos = run + members.index(tgt_pos[idx_k]) + 1
                    break
                run += len(members)
                if run > max(ks):
                    break
            pr.append(pos)
        return {"code": _recall_mrr(cr), "play": _recall_mrr(pr)}

    res["PeerGen (precision, lam=0)"] = _peergen_eval(pretrain_ckpt)
    if dpo_ckpt and os.path.exists(dpo_ckpt):
        res["PeerGen (DPO, deployed)"] = _peergen_eval(dpo_ckpt)
    return res


def make_sid_seq_generator(
    model: torch.nn.Module,
    ehist: Mapping[int, list[tuple[int, int, int]]],
    occupied_codes: Sequence[tuple[int, int, int]],
    k: int = K,
    topn: int = 100,
    device: torch.device | None = None,
) -> Callable[[int, list[int], np.random.Generator], list[tuple[int, int, int]]]:
    """Wrap a trained SidSeqModel as an open-vocabulary SID code generator."""
    dev = get_device(device)
    occ = list(occupied_codes)
    if not occ:
        return lambda s, h, rng: []
    occ_tok = torch.tensor([sid_to_seq_tokens(*c, k=k) for c in occ], dtype=torch.long, device=dev)
    with torch.no_grad():
        code_emb = torch.cat([model.item(occ_tok[i : i + 65536]) for i in range(0, len(occ_tok), 65536)], dim=0)

    @torch.no_grad()
    def gen_fn(s: int, _h: list[int], _rng: np.random.Generator) -> list[tuple[int, int, int]]:
        seq = ehist.get(int(s))
        if not seq:
            return []
        z = model(torch.tensor([seq], dtype=torch.long, device=dev))[0, -1]
        scores = code_emb @ z
        top_idx = torch.topk(scores, min(topn, len(occ))).indices.cpu().tolist()
        return [occ[i] for i in top_idx]

    return gen_fn


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate open-vocabulary generation and bias audit.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pretrain-ckpt", required=True)
    ap.add_argument("--dpo-ckpt", required=True)
    ap.add_argument("--unified-ckpt", required=True)
    ap.add_argument("--after-frac", type=float, default=0.7)
    ap.add_argument("--cases", type=int, default=1500)
    ap.add_argument("--topn", type=int, default=100)
    ap.add_argument("--mcap", type=int, default=5000)
    ap.add_argument("--lams", default="0.0,0.25,0.50,0.75")
    ap.add_argument("--sid-file", default="sid.parquet")
    ap.add_argument("--eval-fof", action="store_true", help="Also evaluate 2-hop FoF heuristic (Table 3).")
    ap.add_argument("--eval-sid-seq", action="store_true", help="Also evaluate SASRec-SID/HSTU-SID generation (Table 3).")
    ap.add_argument("--eval-open-corpus", action="store_true", help="Also run open-corpus ANN comparison (Table 7).")
    ap.add_argument("--corpus-size", type=int, default=300000)
    ap.add_argument("--device", default=None)
    parsed = ap.parse_args() if args is None else args

    dev = get_device(parsed.device)
    ck_pt = torch.load(parsed.pretrain_ckpt, map_location=dev, weights_only=False)
    k = int(ck_pt["cfg"].get("k", K))
    max_len = int(ck_pt["cfg"].get("max_len", 512))
    vocab = VocabSpec(k=k, max_len=max_len)

    after = funnel_time_quantile(parsed.data_dir, parsed.after_frac)
    anchors = load_survival_anchors(parsed.data_dir, after=after, n_cases=parsed.cases)
    dataset = load_dataset(parsed.data_dir, n_cases=1000, fast=True, sid_file=parsed.sid_file)
    sidmap = build_sid_map(dataset["sid"])
    cutoff = {a[0]: a[3] for a in anchors}
    hist = build_histories_cutoff(
        parsed.data_dir, cutoff, sid_file=parsed.sid_file, max_len=max_len, vocab=vocab
    )
    ev = [(u, d, negs) for u, d, negs, _ in anchors if u in hist and d in sidmap][: parsed.cases]
    pop = dict(zip(dataset["pop"]["dst_id"].to_numpy(), dataset["pop"]["n"].to_numpy()))

    rev = ReverseIndex(dataset["sid"], pop, k=k)
    X, lut = feat_matrix(dataset["feat"])
    Xnb = nb_mean_features(dataset["edges"], X, lut)
    Xc = np.concatenate([X, Xnb], axis=1)
    scorer = load_unified_scorer(parsed.unified_ckpt, hist, lut, Xc, device=dev)
    friends, _, exposed = _load_friends_and_flags(parsed.data_dir, [u for u, _, _ in ev], dataset["feat"], dataset["n_users"])

    cheap = make_cheap_generators(rev, topn=parsed.topn)
    generators: dict[str, Callable] = {
        "Popularity": cheap["popularity"],
        "eps-greedy (0.1)": cheap["eps_greedy"](0.1),
        "eps-greedy (0.3)": cheap["eps_greedy"](0.3),
        "Uniform random": cheap["uniform"],
    }

    if parsed.eval_sid_seq:
        ehist = build_dst_sid_sequences(
            parsed.data_dir, list(cutoff), cutoff=cutoff, splits=None, sid_file=parsed.sid_file, k=k
        )
        tr_seq_map = {
            key: val
            for key, val in build_dst_sid_sequences(
                parsed.data_dir, list(lut.keys())[:50000], splits=("train",), sid_file=parsed.sid_file, k=k
            ).items()
            if len(val) >= 3
        }
        if tr_seq_map:
            rows = np.zeros((len(tr_seq_map), 65, 3), dtype=np.int64)
            for i, sq in enumerate(tr_seq_map.values()):
                s = sq[-65:]
                rows[i, 65 - len(s) :] = s
            pool = np.array([sid_to_seq_tokens(*c, k=k) for c in rev.keys], dtype=np.int64)
            for kind, label in (("sasrec", "SASRec-SID"), ("hstu", "HSTU-SID")):
                seq_m = train_sid_seq(kind, rows, pool, k=k, device=dev)
                generators[label] = make_sid_seq_generator(seq_m, ehist, rev.keys, k=k, topn=parsed.topn, device=dev)

    m_pt = build_peergen_from_cfg(ck_pt["cfg"]).to(dev)
    m_pt.load_state_dict(ck_pt["model"])
    dec_pt = PeerGenDecoder(m_pt, k=k, reverse_index=rev, device=dev)
    for lam in [float(x) for x in parsed.lams.split(",")]:
        generators[f"PeerGen (+PMI, lam={lam})"] = (
            lambda s, h, rng, d=dec_pt, l=lam: [c for c, _ in d.decode(h[-96:] + [MAKE_REQ_TOK], topn=parsed.topn, lam=l)]
        )

    ck_dpo = torch.load(parsed.dpo_ckpt, map_location=dev, weights_only=False)
    m_dpo = build_peergen_from_cfg(ck_dpo["cfg"]).to(dev)
    m_dpo.load_state_dict(ck_dpo["model"])
    dec_dpo = PeerGenDecoder(m_dpo, k=k, reverse_index=rev, device=dev)
    generators["PeerGen (DPO)"] = (
        lambda s, h, rng, d=dec_dpo: [c for c, _ in d.decode(h[-96:] + [MAKE_REQ_TOK], topn=parsed.topn, lam=0.0)]
    )

    res = eval_generator_suite(
        ev, hist, sidmap, rev, generators, scorer, friends, pop, exposed, dataset["n_users"],
        topn=parsed.topn, mcap=parsed.mcap,
    )
    print("\n=== Open-Vocabulary Generation & Bias Audit ===")
    for name, v in res.items():
        print(
            f"  {name:<28} c@10={v['code_hit10']:.4f} c@{parsed.topn}={v[f'code_hit{parsed.topn}']:.4f} "
            f"cov={int(v['code_cov'])} p@7k={v['person_hit7000']:.4f} "
            f"gini={v['person_gini']:.3f} never_shown={v['never_shown']:.3f} >60acc={v['gt60_acc']:.3f}"
        )

    if parsed.eval_fof:
        for directed in (True, False):
            fof = eval_fof_2hop(parsed.data_dir, ev, directed=directed)
            mode = "directed" if directed else "symmetric"
            print(f"  FoF ({mode:<9}) non_empty={fof['non_empty_frac']:.3f} p@7k={fof['hit_7000']:.4f}")

    if parsed.eval_open_corpus:
        oc = eval_open_corpus_retrieval(
            parsed.data_dir,
            parsed.pretrain_ckpt,
            parsed.dpo_ckpt,
            corpus_size=parsed.corpus_size,
            after_frac=parsed.after_frac,
            device=dev,
        )
        print(f"\n=== Open-Corpus Retrieval (N={parsed.corpus_size}) ===")
        for name, m in oc.items():
            print(f"  {name:<28} code_R@100={m['code']['R100']:.4f} pers_R@100={m['play']['R100']:.4f} pers_MRR={m['play']['MRR']:.4f}")


if __name__ == "__main__":
    main()
