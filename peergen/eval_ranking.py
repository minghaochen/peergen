"""Ranking evaluations: fixed-pool survival precision (Table 1), request vs. survival
misalignment & conditional funnel (Table 2 / §4.2), history echo-chamber diagnostic
(§4.1), stricter persistence definitions (Table 5), and paired z-score fusion (§4.4).
"""
from __future__ import annotations

import argparse
import os
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from scipy import stats

from .baselines import (
    adamic_adar_scorer,
    build_dst_sid_sequences,
    fair_pop_scorer,
    frog_scorer,
    grafrank_scorer,
    sid_to_seq_tokens,
    survival_pairs_idx,
    train_bpr,
    train_frog,
    train_frog_surv,
    train_grafrank,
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
    make_eval_pool,
    nb_mean_features,
    normalize_path,
)
from .decoding import score_sid_logprob
from .model import build_peergen_from_cfg
from .train_unified import load_unified_scorer
from .vocab import K, MAKE_REQ_TOK, VocabSpec

DAY_SECONDS = 86400.0


def rank_of_positive(scores: Sequence[float] | np.ndarray) -> float:
    """Compute 1-indexed tie-aware rank of candidate index 0 (the positive target)."""
    arr = np.asarray(scores, dtype=np.float64)
    gt = float((arr > arr[0]).sum())
    tie = float((arr == arr[0]).sum()) - 1.0
    return 1.0 + gt + tie / 2.0


def metrics_from_ranks(ranks: Sequence[float] | np.ndarray) -> dict[str, float]:
    r = np.asarray(ranks, dtype=np.float64)
    if len(r) == 0:
        return {"HR1": 0.0, "HR5": 0.0, "HR10": 0.0, "MRR": 0.0, "NDCG10": 0.0}
    return {
        "HR1": float((r <= 1.0).mean()),
        "HR5": float((r <= 5.0).mean()),
        "HR10": float((r <= 10.0).mean()),
        "MRR": float((1.0 / r).mean()),
        "NDCG10": float(np.where(r <= 10.0, 1.0 / np.log2(r + 1.0), 0.0).mean()),
    }


def ranks_for_eval(
    score_fn: Callable[[int, np.ndarray], Sequence[float] | np.ndarray],
    ev: Sequence[tuple[int, int, np.ndarray]],
) -> np.ndarray:
    return np.array([rank_of_positive(score_fn(int(u), cand)) for u, _, cand in ev], dtype=np.float64)


def bootstrap_ci(values: Sequence[float] | np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Anchor-level 95% percentile bootstrap confidence interval of the mean."""
    x = np.asarray(values, dtype=np.float64)
    if len(x) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    m = len(x)
    bs = np.array([x[rng.integers(0, m, m)].mean() for _ in range(n_boot)], dtype=np.float64)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_bootstrap_p(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> float:
    """Two-sided paired bootstrap p-value for mean(a) - mean(b)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(d) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    m = len(d)
    bs = np.array([d[rng.integers(0, m, m)].mean() for _ in range(n_boot)], dtype=np.float64)
    return float(min((bs <= 0.0).mean(), (bs >= 0.0).mean()) * 2.0)


def make_generative_scorer(
    ckpt_path: str | os.PathLike[str],
    hist: Mapping[int, list[int]],
    sidmap: Mapping[int, tuple[int, int, int]],
    ctx_cap: int = 120,
    device: str | torch.device | None = None,
) -> Callable[[int, np.ndarray], np.ndarray]:
    """Create a generative likelihood scorer log p_theta(SID(d) | H_s) from a PeerGen checkpoint."""
    dev = get_device(device)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    k = int(cfg.get("k", K))
    model = build_peergen_from_cfg(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    @torch.no_grad()
    def score_fn(u: int, cand: np.ndarray) -> np.ndarray:
        h = hist.get(int(u))
        if not h or len(cand) == 0:
            return np.zeros(len(cand), dtype=np.float32)
        prefix = (h + [MAKE_REQ_TOK])[-(ctx_cap + 1) :]
        sids = [sidmap[int(x)] for x in cand]
        return score_sid_logprob(model, prefix, sids, k=k, device=dev)

    return score_fn


def eval_survival_precision(
    scorers: Mapping[str, Callable[[int, np.ndarray], Sequence[float] | np.ndarray]],
    evs: Sequence[Sequence[tuple[int, int, np.ndarray]]],
    n_boot: int = 2000,
) -> tuple[dict[str, dict[str, tuple[float, float]]], dict[str, np.ndarray], dict[str, tuple[float, float]]]:
    """Evaluate fixed-pool survival precision (Table 1) across negative-sampling seeds."""
    per_seed: dict[str, list[dict[str, float]]] = {name: [] for name in scorers}
    rr_seeds: dict[str, list[np.ndarray]] = {name: [] for name in scorers}

    for ev in evs:
        for name, fn in scorers.items():
            rk = ranks_for_eval(fn, ev)
            per_seed[name].append(metrics_from_ranks(rk))
            rr_seeds[name].append(1.0 / rk)

    rr_mean = {name: np.mean(np.stack(rr_seeds[name], axis=0), axis=0) for name in scorers}
    agg: dict[str, dict[str, tuple[float, float]]] = {}
    cis: dict[str, tuple[float, float]] = {}
    for name in scorers:
        agg[name] = {
            metric: (
                float(np.mean([d[metric] for d in per_seed[name]])),
                float(np.std([d[metric] for d in per_seed[name]])),
            )
            for metric in ("HR1", "HR5", "HR10", "MRR", "NDCG10")
        }
        cis[name] = bootstrap_ci(rr_mean[name], n_boot=n_boot)
    return agg, rr_mean, cis


def build_pair_metadata(
    data_dir: str | os.PathLike[str],
    srcs: Sequence[int],
) -> tuple[dict[tuple[int, int], dict], dict[int, list[tuple[int, dict]]]]:
    """Collect per-(src, dst) exposure, 7-day request, acceptance, and intimacy gain metadata."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="pairmeta")
    try:
        con.execute("CREATE OR REPLACE TABLE ss AS SELECT UNNEST(?) AS u", [[int(x) for x in set(srcs)]])
        ex = con.execute(
            f"SELECT f.src_id, f.dst_id, EPOCH(f.ts) AS t, f.value AS v, f.accepted, f.intimacy_gain_30d AS g "
            f"FROM read_parquet('{root}/funnel/*.parquet') f SEMI JOIN ss ON f.src_id = ss.u "
            f"WHERE f.dst_id > 0"
        ).df()
        req_file = os.path.join(str(data_dir), "events_l1", "make_req.parquet")
        req_src = (
            f"read_parquet('{root}/events_l1/make_req.parquet')"
            if os.path.exists(req_file)
            else f"read_parquet('{root}/events_l1/*.parquet')"
        )
        rq = con.execute(
            f"SELECT e.src_id, e.dst_id, EPOCH(e.ts) AS tr "
            f"FROM {req_src} e SEMI JOIN ss ON e.src_id = ss.u "
            f"WHERE e.etype_id = 1 AND e.dst_id > 0"
        ).df()
    finally:
        con.close()

    mg = ex[["src_id", "dst_id", "t"]].merge(rq, on=["src_id", "dst_id"], how="inner")
    mg = mg[(mg["tr"] >= mg["t"]) & (mg["tr"] < mg["t"] + 7.0 * DAY_SECONDS)]
    req7 = set(zip(mg["src_id"].astype(int), mg["dst_id"].astype(int)))
    ever = set(zip(rq["src_id"].astype(int), rq["dst_id"].astype(int)))

    grouped = (
        ex.groupby(["src_id", "dst_id"])
        .agg(v=("v", "max"), acc=("accepted", "max"), g=("g", "max"), t=("t", "min"))
        .reset_index()
    )
    meta: dict[tuple[int, int], dict] = {}
    by_src: dict[int, list[tuple[int, dict]]] = {}
    for r in grouped.itertuples(index=False):
        k = (int(r.src_id), int(r.dst_id))
        info = {
            "v": float(r.v) if r.v is not None else 0.0,
            "acc": bool(r.acc),
            "g": float(r.g),
            "t": float(r.t),
            "req7": (k in req7) or bool(r.acc),
            "ever": (k in ever) or bool(r.acc),
        }
        meta[k] = info
        by_src.setdefault(k[0], []).append((k[1], info))
    return meta, by_src


def _build_conditional_pool(
    anchors: Sequence[tuple[int, int, np.ndarray, float]],
    by_src: Mapping[int, list[tuple[int, dict]]],
    sidmap: Mapping[int, tuple[int, int, int]],
    hist: Mapping[int, list[int]],
    cutoff: Mapping[int, float],
    pos_rule: Callable[[dict], bool],
    neg_rule: Callable[[dict], bool],
    seed: int = 0,
    n_neg: int = 49,
    min_neg: int = 1,
) -> list[tuple[int, int, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ev: list[tuple[int, int, np.ndarray]] = []
    for src, pos0, _, _ in anchors:
        if src not in hist or src not in by_src:
            continue
        rows = by_src[src]
        tc = cutoff[src]
        pos = sorted(
            [(d, m) for d, m in rows if pos_rule(m) and d in sidmap and (d == pos0 or m["t"] >= tc)],
            key=lambda item: item[1]["t"],
        )
        if not pos:
            continue
        pos_dst = pos[0][0]
        negs = np.array(
            [d for d, m in rows if neg_rule(m) and d != pos_dst and d in sidmap],
            dtype=np.int64,
        )
        if len(negs) < min_neg:
            continue
        if len(negs) > n_neg:
            negs = rng.choice(negs, size=n_neg, replace=False)
        ev.append((src, pos_dst, np.concatenate([np.array([pos_dst], dtype=np.int64), negs])))
    return ev


def eval_misalignment_and_funnel(
    scorers: Mapping[str, Callable[[int, np.ndarray], Sequence[float] | np.ndarray]],
    anchors: Sequence[tuple[int, int, np.ndarray, float]],
    by_src: Mapping[int, list[tuple[int, dict]]],
    sidmap: Mapping[int, tuple[int, int, int]],
    hist: Mapping[int, list[int]],
    cutoff: Mapping[int, float],
    seeds: int = 3,
    n_neg: int = 49,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Evaluate conditional funnel MRR & request-vs-survival inverse correlation (Table 2 / §4.2)."""
    pools = {
        "request(nonsurv)|exposed": (
            lambda m: m["req7"] and not (m["acc"] and m["g"] > 0),
            lambda m: not m["req7"],
        ),
        "request(any)|exposed": (lambda m: m["req7"], lambda m: not m["req7"]),
        "accept|request": (lambda m: m["acc"], lambda m: m["req7"] and not m["acc"]),
        "survive|request": (
            lambda m: m["acc"] and m["g"] > 0,
            lambda m: m["req7"] and not (m["acc"] and m["g"] > 0),
        ),
        "survive|accept": (
            lambda m: m["acc"] and m["g"] > 0,
            lambda m: m["acc"] and not (m["g"] > 0),
        ),
        "survive|exposed": (
            lambda m: m["acc"] and m["g"] > 0,
            lambda m: not (m["acc"] and m["g"] > 0),
        ),
    }

    pool_results: dict[str, dict[str, float]] = {}
    for pname, (pr, nr) in pools.items():
        per: dict[str, list[float]] = {n: [] for n in scorers}
        n_ev = 0
        for sd in range(seeds):
            ev = _build_conditional_pool(
                anchors, by_src, sidmap, hist, cutoff, pr, nr, seed=sd, n_neg=n_neg, min_neg=1
            )
            n_ev = len(ev)
            if not ev:
                break
            for name, fn in scorers.items():
                per[name].append(metrics_from_ranks(ranks_for_eval(fn, ev))["MRR"])
        pool_results[pname] = {
            name: float(np.mean(vals)) if vals else float("nan")
            for name, vals in per.items()
        }
        pool_results[pname]["_n"] = float(n_ev)

    # Cross-method correlation between request(nonsurv)|exposed and survive|exposed.
    xs, ys = [], []
    for name in scorers:
        if name == "Random":
            continue
        rx = pool_results["request(nonsurv)|exposed"].get(name, float("nan"))
        sy = pool_results["survive|exposed"].get(name, float("nan"))
        if np.isfinite(rx) and np.isfinite(sy):
            xs.append(rx)
            ys.append(sy)
    if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
        r, pr_ = stats.pearsonr(xs, ys)
        tau, pt = stats.kendalltau(xs, ys)
    else:
        r, pr_, tau, pt = 0.0, 1.0, 0.0, 1.0
    corr = {"pearson_r": float(r), "pearson_p": float(pr_), "kendall_tau": float(tau), "kendall_p": float(pt)}
    return pool_results, corr


def eval_echo_chamber(
    scorers: Mapping[str, Callable[[int, np.ndarray], Sequence[float] | np.ndarray]],
    anchors: Sequence[tuple[int, int, np.ndarray, float]],
    meta: Mapping[tuple[int, int], dict],
    sidmap: Mapping[int, tuple[int, int, int]],
    hist: Mapping[int, list[int]],
    ev0: Sequence[tuple[int, int, np.ndarray]],
    k: int = K,
    seeds: int = 3,
    n_neg: int = 49,
) -> dict[str, object]:
    """Diagnose semantic-ID history echo-chamber among hard negatives vs. survived positives (§4.1)."""
    vocab = VocabSpec(k=k)
    hist_codes = {int(u): vocab.extract_history_sids(hist[int(u)]) for u, _, _ in ev0 if int(u) in hist}

    pos_echo = float(np.mean([sidmap[int(d)] in hist_codes[int(u)] for u, d, _ in ev0 if int(u) in hist_codes]))
    neg_echo = float(
        np.mean(
            [
                sidmap[int(x)] in hist_codes[int(u)]
                for u, _, cand in ev0
                if int(u) in hist_codes
                for x in cand[1:]
            ]
        )
    )
    req7_frac = float(
        np.mean(
            [bool(meta.get((int(u), int(x)), {}).get("req7")) for u, _, cand in ev0 for x in cand[1:]]
        )
    )
    acc_frac = float(
        np.mean(
            [bool(meta.get((int(u), int(x)), {}).get("acc")) for u, _, cand in ev0 for x in cand[1:]]
        )
    )

    variants = {
        "all_negs": lambda m: True,
        "excl_requested": lambda m: not m.get("req7", False),
        "excl_hist_code": lambda m: not m.get("_hc", False),
    }
    variant_mrr: dict[str, dict[str, float]] = {}
    for vname, keep_fn in variants.items():
        per: dict[str, list[float]] = {n: [] for n in scorers}
        for sd in range(seeds):
            rng = np.random.default_rng(100 + sd)
            ev_v: list[tuple[int, int, np.ndarray]] = []
            for src, pos, negs, _ in anchors:
                if src not in hist_codes or pos not in sidmap:
                    continue
                hc = hist_codes[src]
                kept = [
                    int(x)
                    for x in negs
                    if int(x) in sidmap
                    and keep_fn(dict(meta.get((src, int(x)), {}), _hc=(sidmap[int(x)] in hc)))
                ]
                if len(kept) < 1:
                    continue
                if len(kept) > n_neg:
                    kept = list(rng.choice(kept, size=n_neg, replace=False))
                ev_v.append((src, pos, np.array([pos] + kept, dtype=np.int64)))
            if not ev_v:
                continue
            for name, fn in scorers.items():
                per[name].append(metrics_from_ranks(ranks_for_eval(fn, ev_v))["MRR"])
        variant_mrr[vname] = {
            name: float(np.mean(vals)) if vals else float("nan") for name, vals in per.items()
        }

    return {
        "pos_hist_match": pos_echo,
        "neg_hist_match": neg_echo,
        "neg_req7_frac": req7_frac,
        "neg_acc_frac": acc_frac,
        "variant_mrr": variant_mrr,
    }


def compute_persistence_stats(data_dir: str | os.PathLike[str]) -> dict[tuple[int, int], dict]:
    """Compute 30-day intimacy positive-day counts, unfriend flag, and last active day (Table 5)."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="persist")
    try:
        con.execute(
            f"CREATE TABLE acc AS SELECT ROW_NUMBER() OVER () AS rid, ts, src_id, dst_id, intimacy_gain_30d AS g "
            f"FROM read_parquet('{root}/funnel/*.parquet') WHERE accepted AND src_id > 0 AND dst_id > 0"
        )
        con.execute(
            f"CREATE TABLE intim AS SELECT ts, src_id, dst_id, value "
            f"FROM read_parquet('{root}/events_l1/*.parquet') WHERE etype_id = 6 AND dst_id > 0"
        )
        con.execute(
            "CREATE TABLE hits AS "
            "SELECT a.rid, a.ts AS ats, i.ts, i.value FROM acc a JOIN intim i "
            "  ON i.src_id = a.src_id AND i.dst_id = a.dst_id AND i.ts >= a.ts AND i.ts < a.ts + INTERVAL 30 DAY "
            "UNION ALL "
            "SELECT a.rid, a.ts AS ats, i.ts, i.value FROM acc a JOIN intim i "
            "  ON i.src_id = a.dst_id AND i.dst_id = a.src_id AND i.ts >= a.ts AND i.ts < a.ts + INTERVAL 30 DAY"
        )
        con.execute(
            "CREATE TABLE j AS SELECT rid, "
            "  COUNT(DISTINCT date_trunc('day', ts)) FILTER (WHERE value > 0) AS n_pos_days, "
            "  MAX(EPOCH(ts) - EPOCH(ats)) FILTER (WHERE value > 0) / 86400.0 AS last_day "
            "FROM hits GROUP BY rid"
        )
        con.execute(
            f"CREATE TABLE delev AS SELECT ts, src_id, dst_id "
            f"FROM read_parquet('{root}/events_l1/*.parquet') WHERE etype_id = 4 AND dst_id > 0"
        )
        con.execute(
            "CREATE TABLE dl AS "
            "SELECT DISTINCT a.rid FROM acc a JOIN delev d "
            "  ON d.src_id = a.src_id AND d.dst_id = a.dst_id AND d.ts >= a.ts AND d.ts < a.ts + INTERVAL 30 DAY "
            "UNION "
            "SELECT DISTINCT a.rid FROM acc a JOIN delev d "
            "  ON d.src_id = a.dst_id AND d.dst_id = a.src_id AND d.ts >= a.ts AND d.ts < a.ts + INTERVAL 30 DAY"
        )
        df = con.execute(
            "SELECT a.src_id, a.dst_id, a.g, "
            "  COALESCE(j.n_pos_days, 0) AS n_pos_days, "
            "  COALESCE(j.last_day, 0.0) AS last_day, "
            "  (a.rid IN (SELECT rid FROM dl)) AS del30 "
            "FROM acc a LEFT JOIN j ON a.rid = j.rid"
        ).df()
    finally:
        con.close()

    stats_map: dict[tuple[int, int], dict] = {}
    for r in df.itertuples(index=False):
        key = (int(r.src_id), int(r.dst_id))
        prev = stats_map.get(key)
        if prev is None or int(r.n_pos_days) > prev["days"]:
            stats_map[key] = {
                "days": int(r.n_pos_days),
                "del30": bool(r.del30),
                "g": float(r.g),
                "last": float(r.last_day),
            }
    return stats_map


def eval_strict_survival(
    scorers: Mapping[str, Callable[[int, np.ndarray], Sequence[float] | np.ndarray]],
    anchors: Sequence[tuple[int, int, np.ndarray, float]],
    by_src: Mapping[int, list[tuple[int, dict]]],
    persistence_stats: Mapping[tuple[int, int], dict],
    sidmap: Mapping[int, tuple[int, int, int]],
    hist: Mapping[int, list[int]],
    cutoff: Mapping[int, float],
    seeds: int = 3,
    n_neg: int = 49,
) -> dict[str, dict[str, float]]:
    """Evaluate rankers under the 7 survival persistence definitions of Table 5."""
    by_src_keyed = {
        s: [(d, dict(m, _k=(s, d))) for d, m in rows] for s, rows in by_src.items()
    }
    definitions = {
        "gain>0 (paper)": lambda m, l: m["acc"] and m["g"] > 0,
        "gain>=10": lambda m, l: m["acc"] and m["g"] >= 10,
        "gain>=50": lambda m, l: m["acc"] and m["g"] >= 50,
        "pos_days>=3": lambda m, l: m["acc"] and l is not None and l["days"] >= 3,
        "pos_days>=7": lambda m, l: m["acc"] and l is not None and l["days"] >= 7,
        "not_unfr_30d": lambda m, l: m["acc"] and m["g"] > 0 and (l is None or not l["del30"]),
        "active_d15_30": lambda m, l: m["acc"] and l is not None and l["last"] >= 15.0 and m["g"] > 0,
    }
    out: dict[str, dict[str, float]] = {}
    for dname, cond in definitions.items():
        per: dict[str, list[float]] = {n: [] for n in scorers}
        n_ev = 0
        for sd in range(seeds):
            ev = _build_conditional_pool(
                anchors,
                by_src_keyed,
                sidmap,
                hist,
                cutoff,
                lambda m, c=cond: c(m, persistence_stats.get(m["_k"])),
                lambda m, c=cond: not c(m, persistence_stats.get(m["_k"])),
                seed=sd,
                n_neg=n_neg,
                min_neg=1,
            )
            n_ev = len(ev)
            if not ev:
                break
            for name, fn in scorers.items():
                per[name].append(metrics_from_ranks(ranks_for_eval(fn, ev))["MRR"])
        out[dname] = {"n": float(n_ev)}
        for name in scorers:
            out[dname][name] = float(np.mean(per[name])) if per[name] else float("nan")
    return out


def eval_zscore_fusion(
    scorer_a: Callable[[int, np.ndarray], Sequence[float] | np.ndarray],
    scorer_b: Callable[[int, np.ndarray], Sequence[float] | np.ndarray],
    evs: Sequence[Sequence[tuple[int, int, np.ndarray]]],
) -> dict[str, float]:
    """Paired z-score fusion of two rankers (§4.4)."""
    def _z(x: np.ndarray) -> np.ndarray:
        sd = float(x.std())
        return (x - float(x.mean())) / sd if sd > 1e-9 else np.zeros_like(x)

    def fused(u: int, cand: np.ndarray) -> np.ndarray:
        return _z(np.asarray(scorer_a(u, cand), dtype=np.float64)) + _z(
            np.asarray(scorer_b(u, cand), dtype=np.float64)
        )

    rr_a, rr_b, rr_f = [], [], []
    for ev in evs:
        rr_a.append(1.0 / ranks_for_eval(scorer_a, ev))
        rr_b.append(1.0 / ranks_for_eval(scorer_b, ev))
        rr_f.append(1.0 / ranks_for_eval(fused, ev))

    ra = np.mean(np.stack(rr_a, axis=0), axis=0)
    rb = np.mean(np.stack(rr_b, axis=0), axis=0)
    rf = np.mean(np.stack(rr_f, axis=0), axis=0)
    return {
        "mrr_a": float(ra.mean()),
        "mrr_b": float(rb.mean()),
        "mrr_fused": float(rf.mean()),
        "p_vs_a": paired_bootstrap_p(rf, ra),
        "p_vs_b": paired_bootstrap_p(rf, rb),
    }


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate survival ranking, misalignment, and robustness.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pretrain-ckpt", required=True)
    ap.add_argument("--dpo-ckpt", required=True)
    ap.add_argument("--unified-ckpt", required=True)
    ap.add_argument("--after-frac", type=float, default=0.7)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-neg", type=int, default=49)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seq-steps", type=int, default=4000)
    ap.add_argument("--sid-file", default="sid.parquet")
    ap.add_argument("--run-extended", action="store_true", help="Also run Table 2/funnel, echo-chamber, and Table 5.")
    ap.add_argument("--device", default=None)
    parsed = ap.parse_args() if args is None else args

    dev = get_device(parsed.device)
    ck_cfg = torch.load(parsed.unified_ckpt, map_location="cpu", weights_only=False)["cfg"]
    k = int(ck_cfg.get("k", K))
    max_len = int(ck_cfg.get("max_len", 512))
    vocab = VocabSpec(k=k, max_len=max_len)

    after = funnel_time_quantile(parsed.data_dir, parsed.after_frac)
    anchors = load_survival_anchors(parsed.data_dir, after=after)
    dataset = load_dataset(parsed.data_dir, n_cases=1000, fast=True, sid_file=parsed.sid_file)
    sidmap = build_sid_map(dataset["sid"])
    cutoff = {a[0]: a[3] for a in anchors}
    hist = build_histories_cutoff(
        parsed.data_dir, cutoff, sid_file=parsed.sid_file, max_len=max_len, vocab=vocab
    )
    X, lut = feat_matrix(dataset["feat"])
    Xnb = nb_mean_features(dataset["edges"], X, lut)
    Xc = np.concatenate([X, Xnb], axis=1)

    evs = [make_eval_pool(anchors, sidmap, hist, seed=sd, n_neg=parsed.n_neg) for sd in range(parsed.seeds)]
    evs = [e for e in evs if e]
    if not evs:
        raise RuntimeError("No valid evaluation pools constructed.")

    scorers: dict[str, Callable[[int, np.ndarray], Sequence[float] | np.ndarray]] = {}
    scorers["Random"] = lambda u, c, rng=np.random.default_rng(7): rng.random(len(c))
    scorers["Popularity (fair)"] = fair_pop_scorer(parsed.data_dir, cutoff)
    scorers["Adamic-Adar"] = adamic_adar_scorer(dataset["edges"], dataset["pairs"])
    bpr_fn, _, _ = train_bpr(dataset["pairs"], dataset["n_users"], steps=parsed.steps, device=dev)
    scorers["BPR-MF"] = bpr_fn
    _, _, lgcn_fn = train_lightgcn(dataset["pairs"], dataset["edges"], evs[0], steps=max(parsed.steps // 4, 50), device=dev)
    scorers["LightGCN"] = lgcn_fn
    _, _, tt_fn = train_twotower(dataset["pairs"], X, lut, steps=parsed.steps, device=dev)
    scorers["Two-Tower"] = tt_fn

    G_req = train_grafrank(dataset["pairs"], X, Xnb, lut, steps=parsed.steps, device=dev)
    scorers["GraFRank_req"] = grafrank_scorer(G_req, lut)
    fm_r, FE_r = train_frog(dataset["pairs"], X, Xnb, lut, steps=parsed.steps, device=dev)
    scorers["FROG_req"] = frog_scorer(fm_r, FE_r, lut)

    P_surv = survival_pairs_idx(parsed.data_dir, lut, before=after)
    G_surv = train_grafrank_surv(X, Xnb, P_surv, steps=parsed.steps, device=dev)
    scorers["GraFRank_surv"] = grafrank_scorer(G_surv, lut)
    fm_s, FE_s = train_frog_surv(X, Xnb, P_surv, steps=parsed.steps, device=dev)
    scorers["FROG_surv"] = frog_scorer(fm_s, FE_s, lut)

    sidtok = {
        int(r.uid_id): sid_to_seq_tokens(r.c1, r.c2, r.c3, k=k)
        for r in dataset["sid"].itertuples(index=False)
    }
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
        pool = np.array(list(sidtok.values()), dtype=np.int64)
        for kind, label in (("sasrec", "SASRec-SID"), ("hstu", "HSTU-SID")):
            seq_m = train_sid_seq(kind, rows, pool, steps=parsed.seq_steps, k=k, device=dev)

            @torch.no_grad()
            def _seq_fn(u: int, c: np.ndarray, m=seq_m) -> np.ndarray:
                h = ehist.get(int(u))
                if not h:
                    return np.zeros(len(c), dtype=np.float32)
                z = m(torch.tensor([h], device=dev))[0, -1]
                ci = torch.tensor([sidtok.get(int(x), (0, 0, 0)) for x in c], device=dev)
                return (m.item(ci) @ z).cpu().numpy()

            scorers[label] = _seq_fn

    scorers["PeerGen (pretrain)"] = make_generative_scorer(parsed.pretrain_ckpt, hist, sidmap, device=dev)
    scorers["PeerGen (DPO)"] = make_generative_scorer(parsed.dpo_ckpt, hist, sidmap, device=dev)
    scorers["PeerGen (unified)"] = load_unified_scorer(parsed.unified_ckpt, hist, lut, Xc, device=dev)

    agg, _, cis = eval_survival_precision(scorers, evs)
    print("\n=== Table 1: Fixed-Pool Survival Precision ===")
    for name, vals in sorted(agg.items(), key=lambda kv: -kv[1]["MRR"][0]):
        lo, hi = cis[name]
        print(
            f"  {name:<20} HR@1={vals['HR1'][0]:.4f} MRR={vals['MRR'][0]:.4f}+/-{vals['MRR'][1]:.4f} "
            f"NDCG@10={vals['NDCG10'][0]:.4f} 95%CI=[{lo:.4f}, {hi:.4f}]"
        )

    fusion = eval_zscore_fusion(scorers["PeerGen (unified)"], scorers["FROG_surv"], evs)
    print(
        f"\n=== §4.4 Z-Score Fusion === PeerGen={fusion['mrr_a']:.4f}, "
        f"FROG_surv={fusion['mrr_b']:.4f}, Fused={fusion['mrr_fused']:.4f}"
    )

    if parsed.run_extended:
        meta, by_src = build_pair_metadata(parsed.data_dir, list(cutoff))
        _, corr = eval_misalignment_and_funnel(scorers, anchors, by_src, sidmap, hist, cutoff)
        print(f"\n=== Table 2 / §4.2 Misalignment === pearson_r={corr['pearson_r']:.3f}, kendall_tau={corr['kendall_tau']:.3f}")
        echo = eval_echo_chamber(scorers, anchors, meta, sidmap, hist, evs[0], k=k)
        print(f"=== §4.1 Echo Chamber === pos_hist={echo['pos_hist_match']:.3f}, neg_hist={echo['neg_hist_match']:.3f}")
        strict = eval_strict_survival(parsed.data_dir, scorers, evs[0])
        print(f"=== Table 5 Strict Survival === definitions={len(strict)}")


if __name__ == "__main__":
    main()
