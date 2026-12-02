"""Serving latency and resident memory footprint benchmark (§5.1)."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .data_utils import (
    build_histories_cutoff,
    build_sid_map,
    feat_matrix,
    funnel_time_quantile,
    get_device,
    load_dataset,
    load_survival_anchors,
    nb_mean_features,
)
from .decoding import PeerGenDecoder, ReverseIndex
from .model import build_peergen_from_cfg
from .train_unified import load_unified_scorer
from .vocab import K, MAKE_REQ_TOK, VocabSpec


def _time_call(fn, dev: torch.device, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return (time.perf_counter() - t0) * 1000.0


def benchmark_serving(
    data_dir: str,
    unified_ckpt: str,
    dpo_ckpt: str | None = None,
    n_users_bench: int = 100,
    topn: int = 100,
    after_frac: float = 0.7,
    ctx_cap: int = 96,
    sid_file: str = "sid.parquet",
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Measure online ranking latency, near-line beam generation latency, and memory footprint."""
    dev = get_device(device)
    gen_ckpt = dpo_ckpt or unified_ckpt
    ck = torch.load(gen_ckpt, map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    k = int(cfg.get("k", K))
    max_len = int(cfg.get("max_len", 512))
    vocab = VocabSpec(k=k, max_len=max_len)

    after = funnel_time_quantile(data_dir, after_frac)
    anchors = load_survival_anchors(data_dir, after=after, n_cases=n_users_bench)
    dataset = load_dataset(data_dir, n_cases=1000, fast=True, sid_file=sid_file)
    sidmap = build_sid_map(dataset["sid"])
    cutoff = {a[0]: a[3] for a in anchors}
    hist = build_histories_cutoff(data_dir, cutoff, sid_file=sid_file, max_len=max_len, vocab=vocab)
    ev = [
        (u, d, negs)
        for u, d, negs, _ in anchors
        if u in hist and all(int(x) in sidmap for x in negs) and d in sidmap
    ][:n_users_bench]
    if not ev:
        raise RuntimeError("No valid anchors found for serving benchmark.")

    X, lut = feat_matrix(dataset["feat"])
    Xnb = nb_mean_features(dataset["edges"], X, lut)
    Xc = np.concatenate([X, Xnb], axis=1)
    pop = dict(zip(dataset["pop"]["dst_id"].to_numpy(), dataset["pop"]["n"].to_numpy()))

    rank_fn = load_unified_scorer(unified_ckpt, hist, lut, Xc, device=dev)
    model = build_peergen_from_cfg(cfg).to(dev)
    model.load_state_dict(ck["model"])
    rev = ReverseIndex(dataset["sid"], pop, k=k)
    decoder = PeerGenDecoder(model, k=k, reverse_index=rev, device=dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    n_eval = min(len(ev), n_users_bench)
    rank_ms = np.array(
        [
            _time_call(lambda u=u, c=np.concatenate([[d], negs]): rank_fn(u, c), dev, warmup=1)
            for u, d, negs in ev[:n_eval]
        ],
        dtype=np.float64,
    )
    gen_ms = np.array(
        [
            _time_call(
                lambda u=u: decoder.decode(hist[u][-ctx_cap:] + [MAKE_REQ_TOK], topn=topn),
                dev,
                warmup=1,
            )
            for u, _, _ in ev[:n_eval]
        ],
        dtype=np.float64,
    )

    n_params = sum(p.numel() for p in model.parameters())
    weight_mb = n_params * 4 / (1024**2)
    rev_mb = (rev.keys.nbytes + rev.uids.nbytes + rev.pop_arr.nbytes) / (1024**2)
    feat_mb = Xc.nbytes / (1024**2)
    resident_gb = (weight_mb + rev_mb + feat_mb) / 1024.0
    if dev.type == "cuda":
        resident_gb = max(resident_gb, torch.cuda.max_memory_allocated(dev) / (1024**3))

    avg_cand = float(np.mean([1 + len(negs) for _, _, negs in ev[:n_eval]]))
    return {
        "n_params_m": n_params / 1e6,
        "avg_candidates": avg_cand,
        "rank_ms_per_user": float(rank_ms.mean()),
        "rank_users_per_sec": 1000.0 / max(float(rank_ms.mean()), 1e-6),
        "gen_ms_per_user": float(gen_ms.mean()),
        "gen_users_per_sec": 1000.0 / max(float(gen_ms.mean()), 1e-6),
        "resident_gb": resident_gb,
    }


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark PeerGen online ranking & near-line generation.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--unified-ckpt", required=True)
    ap.add_argument("--dpo-ckpt", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--topn", type=int, default=100)
    ap.add_argument("--after-frac", type=float, default=0.7)
    ap.add_argument("--sid-file", default="sid.parquet")
    ap.add_argument("--device", default=None)
    parsed = ap.parse_args() if args is None else args

    stats = benchmark_serving(
        data_dir=parsed.data_dir,
        unified_ckpt=parsed.unified_ckpt,
        dpo_ckpt=parsed.dpo_ckpt,
        n_users_bench=parsed.n,
        topn=parsed.topn,
        after_frac=parsed.after_frac,
        sid_file=parsed.sid_file,
        device=parsed.device,
    )
    print("\n=== PeerGen Serving Benchmark ===")
    print(f"  Backbone params:      {stats['n_params_m']:.2f} M")
    print(f"  Resident footprint:   {stats['resident_gb']:.4f} GB")
    print(
        f"  Online ranking (~{stats['avg_candidates']:.1f} cands): "
        f"{stats['rank_ms_per_user']:.2f} ms/user ({stats['rank_users_per_sec']:.1f} users/s)"
    )
    print(
        f"  Near-line generation (top-{parsed.topn}): "
        f"{stats['gen_ms_per_user']:.2f} ms/user ({stats['gen_users_per_sec']:.1f} users/s)"
    )


if __name__ == "__main__":
    main()
