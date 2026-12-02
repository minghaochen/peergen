"""CPU end-to-end smoke test covering every PeerGen stage and evaluation module."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# Allow running directly as `python scripts/run_smoke_e2e.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from peergen.baselines import (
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
from peergen.bench_serving import benchmark_serving
from peergen.data_utils import (
    build_histories_cutoff,
    build_sid_map,
    feat_matrix,
    funnel_time_quantile,
    load_dataset,
    load_survival_anchors,
    make_eval_pool,
    nb_mean_features,
)
from peergen.decoding import (
    PeerGenDecoder,
    ReverseIndex,
    eval_fof_2hop,
    make_cheap_generators,
)
from peergen.dpo import train_dpo
from peergen.eval_generation import (
    _load_friends_and_flags,
    eval_generator_suite,
    eval_open_corpus_retrieval,
)
from peergen.eval_ranking import (
    compute_persistence_stats,
    build_pair_metadata,
    eval_echo_chamber,
    eval_misalignment_and_funnel,
    eval_strict_survival,
    eval_survival_precision,
    eval_zscore_fusion,
    make_generative_scorer,
)
from peergen.model import build_peergen_from_cfg
from peergen.pretrain import pretrain
from peergen.seqdata import build_windows
from peergen.tokenizer import build_features, compatibility_check, train_residual_kmeans
from peergen.train_unified import load_unified_scorer, train_unified
from peergen.vocab import MAKE_REQ_TOK, VocabSpec
from scripts.make_synthetic_data import generate_synthetic_dataset


def run_all(work_dir: Path) -> None:
    device = torch.device("cpu")
    data_dir = work_dir / "data"
    ckpt_dir = work_dir / "outputs"
    k_smoke = 16
    max_len = 128

    print("=== [1/10] Synthetic Data Generation ===")
    generate_synthetic_dataset(data_dir, n_users=400, n_clusters=8, seed=42)

    print("\n=== [2/10] SID Tokenization (Graph-Aware & --no-graph Ablation) ===")
    uid, X_nograph = build_features(data_dir, graph_aware=False, svd_dim=16)
    train_residual_kmeans(uid, X_nograph, data_dir, k=k_smoke, max_iter=30, sid_file="sid_nograph.parquet")
    uid, X_graph = build_features(data_dir, graph_aware=True, svd_dim=16)
    train_residual_kmeans(uid, X_graph, data_dir, k=k_smoke, max_iter=30, sid_file="sid.parquet")
    compat = compatibility_check(data_dir, sid_file="sid.parquet")
    print(f"  compat lift={compat['lift']:.2f}x")

    print("\n=== [3/10] Sequence Serialization (train / val / test) ===")
    for split in ("train", "val", "test"):
        win = build_windows(
            data_dir,
            split_upto=split,
            buckets=4,
            max_len=max_len,
            stride=max_len // 2,
            k=k_smoke,
        )
        assert len(win) > 0, f"Empty windows for split={split}"

    print("\n=== [4/10] Generative Pretraining (+ --frac Scaling) ===")
    pretrain(
        data_dir,
        ckpt_dir,
        windows_file="windows_train.npy",
        d=64,
        n_layer=2,
        n_head=4,
        k=k_smoke,
        max_len=max_len,
        epochs=1,
        batch_size=16,
        max_steps=10,
        frac=0.5,
        amp=False,
        tag="peergen_frac05",
        device=device,
    )
    pt_ckpt = pretrain(
        data_dir,
        ckpt_dir,
        windows_file="windows_train.npy",
        d=64,
        n_layer=2,
        n_head=4,
        k=k_smoke,
        max_len=max_len,
        epochs=1,
        batch_size=16,
        max_steps=20,
        frac=1.0,
        amp=False,
        tag="peergen_pt",
        device=device,
    )

    print("\n=== [5/10] Lifecycle DPO Alignment ===")
    dpo_ckpt = train_dpo(
        data_dir,
        pt_ckpt,
        output_path=ckpt_dir / "peergen_dpo.pt",
        steps=15,
        beta=0.1,
        batch_size=16,
        multi=6,
        before_frac=0.7,
        ctx_cap=96,
        device=device,
    )

    print("\n=== [6/10] Unified Survival Head (Frozen & KL-Regularized Joint) ===")
    uni_frozen = train_unified(
        data_dir,
        dpo_ckpt,
        output_path=ckpt_dir / "peergen_unified_frozen.pt",
        head_type="mm",
        head_dim=32,
        steps=20,
        batch_size=16,
        freeze_backbone=True,
        after_frac=0.7,
        ctx_cap=96,
        device=device,
    )
    uni_joint = train_unified(
        data_dir,
        dpo_ckpt,
        output_path=ckpt_dir / "peergen_unified_joint.pt",
        head_type="mm",
        head_dim=32,
        steps=20,
        batch_size=16,
        freeze_backbone=False,
        gamma=1.0,
        bb_lr=2e-6,
        after_frac=0.7,
        ctx_cap=96,
        device=device,
    )

    print("\n=== [7/10] Baselines (T1/T2/T3) ===")
    after = funnel_time_quantile(data_dir, 0.7)
    anchors = load_survival_anchors(data_dir, after=after, min_neg=3)
    dataset = load_dataset(data_dir, n_cases=200, fast=True)
    sidmap = build_sid_map(dataset["sid"])
    cutoff = {a[0]: a[3] for a in anchors}
    vocab_smoke = VocabSpec(k=k_smoke, max_len=max_len)
    hist = build_histories_cutoff(data_dir, cutoff, max_len=max_len, vocab=vocab_smoke)
    X, lut = feat_matrix(dataset["feat"])
    Xnb = nb_mean_features(dataset["edges"], X, lut)
    Xc = np.concatenate([X, Xnb], axis=1)

    evs = [make_eval_pool(anchors, sidmap, hist, seed=sd, n_neg=49, min_neg=3) for sd in range(2)]
    assert all(len(e) > 0 for e in evs), "Evaluation pool must be non-empty"

    scorers = {
        "Random": lambda u, c, rng=np.random.default_rng(7): rng.random(len(c)),
        "Popularity (fair)": fair_pop_scorer(data_dir, cutoff),
        "Adamic-Adar": adamic_adar_scorer(dataset["edges"], dataset["pairs"]),
    }
    bpr_fn, _, _ = train_bpr(dataset["pairs"], dataset["n_users"], steps=20, bs=64, device=device)
    scorers["BPR-MF"] = bpr_fn
    _, _, lgcn_fn = train_lightgcn(dataset["pairs"], dataset["edges"], evs[0], steps=15, bs=64, device=device)
    scorers["LightGCN"] = lgcn_fn
    _, _, tt_fn = train_twotower(dataset["pairs"], X, lut, steps=20, bs=64, device=device)
    scorers["Two-Tower"] = tt_fn

    G_req = train_grafrank(dataset["pairs"], X, Xnb, lut, steps=20, bs=64, device=device)
    scorers["GraFRank_req"] = grafrank_scorer(G_req, lut)
    fm_r, FE_r = train_frog(dataset["pairs"], X, Xnb, lut, steps=20, bs=64, device=device)
    scorers["FROG_req"] = frog_scorer(fm_r, FE_r, lut)

    P_surv = survival_pairs_idx(data_dir, lut, before=after)
    G_surv = train_grafrank_surv(X, Xnb, P_surv, steps=20, bs=64, device=device)
    scorers["GraFRank_surv"] = grafrank_scorer(G_surv, lut)
    fm_s, FE_s = train_frog_surv(X, Xnb, P_surv, steps=20, bs=64, device=device)
    scorers["FROG_surv"] = frog_scorer(fm_s, FE_s, lut)

    sidtok = {int(r.uid_id): sid_to_seq_tokens(r.c1, r.c2, r.c3, k=k_smoke) for r in dataset["sid"].itertuples(index=False)}
    ehist = build_dst_sid_sequences(data_dir, list(cutoff), cutoff=cutoff, splits=None, max_len=32, k=k_smoke)
    tr_seqs = {
        k: v
        for k, v in build_dst_sid_sequences(data_dir, list(lut.keys()), splits=("train",), max_len=32, k=k_smoke).items()
        if len(v) >= 3
    }
    rows = np.zeros((len(tr_seqs), 33, 3), dtype=np.int64)
    for i, sq in enumerate(tr_seqs.values()):
        s = sq[-33:]
        rows[i, 33 - len(s) :] = s
    pool_sid = np.array(list(sidtok.values()), dtype=np.int64)
    for kind, label in (("sasrec", "SASRec-SID"), ("hstu", "HSTU-SID")):
        seq_m = train_sid_seq(kind, rows, pool_sid, steps=20, d=32, bs=64, max_len=32, k=k_smoke, device=device)

        @torch.no_grad()
        def _seq_fn(u: int, c: np.ndarray, m=seq_m) -> np.ndarray:
            h = ehist.get(int(u))
            if not h:
                return np.zeros(len(c), dtype=np.float32)
            z = m(torch.tensor([h], device=device))[0, -1]
            ci = torch.tensor([sidtok.get(int(x), (0, 0, 0)) for x in c], device=device)
            return (m.item(ci) @ z).cpu().numpy()

        scorers[label] = _seq_fn

    scorers["PeerGen (pretrain)"] = make_generative_scorer(pt_ckpt, hist, sidmap, ctx_cap=96, device=device)
    scorers["PeerGen (DPO)"] = make_generative_scorer(dpo_ckpt, hist, sidmap, ctx_cap=96, device=device)
    scorers["PeerGen (frozen)"] = load_unified_scorer(uni_frozen, hist, lut, Xc, ctx_cap=96, device=device)
    scorers["PeerGen (joint)"] = load_unified_scorer(uni_joint, hist, lut, Xc, ctx_cap=96, device=device)

    print("\n=== [8/10] Ranking Evaluations (Table 1/2/5, Echo-Chamber, Fusion) ===")
    agg, _, cis = eval_survival_precision(scorers, evs, n_boot=200)
    for name, vals in sorted(agg.items(), key=lambda kv: -kv[1]["MRR"][0])[:6]:
        print(f"  [T1] {name:<20} MRR={vals['MRR'][0]:.4f} HR@1={vals['HR1'][0]:.4f} CI={cis[name]}")

    meta, by_src = build_pair_metadata(data_dir, list(cutoff))
    funnel_res, corr = eval_misalignment_and_funnel(scorers, anchors, by_src, sidmap, hist, cutoff, seeds=2)
    print(f"  [T2/Funnel] pearson_r={corr['pearson_r']:.3f}, kendall_tau={corr['kendall_tau']:.3f}")

    echo = eval_echo_chamber(scorers, anchors, meta, sidmap, hist, evs[0], k=k_smoke, seeds=2)
    print(f"  [Echo] pos_hist_match={echo['pos_hist_match']:.3f}, neg_hist_match={echo['neg_hist_match']:.3f}")

    pstats = compute_persistence_stats(data_dir)
    strict = eval_strict_survival(
        {"Random": scorers["Random"], "FROG_surv": scorers["FROG_surv"], "PeerGen (joint)": scorers["PeerGen (joint)"]},
        anchors, by_src, pstats, sidmap, hist, cutoff, seeds=2,
    )
    print(f"  [T5 Strict] definitions evaluated={len(strict)}")

    fusion = eval_zscore_fusion(scorers["PeerGen (joint)"], scorers["FROG_surv"], evs)
    print(f"  [Fusion] PeerGen={fusion['mrr_a']:.4f} FROG={fusion['mrr_b']:.4f} Fused={fusion['mrr_fused']:.4f}")

    print("\n=== [9/10] Open-Vocabulary Generation, Bias Audit & Open-Corpus Retrieval ===")
    pop = dict(zip(dataset["pop"]["dst_id"].to_numpy(), dataset["pop"]["n"].to_numpy()))
    rev = ReverseIndex(dataset["sid"], pop, k=k_smoke)
    friends, _, exposed = _load_friends_and_flags(data_dir, [u for u, _, _ in evs[0]], dataset["feat"], dataset["n_users"])
    cheap = make_cheap_generators(rev, topn=20)
    ck_pt = torch.load(pt_ckpt, map_location=device, weights_only=False)
    m_pt = build_peergen_from_cfg(ck_pt["cfg"]).to(device)
    m_pt.load_state_dict(ck_pt["model"])
    dec_pt = PeerGenDecoder(m_pt, k=k_smoke, reverse_index=rev, device=device)

    ck_dpo = torch.load(dpo_ckpt, map_location=device, weights_only=False)
    m_dpo = build_peergen_from_cfg(ck_dpo["cfg"]).to(device)
    m_dpo.load_state_dict(ck_dpo["model"])
    dec_dpo = PeerGenDecoder(m_dpo, k=k_smoke, reverse_index=rev, device=device)

    gens = {
        "Popularity": cheap["popularity"],
        "eps-greedy (0.3)": cheap["eps_greedy"](0.3),
        "Uniform": cheap["uniform"],
        "PeerGen (pretrain, lam=0)": lambda s, h, rng: [c for c, _ in dec_pt.decode(h[-64:] + [MAKE_REQ_TOK], topn=20, lam=0.0)],
        "PeerGen (+PMI, lam=0.25)": lambda s, h, rng: [c for c, _ in dec_pt.decode(h[-64:] + [MAKE_REQ_TOK], topn=20, lam=0.25)],
        "PeerGen (DPO)": lambda s, h, rng: [c for c, _ in dec_dpo.decode(h[-64:] + [MAKE_REQ_TOK], topn=20, lam=0.0)],
    }
    gen_res = eval_generator_suite(
        evs[0], hist, sidmap, rev, gens, scorers["PeerGen (joint)"], friends, pop, exposed,
        dataset["n_users"], topn=20, person_ks=(100, 400), audit_k=50, mcap=50,
    )
    for gname, vals in gen_res.items():
        print(f"  [Gen] {gname:<26} c@10={vals['code_hit10']:.3f} p@400={vals['person_hit400']:.3f} gini={vals['person_gini']:.3f}")

    fof_dir = eval_fof_2hop(data_dir, evs[0], pop, dataset["n_users"], ks=(100, 400), directed=True)
    fof_sym = eval_fof_2hop(data_dir, evs[0], pop, dataset["n_users"], ks=(100, 400), directed=False)
    print(f"  [FoF] directed Hit@400={fof_dir['Hit@400']:.3f}, symmetric Hit@400={fof_sym['Hit@400']:.3f}")

    openret = eval_open_corpus_retrieval(
        data_dir, pt_ckpt, dpo_ckpt, n_cases=40, steps=15, after_frac=0.7,
        n_corpus=300, topn=20, mcap=50, ks=(50, 200), device=device,
    )
    print(f"  [OpenCorpus] methods={list(openret.keys())}")

    print("\n=== [10/10] Serving Latency & Footprint Benchmark ===")
    bench = benchmark_serving(data_dir, str(uni_joint), str(dpo_ckpt), n_users_bench=15, topn=20, device=device)
    print(
        f"  [Serving] params={bench['n_params_m']:.2f}M, rank={bench['rank_ms_per_user']:.2f}ms/user, "
        f"gen={bench['gen_ms_per_user']:.2f}ms/user, mem={bench['resident_gb']:.5f}GB"
    )
    print("\nSMOKE E2E TEST PASSED.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full CPU end-to-end PeerGen smoke test.")
    ap.add_argument("--work-dir", default=None, help="Temporary directory for synthetic data/outputs.")
    args = ap.parse_args()

    if args.work_dir is not None:
        wdir = Path(args.work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        run_all(wdir)
    else:
        with tempfile.TemporaryDirectory(prefix="peergen_smoke_") as tmp:
            run_all(Path(tmp))


if __name__ == "__main__":
    main()
