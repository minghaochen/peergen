"""Stage 3: Discriminative survival head training atop the shared PeerGen backbone (§3.5).

Supports both:
  1. Default frozen backbone (`freeze_backbone=True`): optimizes pairwise logistic
     survival loss L_surv over the frozen backbone hidden state, leaving open-vocabulary
     generation identical by construction.
  2. Optional KL-regularized joint fine-tuning (`freeze_backbone=False`): optimizes
     L_surv + gamma * KL(p_theta || p_ref) from a pretrained/DPO checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from .data_utils import (
    build_dpo_pairs,
    build_pair_histories,
    build_sid_map,
    feat_matrix,
    funnel_time_quantile,
    get_device,
    load_dataset,
    nb_mean_features,
)
from .model import build_peergen_from_cfg, make_head, pad_left
from .vocab import K, MAKE_REQ_TOK, PAD, VocabSpec


def train_unified(
    data_dir: str | os.PathLike[str],
    ckpt_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str] | None = None,
    head_type: str = "mm",
    head_dim: int = 64,
    n_prof: int = 14,
    steps: int = 3000,
    batch_size: int = 48,
    head_lr: float = 1e-3,
    bb_lr: float = 2e-6,
    gamma: float = 1.0,
    freeze_backbone: bool = True,
    before_frac: float | None = 0.7,
    after_frac: float | None = None,
    pair_sample: int = 60_000,
    multi: int = 6,
    pos_mode: str = "survive",
    ctx_cap: int = 120,
    sid_file: str = "sid.parquet",
    seed: int = 0,
    device: str | torch.device | None = None,
) -> Path:
    """Train the discriminative survival head (frozen or KL-regularized joint)."""
    t0 = time.time()
    torch.manual_seed(seed)
    dev = get_device(device)

    cut_frac = after_frac if after_frac is not None else before_frac
    before = None if cut_frac is None else funnel_time_quantile(data_dir, cut_frac)
    dataset = load_dataset(data_dir, n_cases=1000, fast=True, sid_file=sid_file)
    sidmap = build_sid_map(dataset["sid"])
    X, lut = feat_matrix(dataset["feat"])
    Xnb = nb_mean_features(dataset["edges"], X, lut)
    Xc = np.concatenate([X, Xnb], axis=1)
    fdim = int(Xc.shape[1])

    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    vocab = VocabSpec(k=int(cfg.get("k", K)), max_len=int(cfg.get("max_len", 512)))
    d_repr = int(cfg["d"])

    bb = build_peergen_from_cfg(cfg).to(dev)
    bb.load_state_dict(ck["model"])
    head = make_head(head_type, d_repr, fdim, head_dim=head_dim, n_prof=n_prof).to(dev)

    ref = None
    if freeze_backbone:
        bb.eval()
        for p in bb.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(head.parameters(), lr=head_lr, weight_decay=0.0)
    else:
        ref = copy.deepcopy(bb).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(
            [
                {"params": bb.parameters(), "lr": bb_lr},
                {"params": head.parameters(), "lr": head_lr},
            ],
            weight_decay=0.0,
        )

    df_pairs = build_dpo_pairs(
        data_dir, max_pairs=pair_sample, multi=multi, before=before, pos_mode=pos_mode
    )
    pair_hist = build_pair_histories(
        data_dir,
        ((int(r.src_id), float(r.tcut)) for r in df_pairs.itertuples(index=False)),
        sid_file=sid_file,
        max_len=vocab.max_len,
        vocab=vocab,
    )

    pairs: list[tuple[list[int], int, int]] = []
    for r in df_pairs.itertuples(index=False):
        h = pair_hist.get((int(r.src_id), float(r.tcut)))
        if h is not None and int(r.chosen) in sidmap and int(r.rejected) in sidmap:
            pairs.append((h, int(r.chosen), int(r.rejected)))
    if not pairs:
        raise RuntimeError("No valid survival training pairs found for unified head.")

    def feat_vec(uid: int) -> np.ndarray:
        idx = lut.get(int(uid))
        return Xc[idx] if idx is not None else np.zeros(fdim, dtype=np.float32)

    regime = "frozen" if freeze_backbone else f"joint(gamma={gamma},bb_lr={bb_lr})"
    print(
        f"[unified] regime={regime} head={head_type} pairs={len(pairs):,} steps={steps}",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    head.train()
    if not freeze_backbone:
        bb.train()

    for step in range(1, steps + 1):
        pick = rng.choice(len(pairs), size=min(batch_size, len(pairs)), replace=len(pairs) < batch_size)
        bp = [pairs[i] for i in pick]
        seqs = [h + [MAKE_REQ_TOK] for h, _, _ in bp]
        xkl = pad_left(seqs, max_len=ctx_cap + 1, pad_id=PAD, device=dev)

        c_pos = torch.as_tensor(
            np.asarray([feat_vec(c) for _, c, _ in bp], dtype=np.float32), device=dev
        )
        c_neg = torch.as_tensor(
            np.asarray([feat_vec(r) for _, _, r in bp], dtype=np.float32), device=dev
        )

        if freeze_backbone:
            with torch.no_grad():
                u_repr = bb.hidden(xkl)[:, -1]
            l_pres = torch.zeros((), device=dev)
        else:
            h_full = bb.hidden(xkl)
            u_repr = h_full[:, -1]
            logits = bb.head(h_full)
            with torch.no_grad():
                ref_logits = ref(xkl)
            mask = (xkl != PAD).float()
            kl_per_tok = F.kl_div(
                F.log_softmax(logits, dim=-1),
                F.softmax(ref_logits, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            l_pres = (kl_per_tok * mask).sum() / mask.sum().clamp(min=1.0)

        sc_pos = head.score(u_repr, c_pos)
        sc_neg = head.score(u_repr, c_neg)
        l_surv = -F.logsigmoid(sc_pos - sc_neg).mean()
        loss = l_surv + gamma * l_pres

        opt.zero_grad(set_to_none=True)
        loss.backward()
        params = list(head.parameters()) if freeze_backbone else list(bb.parameters()) + list(head.parameters())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 200 == 0 or step == steps:
            acc = (sc_pos > sc_neg).float().mean().item()
            print(
                f"  unified step {step}/{steps} L_surv={l_surv.item():.4f} "
                f"L_pres={l_pres.item():.4f} pref_acc={acc:.3f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    if output_path is None:
        p = Path(ckpt_path)
        suffix = "frozen" if freeze_backbone else "joint"
        output_path = p.with_name(f"{p.stem}_unified_{suffix}.pt")
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": bb.state_dict(),
            "head": head.state_dict(),
            "cfg": cfg,
            "head_type": head_type,
            "head_dim": head_dim,
            "n_prof": n_prof,
            "freeze_backbone": freeze_backbone,
        },
        out_p,
    )
    print(f"[unified] saved -> {out_p} ({time.time() - t0:.1f}s)", flush=True)
    return out_p


def load_unified_scorer(
    ckpt_path: str | os.PathLike[str],
    hist: Mapping[int, list[int]],
    lut: Mapping[int, int],
    Xc: np.ndarray,
    ctx_cap: int = 120,
    device: str | torch.device | None = None,
) -> Callable[[int, np.ndarray], np.ndarray]:
    """Load unified backbone + survival head and return scorer(src_uid, cand_uids)."""
    dev = get_device(device)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    bb = build_peergen_from_cfg(cfg).to(dev)
    bb.load_state_dict(ck["model"])
    bb.eval()

    head = make_head(
        ck.get("head_type", "mm"),
        int(cfg["d"]),
        int(Xc.shape[1]),
        head_dim=int(ck.get("head_dim", 64)),
        n_prof=int(ck.get("n_prof", 14)),
    ).to(dev)
    head.load_state_dict(ck["head"])
    head.eval()

    fdim = int(Xc.shape[1])

    def fvec(uid: int) -> np.ndarray:
        idx = lut.get(int(uid))
        return Xc[idx] if idx is not None else np.zeros(fdim, dtype=np.float32)

    @torch.no_grad()
    def score_fn(u: int, cand: np.ndarray) -> np.ndarray:
        h = hist.get(int(u))
        if not h or len(cand) == 0:
            return np.zeros(len(cand), dtype=np.float32)
        seq = (h + [MAKE_REQ_TOK])[-(ctx_cap + 1) :]
        r = bb.hidden(pad_left([seq], max_len=ctx_cap + 1, pad_id=PAD, device=dev))[0, -1]
        cv = torch.as_tensor(np.asarray([fvec(int(x)) for x in cand], dtype=np.float32), device=dev)
        out = np.empty(len(cand), dtype=np.float32)
        for i in range(0, len(cand), 65536):
            chunk = cv[i : i + 65536]
            out[i : i + 65536] = head.score(r.unsqueeze(0).expand(len(chunk), -1), chunk).cpu().numpy()
        return out

    return score_fn


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train discriminative survival head on PeerGen.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--head-type", default="mm", choices=["mm", "mm_mlp", "mlp"])
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--n-prof", type=int, default=14)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--bb-lr", type=float, default=2e-6)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--freeze-backbone", dest="freeze_backbone", action="store_true", default=True)
    ap.add_argument("--joint", dest="freeze_backbone", action="store_false")
    ap.add_argument(
        "--before-frac",
        "--after-frac",
        dest="before_frac",
        type=float,
        default=0.7,
        help="Train on survival anchors strictly before this temporal quantile (default: 0.7).",
    )
    ap.add_argument("--pair-sample", type=int, default=60000)
    ap.add_argument("--multi", type=int, default=6)
    ap.add_argument("--pos-mode", default="survive", choices=["survive", "accept"])
    ap.add_argument("--sid-file", default="sid.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    parsed = ap.parse_args() if args is None else args

    train_unified(
        data_dir=parsed.data_dir,
        ckpt_path=parsed.ckpt,
        output_path=parsed.output,
        head_type=parsed.head_type,
        head_dim=parsed.head_dim,
        n_prof=parsed.n_prof,
        steps=parsed.steps,
        batch_size=parsed.bs,
        head_lr=parsed.head_lr,
        bb_lr=parsed.bb_lr,
        gamma=parsed.gamma,
        freeze_backbone=parsed.freeze_backbone,
        before_frac=parsed.before_frac,
        pair_sample=parsed.pair_sample,
        multi=parsed.multi,
        pos_mode=parsed.pos_mode,
        sid_file=parsed.sid_file,
        seed=parsed.seed,
        device=parsed.device,
    )


if __name__ == "__main__":
    main()
