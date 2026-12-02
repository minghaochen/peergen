"""Stage 2: Lifecycle Direct Preference Optimization (DPO) alignment (§3.4).

Aligns generation toward 30-day relationship survival using same-source pairs:
  chosen   = accepted AND intimacy_gain_30d > 0
  rejected = explicit_neg OR NOT clicked   (exposed-but-failed)
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data_utils import (
    build_dpo_pairs,
    build_pair_histories,
    build_sid_map,
    duckdb_connect,
    funnel_time_quantile,
    get_device,
    normalize_path,
)
from .model import build_peergen_from_cfg, pad_left
from .vocab import K, MAKE_REQ_TOK, PAD, VocabSpec


def sid_logp_batch(
    model: torch.nn.Module,
    batch: torch.Tensor,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Compute sum log-probability of the trailing 3 SID tokens given prefix."""
    seq_len = batch.shape[1]
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        logits = model(batch)
    logp = torch.log_softmax(logits.float(), dim=-1)
    b = torch.arange(batch.shape[0], device=batch.device)
    return (
        logp[b, seq_len - 4, batch[:, seq_len - 3]]
        + logp[b, seq_len - 3, batch[:, seq_len - 2]]
        + logp[b, seq_len - 2, batch[:, seq_len - 1]]
    )


def train_dpo(
    data_dir: str | os.PathLike[str],
    ckpt_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str] | None = None,
    steps: int = 1200,
    beta: float = 0.1,
    lr: float = 5e-6,
    batch_size: int = 32,
    multi: int = 6,
    max_pairs: int = 400_000,
    before_frac: float | None = 0.7,
    pos_mode: str = "survive",
    ctx_cap: int = 120,
    sid_file: str = "sid.parquet",
    seed: int = 0,
    device: str | torch.device | None = None,
) -> Path:
    """Fine-tune pretrained PeerGen with lifecycle DPO on survival preference pairs."""
    t0 = time.time()
    torch.manual_seed(seed)
    dev = get_device(device)
    use_amp = dev.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not use_bf16)

    before = None
    if before_frac is not None:
        before = funnel_time_quantile(data_dir, before_frac)
        print(f"[dpo] temporal split: using anchors < quantile {before_frac} (epoch={before:.0f})", flush=True)

    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    vocab = VocabSpec(k=int(cfg.get("k", K)), max_len=int(cfg.get("max_len", 512)))

    model = build_peergen_from_cfg(cfg).to(dev)
    model.load_state_dict(ck["model"])
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="dpo_sid")
    try:
        sid_df = con.execute(f"SELECT * FROM read_parquet('{root}/{sid_file}')").df()
    finally:
        con.close()
    sidmap = build_sid_map(sid_df)

    pairs_df = build_dpo_pairs(
        data_dir, max_pairs=max_pairs, multi=multi, before=before, pos_mode=pos_mode
    )
    pair_hist = build_pair_histories(
        data_dir,
        ((int(r.src_id), float(r.tcut)) for r in pairs_df.itertuples(index=False)),
        sid_file=sid_file,
        max_len=vocab.max_len,
        vocab=vocab,
    )

    samples: list[tuple[list[int], list[int]]] = []
    for row in pairs_df.itertuples(index=False):
        h = pair_hist.get((int(row.src_id), float(row.tcut)))
        cs = sidmap.get(int(row.chosen))
        rs = sidmap.get(int(row.rejected))
        if not h or cs is None or rs is None:
            continue
        prefix = (h + [MAKE_REQ_TOK])[-(ctx_cap + 1) :]
        samples.append((prefix + vocab.encode_sid(*cs), prefix + vocab.encode_sid(*rs)))

    if not samples:
        raise RuntimeError("No valid DPO preference pairs constructed.")
    print(f"[dpo] samples={len(samples):,} steps={steps} beta={beta}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    model.train()
    for step in range(1, steps + 1):
        pick = rng.choice(len(samples), size=min(batch_size, len(samples)), replace=False)
        chosen_batch = pad_left([samples[i][0] for i in pick], max_len=ctx_cap + 4, pad_id=PAD, device=dev)
        reject_batch = pad_left([samples[i][1] for i in pick], max_len=ctx_cap + 4, pad_id=PAD, device=dev)

        lp_ch = sid_logp_batch(model, chosen_batch, use_amp=use_amp, amp_dtype=amp_dtype)
        lp_rj = sid_logp_batch(model, reject_batch, use_amp=use_amp, amp_dtype=amp_dtype)
        with torch.no_grad():
            rf_ch = sid_logp_batch(ref, chosen_batch, use_amp=use_amp, amp_dtype=amp_dtype)
            rf_rj = sid_logp_batch(ref, reject_batch, use_amp=use_amp, amp_dtype=amp_dtype)

        margins = (lp_ch - rf_ch) - (lp_rj - rf_rj)
        loss = -F.logsigmoid(beta * margins).mean()
        pref_acc = (margins > 0).float().mean()

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 50 == 0 or step == steps:
            print(
                f"  dpo step {step}/{steps} loss={loss.item():.4f} "
                f"pref_acc={pref_acc.item():.3f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    if output_path is None:
        p = Path(ckpt_path)
        output_path = p.with_name(f"{p.stem}_dpo.pt")
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_p)
    print(f"[dpo] saved -> {out_p} ({time.time() - t0:.1f}s)", flush=True)
    return out_p


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Lifecycle DPO alignment for PeerGen.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--multi", type=int, default=6)
    ap.add_argument("--max-pairs", type=int, default=400000)
    ap.add_argument("--before-frac", type=float, default=0.7)
    ap.add_argument("--pos-mode", default="survive", choices=["survive", "accept"])
    ap.add_argument("--sid-file", default="sid.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    parsed = ap.parse_args() if args is None else args

    train_dpo(
        data_dir=parsed.data_dir,
        ckpt_path=parsed.ckpt,
        output_path=parsed.output,
        steps=parsed.steps,
        beta=parsed.beta,
        lr=parsed.lr,
        batch_size=parsed.bs,
        multi=parsed.multi,
        max_pairs=parsed.max_pairs,
        before_frac=parsed.before_frac,
        pos_mode=parsed.pos_mode,
        sid_file=parsed.sid_file,
        seed=parsed.seed,
        device=parsed.device,
    )


if __name__ == "__main__":
    main()
