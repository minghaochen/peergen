"""Stage 1: Label-free autoregressive pretraining over serialized event windows (§3.3)."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data_utils import get_device
from .model import PeerGen
from .vocab import K, MAX_LEN, VocabSpec


def pretrain(
    data_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    windows_file: str = "windows_train.npy",
    d: int = 512,
    n_layer: int = 8,
    n_head: int = 8,
    k: int = K,
    max_len: int = MAX_LEN,
    epochs: int = 1,
    batch_size: int = 24,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    max_steps: int | None = None,
    frac: float = 1.0,
    amp: bool = True,
    tag: str | None = None,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> Path:
    """Pretrain PeerGen decoder-only Transformer via next-token prediction."""
    t0 = time.time()
    torch.manual_seed(seed)
    dev = get_device(device)
    use_amp = bool(amp and dev.type == "cuda")

    X = np.load(Path(data_dir) / windows_file)
    if len(X) < 2:
        raise ValueError(f"Need at least 2 training windows in {windows_file}, got {len(X)}.")
    n_val = min(max(16, int(len(X) * 0.02)), max(1, len(X) // 5))
    if len(X) >= 12800:
        n_val = max(256, int(len(X) * 0.02))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    X_val = torch.from_numpy(X[perm[:n_val]].astype(np.int64))
    X_tr = torch.from_numpy(X[perm[n_val:]].astype(np.int64))
    if 0.0 < frac < 1.0:
        n_keep = max(1, int(len(X_tr) * frac))
        X_tr = X_tr[:n_keep]

    eff_bs = min(batch_size, len(X_tr))
    dl = DataLoader(TensorDataset(X_tr), batch_size=eff_bs, shuffle=True, drop_last=len(X_tr) > eff_bs)

    vocab = VocabSpec(k=k, max_len=min(max_len, int(X.shape[1])))
    model = PeerGen(
        vocab=vocab.vocab_size,
        d=d,
        n_layer=n_layer,
        n_head=n_head,
        max_len=vocab.max_len,
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = max(1, len(dl))
    total_steps = int(max_steps or steps_per_epoch * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pct_start = 0.05 if int(total_steps * 0.05) >= 2 else min(0.5, 2.0 / max(total_steps, 4))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(total_steps, 4), pct_start=pct_start
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"[pretrain] device={dev} windows={len(X_tr):,} val={len(X_val):,} "
        f"params={n_params / 1e6:.2f}M total_steps={total_steps:,}",
        flush=True,
    )

    step = 0
    val_loss = float("nan")
    for ep in range(epochs):
        model.train()
        running = 0.0
        n_batches = 0
        for (batch,) in dl:
            batch = batch.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model.loss(batch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += float(loss.item())
            n_batches += 1
            step += 1
            if step % 50 == 0:
                print(
                    f"  ep{ep} step {step}/{total_steps} loss={running / n_batches:.4f} "
                    f"({(time.time() - t0) / step:.3f}s/step)",
                    flush=True,
                )
            if max_steps is not None and step >= max_steps:
                break

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            losses = [
                float(model.loss(X_val[j : j + eff_bs].to(dev)).item())
                for j in range(0, len(X_val), eff_bs)
            ]
        val_loss = float(np.mean(losses))
        print(
            f"  epoch {ep}: train_loss={running / max(n_batches, 1):.4f} "
            f"val_loss={val_loss:.4f} elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        if max_steps is not None and step >= max_steps:
            break

    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    name = tag or f"peergen_d{d}L{n_layer}"
    ckpt_path = out_dir_path / f"{name}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": {
                "d": d,
                "n_layer": n_layer,
                "n_head": n_head,
                "vocab_size": vocab.vocab_size,
                "k": k,
                "max_len": vocab.max_len,
            },
            "val_loss": val_loss,
        },
        ckpt_path,
    )
    print(f"[pretrain] saved -> {ckpt_path}", flush=True)
    return ckpt_path


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pretrain PeerGen backbone on serialized windows.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--windows", default="windows_train.npy")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    parsed = ap.parse_args() if args is None else args

    pretrain(
        data_dir=parsed.data_dir,
        output_dir=parsed.output_dir,
        windows_file=parsed.windows,
        d=parsed.d,
        n_layer=parsed.layers,
        n_head=parsed.heads,
        k=parsed.k,
        max_len=parsed.max_len,
        epochs=parsed.epochs,
        batch_size=parsed.bs,
        lr=parsed.lr,
        max_steps=parsed.max_steps,
        frac=parsed.frac,
        amp=not parsed.no_amp,
        tag=parsed.tag,
        seed=parsed.seed,
        device=parsed.device,
    )


if __name__ == "__main__":
    main()
