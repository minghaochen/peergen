"""PeerGen backbone Transformer and discriminative survival heads (§3.3, §3.5)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import MAX_LEN, PAD, VOCAB


class CausalBlock(nn.Module):
    """Pre-LN causal Transformer decoder block."""

    def __init__(self, d: int, n_head: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        a = self.ln1(x)
        attn_out, _ = self.attn(a, a, a, attn_mask=mask, need_weights=False, is_causal=is_causal)
        x = x + attn_out
        return x + self.mlp(self.ln2(x))


class PeerGen(nn.Module):
    """Decoder-only Transformer over interleaved event and 3-bank Semantic ID tokens.

    Default configuration matches Table 4: d=512, n_layer=8, n_head=8, vocab=784 (~26M params)
    with weight-tied token embedding and output projection.
    """

    def __init__(
        self,
        vocab: int = VOCAB,
        d: int = 512,
        n_layer: int = 8,
        n_head: int = 8,
        max_len: int = MAX_LEN,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab)
        self.d = int(d)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.max_len = int(max_len)

        self.tok = nn.Embedding(self.vocab_size, self.d, padding_idx=PAD)
        self.pos = nn.Embedding(self.max_len, self.d)
        nn.init.normal_(self.tok.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[PAD].zero_()
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList([CausalBlock(self.d, self.n_head, dropout) for _ in range(self.n_layer)])
        self.ln_f = nn.LayerNorm(self.d)
        self.head = nn.Linear(self.d, self.vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """Return final pre-logit hidden states of shape (B, T, d)."""
        seq_len = idx.shape[1]
        if seq_len > self.max_len:
            idx = idx[:, -self.max_len :]
            seq_len = self.max_len
        pos = torch.arange(seq_len, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None, :, :]
        pad_mask = idx == PAD
        if pad_mask.any():
            causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=idx.device), diagonal=1)
            diag = torch.eye(seq_len, dtype=torch.bool, device=idx.device)
            # Keep diagonal unmasked so left-padded query rows never receive an all -inf softmax.
            blocked = (causal[None, :, :] | pad_mask[:, None, :]) & ~diag[None, :, :]
            mask = torch.zeros_like(blocked, dtype=x.dtype).masked_fill(blocked, float("-inf"))
            mask = mask.repeat_interleave(self.n_head, dim=0)
            is_causal = False
        else:
            mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=x.dtype, device=idx.device), diagonal=1)
            is_causal = True
        for block in self.blocks:
            x = block(x, mask, is_causal=is_causal)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Return next-token logits of shape (B, T, vocab_size)."""
        return self.head(self.hidden(idx))

    def loss(self, idx: torch.Tensor) -> torch.Tensor:
        """Standard autoregressive next-token cross-entropy loss ignoring PAD tokens."""
        logits = self.forward(idx[:, :-1])
        targets = idx[:, 1:].reshape(-1).long()
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets, ignore_index=PAD)


class SurvHead(nn.Module):
    """Lightweight bilinear/MLP survival head scoring (user_repr, cand_feat)."""

    def __init__(self, d_repr: int, feat_dim: int, head_dim: int = 64) -> None:
        super().__init__()
        self.pu = nn.Linear(d_repr, head_dim)
        self.pc = nn.Linear(feat_dim, head_dim)
        self.match = nn.Sequential(
            nn.Linear(3 * head_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def score(self, u: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
        a = self.pu(u)
        b = self.pc(xc)
        return self.match(torch.cat([a, b, a * b], dim=-1)).squeeze(-1)


class UnifiedHeadMM(nn.Module):
    """Multi-modal cross-attention candidate encoder + survival matching head (§3.5).

    Expects concatenated candidate features `xc = [x_self || x_nb_mean]` of dimension
    `feat_dim = 2 * base_dim`, splits each half into profile (`:n_prof`) and behavior
    (`n_prof:`) modalities, aggregates self + neighbor features per modality, fuses
    modalities with cross-modal attention to produce L2-normalized `v_tilde`, and
    scores against L2-normalized projected user state `u_tilde` via `<u_tilde, v_tilde>`
    (or optional interaction MLP when `score_mode="mlp"`).
    """

    def __init__(
        self,
        d_repr: int,
        feat_dim: int,
        n_prof: int = 14,
        head_dim: int = 64,
        score_mode: str = "dot",
    ) -> None:
        super().__init__()
        self.base_dim = feat_dim // 2
        self.n_prof = min(n_prof, max(1, self.base_dim - 1))
        beh_dim = max(1, self.base_dim - self.n_prof)
        self.score_mode = score_mode

        self.pu = nn.Linear(d_repr, head_dim)
        self.f1 = nn.Linear(self.n_prof, head_dim)
        self.f2 = nn.Linear(beh_dim, head_dim)
        self.a1 = nn.Linear(2 * head_dim, head_dim)
        self.a2 = nn.Linear(2 * head_dim, head_dim)
        self.catt = nn.Linear(head_dim, 1)
        if score_mode == "mlp":
            self.match = nn.Sequential(
                nn.Linear(3 * head_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
        else:
            self.match = None

    def user_enc(self, u: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.pu(u), dim=-1)

    def cand_enc(self, xc: torch.Tensor) -> torch.Tensor:
        b, p = self.base_dim, self.n_prof
        x, xnb = xc[:, :b], xc[:, b:]
        h1 = torch.tanh(self.a1(torch.cat([self.f1(x[:, :p]), self.f1(xnb[:, :p])], dim=-1)))
        h2 = torch.tanh(self.a2(torch.cat([self.f2(x[:, p:]), self.f2(xnb[:, p:])], dim=-1)))
        modalities = torch.stack([h1, h2], dim=1)
        weights = torch.softmax(self.catt(modalities), dim=1)
        return F.normalize((weights * modalities).sum(dim=1), dim=-1)

    def score(self, u: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
        u_tilde = self.user_enc(u)
        v_tilde = self.cand_enc(xc)
        if self.match is not None:
            return self.match(torch.cat([u_tilde, v_tilde, u_tilde * v_tilde], dim=-1)).squeeze(-1)
        return (u_tilde * v_tilde).sum(dim=-1)


def make_head(
    head_type: str,
    d_repr: int,
    feat_dim: int,
    head_dim: int = 64,
    n_prof: int = 14,
) -> nn.Module:
    """Instantiate a survival head (`mm`, `mm_mlp`, or `mlp`)."""
    if head_type == "mm":
        return UnifiedHeadMM(d_repr, feat_dim, n_prof=n_prof, head_dim=head_dim, score_mode="dot")
    if head_type == "mm_mlp":
        return UnifiedHeadMM(d_repr, feat_dim, n_prof=n_prof, head_dim=head_dim, score_mode="mlp")
    if head_type == "mlp":
        return SurvHead(d_repr, feat_dim, head_dim=head_dim)
    raise ValueError(f"Unknown head_type '{head_type}'; expected 'mm', 'mm_mlp', or 'mlp'.")


def pad_left(
    seqs: Sequence[Sequence[int]],
    max_len: int = 120,
    pad_id: int = PAD,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Left-pad token sequences so the final token always aligns at index -1."""
    clipped = [list(s[-max_len:]) for s in seqs]
    width = max((len(s) for s in clipped), default=1)
    arr = np.full((len(clipped), width), pad_id, dtype=np.int64)
    for i, s in enumerate(clipped):
        if s:
            arr[i, width - len(s) :] = s
    return torch.as_tensor(arr, dtype=torch.long, device=device)


def build_peergen_from_cfg(cfg: dict) -> PeerGen:
    """Reconstruct a PeerGen backbone from a saved checkpoint config dict."""
    return PeerGen(
        vocab=int(cfg.get("vocab_size", VOCAB)),
        d=int(cfg["d"]),
        n_layer=int(cfg["n_layer"]),
        n_head=int(cfg["n_head"]),
        max_len=int(cfg.get("max_len", MAX_LEN)),
    )
