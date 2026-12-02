"""Vocabulary layout and token encoding helpers for PeerGen."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

PAD: int = 0
BOS: int = 1
DAY: int = 2
UNK: int = 3
EVT_BASE: int = 4
N_EVT: int = 12
K: int = 256
S1: int = EVT_BASE + N_EVT  # 16
S2: int = S1 + K            # 272
S3: int = S2 + K            # 528
VOCAB: int = S3 + K         # 784
MAX_LEN: int = 512
MIN_TOK: int = 8

EVENT_TYPES: tuple[str, ...] = (
    "expose",
    "make_req",
    "ack_accept",
    "ack_reject",
    "del_friend",
    "intimate_op",
    "intimacy_chg",
    "visit",
    "chat",
    "rec_trans",
    "send_heart",
    "auto_friend",
)
ETYPE_ID: dict[str, int] = {name: i for i, name in enumerate(EVENT_TYPES)}

MAKE_REQ_TOK: int = EVT_BASE + ETYPE_ID["make_req"]       # 5
ACK_ACCEPT_TOK: int = EVT_BASE + ETYPE_ID["ack_accept"]   # 6


@dataclass(frozen=True)
class VocabSpec:
    """Configurable token vocabulary specification (defaults match K=256, V=784)."""

    k: int = K
    n_evt: int = N_EVT
    evt_base: int = EVT_BASE
    max_len: int = MAX_LEN

    @property
    def s1(self) -> int:
        return self.evt_base + self.n_evt

    @property
    def s2(self) -> int:
        return self.s1 + self.k

    @property
    def s3(self) -> int:
        return self.s2 + self.k

    @property
    def vocab_size(self) -> int:
        return self.s3 + self.k

    def encode_event(self, etype_id: int) -> int:
        if not (0 <= etype_id < self.n_evt):
            raise ValueError(f"etype_id={etype_id} out of range [0, {self.n_evt})")
        return self.evt_base + int(etype_id)

    def encode_sid(self, c1: int, c2: int, c3: int) -> list[int]:
        for c in (c1, c2, c3):
            if not (0 <= int(c) < self.k):
                raise ValueError(f"SID code {c} out of range [0, {self.k})")
        return [self.s1 + int(c1), self.s2 + int(c2), self.s3 + int(c3)]

    def is_sid_triple(self, t1: int, t2: int, t3: int) -> bool:
        return (
            self.s1 <= t1 < self.s2
            and self.s2 <= t2 < self.s3
            and self.s3 <= t3 < self.vocab_size
        )

    def decode_sid_tokens(self, t1: int, t2: int, t3: int) -> tuple[int, int, int] | None:
        if not self.is_sid_triple(t1, t2, t3):
            return None
        return (int(t1) - self.s1, int(t2) - self.s2, int(t3) - self.s3)

    def extract_history_sids(self, tokens: Sequence[int]) -> set[tuple[int, int, int]]:
        """Extract all SID code triples appearing in a serialized token sequence."""
        found: set[tuple[int, int, int]] = set()
        for i in range(len(tokens) - 2):
            triple = self.decode_sid_tokens(tokens[i], tokens[i + 1], tokens[i + 2])
            if triple is not None:
                found.add(triple)
        return found


DEFAULT_VOCAB = VocabSpec()
