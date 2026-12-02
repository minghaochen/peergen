"""Stage 1: Bucketed DuckDB event-stream serialization (§3.2).

Streams events from events_l1/*.parquet by source-player hash bucket, joins
target Semantic IDs, serializes each user's chronological interaction history
as `[BOS] [evt] c1 c2 c3 ...`, and slices sliding windows of length L=512 with
stride 256 (50% overlap).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from .data_utils import duckdb_connect, normalize_path
from .vocab import BOS, K, MAX_LEN, MIN_TOK, PAD, UNK, VocabSpec


def _flush_windows(
    toks: list[int],
    rows: list[np.ndarray],
    max_len: int = MAX_LEN,
    stride: int = MAX_LEN // 2,
    min_tok: int = MIN_TOK,
) -> None:
    if len(toks) < min_tok:
        return
    limit = max(1, len(toks))
    for start in range(0, limit, stride):
        window = toks[start : start + max_len]
        padded = window + [PAD] * (max_len - len(window))
        rows.append(np.asarray(padded, dtype=np.int16))
        if start + max_len >= len(toks):
            break


def build_windows(
    data_dir: str | os.PathLike[str],
    split_upto: str = "train",
    sid_file: str = "sid.parquet",
    max_events: int = 400,
    buckets: int = 32,
    limit_buckets: int | None = None,
    max_len: int = MAX_LEN,
    stride: int = MAX_LEN // 2,
    k: int = K,
    strict_split: bool = False,
    suffix: str = "",
    memory_limit: str = "16GB",
    threads: int = 4,
) -> np.ndarray:
    """Serialize event streams into padded sliding token windows (.npy)."""
    t0 = time.time()
    split_map = {
        "train": "'train'",
        "val": "'val'" if strict_split else "'train','val'",
        "test": "'test'" if strict_split else "'train','val','test'",
    }
    if split_upto not in split_map:
        raise ValueError(f"Unsupported split '{split_upto}'; expected one of {list(split_map)}")
    split_filter = split_map[split_upto]

    vocab = VocabSpec(k=k, max_len=max_len)
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag=f"seq_{split_upto}", memory_limit=memory_limit, threads=threads)
    rows: list[np.ndarray] = []
    n_users = 0
    try:
        con.execute(f"CREATE OR REPLACE VIEW sid AS SELECT * FROM read_parquet('{root}/{sid_file}')")
        n_bucket_run = min(buckets, limit_buckets or buckets)
        for b in range(n_bucket_run):
            q = f"""
                SELECT e.src_id, e.etype_id, s.c1, s.c2, s.c3
                FROM read_parquet('{root}/events_l1/*.parquet') e
                LEFT JOIN sid s ON e.dst_id = s.uid_id
                WHERE e.split IN ({split_filter})
                  AND e.src_id > 0
                  AND e.src_id % {int(buckets)} = {int(b)}
                ORDER BY e.src_id, e.ts
            """
            reader = con.execute(q).fetch_record_batch(200_000)
            cur_uid = -1
            toks: list[int] = []
            cnt = 0
            for batch in reader:
                d = batch.to_pydict()
                for u, et, c1, c2, c3 in zip(
                    d["src_id"], d["etype_id"], d["c1"], d["c2"], d["c3"]
                ):
                    if u != cur_uid:
                        _flush_windows(toks, rows, max_len=max_len, stride=stride)
                        if cur_uid >= 0:
                            n_users += 1
                        cur_uid = int(u)
                        toks = [BOS]
                        cnt = 0
                    if cnt >= max_events:
                        continue
                    cnt += 1
                    toks.append(vocab.encode_event(int(et)))
                    if c1 is None:
                        toks.append(UNK)
                    else:
                        toks.extend(vocab.encode_sid(int(c1), int(c2), int(c3)))
            _flush_windows(toks, rows, max_len=max_len, stride=stride)
            if cur_uid >= 0:
                n_users += 1
            print(
                f"[{time.time() - t0:.1f}s] bucket {b + 1}/{n_bucket_run} (of {buckets}): "
                f"users={n_users:,}, windows={len(rows):,}",
                flush=True,
            )
    finally:
        con.close()

    X = np.stack(rows) if rows else np.zeros((0, max_len), dtype=np.int16)
    out_path = Path(data_dir) / f"windows_{split_upto}{suffix}.npy"
    np.save(out_path, X)
    print(
        f"[{time.time() - t0:.1f}s] saved {out_path}: shape={X.shape}, users={n_users:,}",
        flush=True,
    )
    return X


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Serialize L1 event streams into token windows.")
    ap.add_argument("--data-dir", required=True, help="Processed parquet directory.")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--sid-file", default="sid.parquet")
    ap.add_argument("--max-events", type=int, default=400)
    ap.add_argument("--buckets", type=int, default=32)
    ap.add_argument("--limit-buckets", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--stride", type=int, default=MAX_LEN // 2)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--strict-split", action="store_true", help="Only include events from --split.")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--memory-limit", default="16GB")
    ap.add_argument("--threads", type=int, default=4)
    parsed = ap.parse_args() if args is None else args

    build_windows(
        data_dir=parsed.data_dir,
        split_upto=parsed.split,
        sid_file=parsed.sid_file,
        max_events=parsed.max_events,
        buckets=parsed.buckets,
        limit_buckets=parsed.limit_buckets,
        max_len=parsed.max_len,
        stride=parsed.stride,
        k=parsed.k,
        strict_split=parsed.strict_split,
        suffix=parsed.suffix,
        memory_limit=parsed.memory_limit,
        threads=parsed.threads,
    )


if __name__ == "__main__":
    main()
