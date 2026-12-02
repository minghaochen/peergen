"""Shared data loading, feature engineering, temporal splitting, and DuckDB utilities."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

import duckdb
import numpy as np
import pandas as pd
import torch

from .vocab import BOS, DEFAULT_VOCAB, MAX_LEN, UNK, VocabSpec

REL_EVENT_IDS = (1, 2, 9, 11)  # make_req, ack_accept, rec_trans, auto_friend


def get_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve computation device cleanly, defaulting to CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_path(path: str | os.PathLike[str]) -> str:
    """Return forward-slash string path suitable for DuckDB SQL."""
    return str(Path(path)).replace("\\", "/")


def duckdb_connect(
    work_dir: str | os.PathLike[str] | None = None,
    tag: str = "peergen",
    memory_limit: str = "16GB",
    threads: int = 4,
) -> duckdb.DuckDBPyConnection:
    """Create a configured DuckDB connection with an isolated temporary spill directory."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={int(threads)}")
    con.execute("SET preserve_insertion_order=false")
    base_tmp = Path(tempfile.gettempdir())
    tmp_dir = base_tmp / f"_duckdb_tmp_{tag}_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{normalize_path(tmp_dir)}'")
    return con


def _event_relation(data_dir: str, file_name: str, etype_clause: str) -> str:
    """Use partitioned event file when available; otherwise scan events_l1/*.parquet."""
    candidate = Path(data_dir) / "events_l1" / file_name
    if candidate.exists():
        return f"read_parquet('{normalize_path(candidate)}') WHERE {etype_clause}"
    return f"read_parquet('{data_dir}/events_l1/*.parquet') WHERE {etype_clause}"


def load_dataset(
    data_dir: str | os.PathLike[str],
    n_pairs: int = 3_000_000,
    n_edges: int = 8_000_000,
    n_cases: int = 1000,
    fast: bool = True,
    sid_file: str = "sid.parquet",
    memory_limit: str = "16GB",
    threads: int = 4,
) -> dict:
    """Load training pairs, snapshot edges, features, semantic IDs, and popularity counts."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="load", memory_limit=memory_limit, threads=threads)
    try:
        uid_map_path = Path(data_dir) / "uid_map.parquet"
        if uid_map_path.exists():
            n_users = int(
                con.execute(f"SELECT MAX(uid_id) FROM read_parquet('{root}/uid_map.parquet')").fetchone()[0]
            ) + 1
        else:
            n_users = int(
                con.execute(f"SELECT MAX(uid_id) FROM read_parquet('{root}/user_feat.parquet')").fetchone()[0]
            ) + 1

        if fast:
            pair_sql = _event_relation(root, "make_req.parquet", "split='train' AND etype_id=1 AND dst_id > 0")
            tr_src_sql = (
                "SELECT DISTINCT src_id FROM "
                + _event_relation(root, "make_req.parquet", "split='train' AND etype_id=1")
            )
            cand_sql = (
                "SELECT DISTINCT dst_id FROM "
                + _event_relation(root, "make_req.parquet", "split='train' AND etype_id=1 AND dst_id > 0")
            )
        else:
            pair_sql = (
                f"read_parquet('{root}/events_l1/*.parquet') "
                f"WHERE split='train' AND dst_id > 0 AND etype_id IN {REL_EVENT_IDS}"
            )
            tr_src_sql = (
                f"SELECT DISTINCT src_id FROM read_parquet('{root}/events_l1/*.parquet') "
                f"WHERE split='train' USING SAMPLE 20000000 ROWS"
            )
            exp_rel = _event_relation(root, "expose.parquet", "split='train' AND etype_id=0 AND dst_id > 0")
            req_rel = _event_relation(root, "make_req.parquet", "split='train' AND etype_id=1 AND dst_id > 0")
            cand_sql = (
                f"SELECT DISTINCT dst_id FROM {exp_rel} USING SAMPLE 4000000 ROWS "
                f"UNION SELECT DISTINCT dst_id FROM {req_rel}"
            )

        pairs = con.execute(
            f"SELECT src_id, dst_id FROM {pair_sql} USING SAMPLE {int(n_pairs)} ROWS"
        ).df().to_numpy(dtype=np.int64)

        edges = con.execute(
            f"SELECT uid_id, friend_id FROM read_parquet('{root}/graph_snapshot.parquet') "
            f"USING SAMPLE {int(n_edges)} ROWS"
        ).df().to_numpy(dtype=np.int64)

        ack_rel = _event_relation(root, "ack.parquet", "split='train' AND etype_id=2 AND dst_id > 0")
        pop = con.execute(f"SELECT dst_id, COUNT(*) AS n FROM {ack_rel} GROUP BY dst_id").df()
        cand_pool = con.execute(cand_sql).df()["dst_id"].to_numpy(dtype=np.int64)
        sid = con.execute(f"SELECT * FROM read_parquet('{root}/{sid_file}')").df()
        feat = con.execute(f"SELECT * FROM read_parquet('{root}/user_feat.parquet')").df()
    finally:
        con.close()

    return {
        "n_users": n_users,
        "pairs": pairs,
        "edges": edges,
        "sid": sid,
        "feat": feat,
        "pop": pop,
        "cand_pool": cand_pool,
    }


def feat_matrix(feat_df: pd.DataFrame) -> tuple[np.ndarray, dict[int, int]]:
    """Standardize user profile/behavior features: log1p(clip(x, 0)) followed by z-score."""
    df = feat_df.fillna(0)
    uids = df["uid_id"].to_numpy(dtype=np.int64)
    X = df.drop(columns=["uid_id"]).to_numpy(dtype=np.float32)
    X = np.log1p(np.clip(X, 0.0, None))
    std = X.std(axis=0)
    X = (X - X.mean(axis=0)) / np.where(std > 1e-6, std, 1.0)
    lut = {int(u): i for i, u in enumerate(uids)}
    return X.astype(np.float32), lut


def nb_mean_features(
    edges: np.ndarray,
    X: np.ndarray,
    lut: Mapping[int, int],
    n_nb: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Compute mean feature vector over up to n_nb sampled 1-hop graph neighbors."""
    rng = np.random.default_rng(seed)
    nb: dict[int, list[int]] = {}
    for a, b in edges:
        ia, ib = lut.get(int(a)), lut.get(int(b))
        if ia is not None and ib is not None:
            nb.setdefault(ia, []).append(ib)
    Xnb = X.copy()
    for i, lst in nb.items():
        if len(lst) > n_nb:
            pick = rng.choice(lst, size=n_nb, replace=False)
        else:
            pick = np.asarray(lst, dtype=np.int64)
        Xnb[i] = X[pick].mean(axis=0)
    return Xnb.astype(np.float32)


def build_sid_map(sid_df: pd.DataFrame) -> dict[int, tuple[int, int, int]]:
    """Map uid_id -> (c1, c2, c3)."""
    return {
        int(r.uid_id): (int(r.c1), int(r.c2), int(r.c3))
        for r in sid_df.itertuples(index=False)
    }


def funnel_time_quantile(
    data_dir: str | os.PathLike[str],
    q: float,
    memory_limit: str = "16GB",
    threads: int = 4,
) -> float:
    """Compute the q-quantile epoch timestamp over survived funnel anchors."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="tquant", memory_limit=memory_limit, threads=threads)
    try:
        val = con.execute(
            f"SELECT quantile_cont(EPOCH(ts), {float(q)}) "
            f"FROM read_parquet('{root}/funnel/*.parquet') "
            f"WHERE accepted AND intimacy_gain_30d > 0 AND src_id > 0"
        ).fetchone()[0]
    finally:
        con.close()
    if val is None:
        raise ValueError("No survived funnel anchors found to compute temporal quantile.")
    return float(val)


def load_survival_anchors(
    data_dir: str | os.PathLike[str],
    after: float | None = None,
    n_cases: int | None = None,
    pos_cond: str = "accepted AND intimacy_gain_30d > 0",
    min_neg: int = 3,
    memory_limit: str = "16GB",
    threads: int = 4,
) -> list[tuple[int, int, np.ndarray, float]]:
    """Load (src_id, pos_dst_id, neg_dst_ids, cutoff_epoch) anchors from funnel logs."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="anchors", memory_limit=memory_limit, threads=threads)
    try:
        con.execute(
            f"CREATE OR REPLACE TABLE surv_srcs AS "
            f"SELECT DISTINCT src_id FROM read_parquet('{root}/funnel/*.parquet') "
            f"WHERE {pos_cond} AND src_id > 0"
        )
        pos_expr = pos_cond.replace("accepted", "f.accepted").replace(
            "intimacy_gain_30d", "f.intimacy_gain_30d"
        )
        df = con.execute(
            f"SELECT f.src_id, f.dst_id, EPOCH(f.ts) AS tcut, CAST({pos_expr} AS INT) AS surv "
            f"FROM read_parquet('{root}/funnel/*.parquet') f "
            f"SEMI JOIN surv_srcs s ON f.src_id = s.src_id "
            f"WHERE f.dst_id > 0"
        ).df()
    finally:
        con.close()

    anchors: list[tuple[int, int, np.ndarray, float]] = []
    for src, grp in df.groupby("src_id"):
        pos = grp[grp["surv"] == 1]
        neg = grp[grp["surv"] == 0]
        if len(pos) == 0 or len(neg) < min_neg:
            continue
        first_pos = pos.sort_values("tcut").iloc[0]
        tcut = float(first_pos["tcut"])
        if after is not None and tcut < after:
            continue
        pos_dst = int(first_pos["dst_id"])
        negs = neg["dst_id"].to_numpy(dtype=np.int64)
        negs = negs[negs != pos_dst]
        if len(negs) < min_neg:
            continue
        anchors.append((int(src), pos_dst, negs, tcut))
        if n_cases is not None and len(anchors) >= n_cases:
            break
    return anchors


def make_eval_pool(
    anchors: Iterable[tuple[int, int, np.ndarray, float]],
    sidmap: Mapping[int, tuple[int, int, int]],
    hist: Mapping[int, list[int]],
    seed: int = 0,
    n_neg: int = 49,
    min_neg: int = 3,
) -> list[tuple[int, int, np.ndarray]]:
    """Sample exposed-pool evaluation tuples (src, pos_dst, [pos_dst, neg_1, ...])."""
    rng = np.random.default_rng(seed)
    ev: list[tuple[int, int, np.ndarray]] = []
    for src, pos, negs, _ in anchors:
        if src not in hist or pos not in sidmap:
            continue
        valid_negs = np.array([int(x) for x in negs if int(x) in sidmap], dtype=np.int64)
        if len(valid_negs) < min_neg:
            continue
        if len(valid_negs) > n_neg:
            valid_negs = rng.choice(valid_negs, size=n_neg, replace=False)
        cand = np.concatenate([np.array([pos], dtype=np.int64), valid_negs])
        ev.append((int(src), int(pos), cand))
    return ev


def build_histories_cutoff(
    data_dir: str | os.PathLike[str],
    cutoff: Mapping[int, float],
    sid_file: str = "sid.parquet",
    max_len: int = MAX_LEN,
    vocab: VocabSpec = DEFAULT_VOCAB,
    memory_limit: str = "16GB",
    threads: int = 4,
) -> dict[int, list[int]]:
    """Build strictly causal token histories containing only events with ts < cutoff[src]."""
    if not cutoff:
        return {}
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="histcut", memory_limit=memory_limit, threads=threads)
    cap = max_len - 8
    hist: dict[int, list[int]] = {}
    try:
        con.execute("CREATE OR REPLACE TABLE ev_users AS SELECT UNNEST(?) AS u", [[int(x) for x in cutoff]])
        q = f"""
            SELECT e.src_id, EPOCH(e.ts) AS te, e.etype_id, s.c1, s.c2, s.c3
            FROM read_parquet('{root}/events_l1/*.parquet') e
            SEMI JOIN ev_users u ON e.src_id = u.u
            LEFT JOIN read_parquet('{root}/{sid_file}') s ON e.dst_id = s.uid_id
            WHERE e.src_id > 0
            ORDER BY e.src_id, e.ts
        """
        cur = -1
        toks: list[int] = []
        tc = 0.0
        reader = con.execute(q).fetch_record_batch(200_000)
        for batch in reader:
            d = batch.to_pydict()
            for u, te, et, c1, c2, c3 in zip(
                d["src_id"], d["te"], d["etype_id"], d["c1"], d["c2"], d["c3"]
            ):
                if u != cur:
                    if cur >= 0 and len(toks) > 1:
                        hist[cur] = toks[-cap:]
                    cur = int(u)
                    toks = [BOS]
                    tc = float(cutoff[cur])
                if te is None or float(te) >= tc:
                    continue
                toks.append(vocab.encode_event(int(et)))
                if c1 is None:
                    toks.append(UNK)
                else:
                    toks.extend(vocab.encode_sid(int(c1), int(c2), int(c3)))
        if cur >= 0 and len(toks) > 1:
            hist[cur] = toks[-cap:]
    finally:
        con.close()
    return hist


def build_histories_split(
    data_dir: str | os.PathLike[str],
    uids: Iterable[int],
    splits: tuple[str, ...] = ("train", "val"),
    sid_file: str = "sid.parquet",
    max_len: int = MAX_LEN,
    vocab: VocabSpec = DEFAULT_VOCAB,
    memory_limit: str = "16GB",
    threads: int = 4,
) -> dict[int, list[int]]:
    """Build interaction histories restricted to the given log splits."""
    uid_list = [int(u) for u in set(uids)]
    if not uid_list:
        return {}
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="histsplit", memory_limit=memory_limit, threads=threads)
    cap = max_len - 8
    split_sql = ",".join(f"'{s}'" for s in splits)
    hist: dict[int, list[int]] = {}
    try:
        con.execute("CREATE OR REPLACE TABLE ev_users AS SELECT UNNEST(?) AS u", [uid_list])
        q = f"""
            SELECT e.src_id, e.etype_id, s.c1, s.c2, s.c3
            FROM read_parquet('{root}/events_l1/*.parquet') e
            SEMI JOIN ev_users u ON e.src_id = u.u
            LEFT JOIN read_parquet('{root}/{sid_file}') s ON e.dst_id = s.uid_id
            WHERE e.split IN ({split_sql}) AND e.src_id > 0
            ORDER BY e.src_id, e.ts
        """
        cur = -1
        toks: list[int] = []
        reader = con.execute(q).fetch_record_batch(200_000)
        for batch in reader:
            d = batch.to_pydict()
            for u, et, c1, c2, c3 in zip(d["src_id"], d["etype_id"], d["c1"], d["c2"], d["c3"]):
                if u != cur:
                    if cur >= 0 and len(toks) > 1:
                        hist[cur] = toks[-cap:]
                    cur = int(u)
                    toks = [BOS]
                toks.append(vocab.encode_event(int(et)))
                if c1 is None:
                    toks.append(UNK)
                else:
                    toks.extend(vocab.encode_sid(int(c1), int(c2), int(c3)))
        if cur >= 0 and len(toks) > 1:
            hist[cur] = toks[-cap:]
    finally:
        con.close()
    return hist


def build_pair_histories(
    data_dir: str | os.PathLike[str],
    src_tcuts: Iterable[tuple[int, float]],
    sid_file: str = "sid.parquet",
    max_len: int = MAX_LEN,
    vocab: VocabSpec = DEFAULT_VOCAB,
    memory_limit: str = "16GB",
    threads: int = 4,
) -> dict[tuple[int, float], list[int]]:
    """Build strictly causal token histories truncated at each pair's own anchor timestamp."""
    by_user: dict[int, set[float]] = {}
    for u, tc in src_tcuts:
        by_user.setdefault(int(u), set()).add(float(tc))
    if not by_user:
        return {}

    sorted_cuts = {u: sorted(tcs) for u, tcs in by_user.items()}
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="pairhist", memory_limit=memory_limit, threads=threads)
    cap = max_len - 8
    hist: dict[tuple[int, float], list[int]] = {}
    try:
        con.execute("CREATE OR REPLACE TABLE ev_users AS SELECT UNNEST(?) AS u", [list(sorted_cuts.keys())])
        q = f"""
            SELECT e.src_id, EPOCH(e.ts) AS te, e.etype_id, s.c1, s.c2, s.c3
            FROM read_parquet('{root}/events_l1/*.parquet') e
            SEMI JOIN ev_users u ON e.src_id = u.u
            LEFT JOIN read_parquet('{root}/{sid_file}') s ON e.dst_id = s.uid_id
            WHERE e.src_id > 0
            ORDER BY e.src_id, e.ts
        """
        cur = -1
        toks: list[int] = []
        tcs: list[float] = []
        ptr = 0

        def _flush_remaining() -> None:
            nonlocal ptr
            if cur >= 0 and len(toks) > 1:
                while ptr < len(tcs):
                    hist[(cur, tcs[ptr])] = toks[-cap:]
                    ptr += 1

        for batch in con.execute(q).fetch_record_batch(200_000):
            d = batch.to_pydict()
            for u, te, et, c1, c2, c3 in zip(
                d["src_id"], d["te"], d["etype_id"], d["c1"], d["c2"], d["c3"]
            ):
                if u != cur:
                    _flush_remaining()
                    cur = int(u)
                    toks = [BOS]
                    tcs = sorted_cuts[cur]
                    ptr = 0
                if te is None:
                    continue
                te_f = float(te)
                while ptr < len(tcs) and te_f >= tcs[ptr]:
                    if len(toks) > 1:
                        hist[(cur, tcs[ptr])] = toks[-cap:]
                    ptr += 1
                if ptr >= len(tcs):
                    continue
                toks.append(vocab.encode_event(int(et)))
                if c1 is None:
                    toks.append(UNK)
                else:
                    toks.extend(vocab.encode_sid(int(c1), int(c2), int(c3)))
        _flush_remaining()
    finally:
        con.close()
    return hist


def build_dpo_pairs(
    data_dir: str | os.PathLike[str],
    max_pairs: int = 400_000,
    multi: int = 6,
    before: float | None = None,
    pos_mode: str = "survive",
    memory_limit: str = "16GB",
    threads: int = 4,
) -> pd.DataFrame:
    """Construct same-source preference pairs (chosen > rejected) with anchor epoch `tcut`."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="pairs", memory_limit=memory_limit, threads=threads)
    tfilter = f" AND EPOCH(ts) < {float(before)}" if before is not None else ""
    pos_cond = "accepted AND intimacy_gain_30d > 0" if pos_mode == "survive" else "accepted"
    try:
        df = con.execute(
            f"""
            WITH f AS (
                SELECT ts, src_id, dst_id, accepted, explicit_neg, clicked, intimacy_gain_30d
                FROM read_parquet('{root}/funnel/*.parquet')
                WHERE src_id > 0 AND dst_id > 0{tfilter}
            ),
            pos AS (
                SELECT ts, src_id, dst_id AS chosen, COALESCE(intimacy_gain_30d, 0) AS gain
                FROM f WHERE {pos_cond}
            ),
            neg AS (
                SELECT src_id, dst_id AS rejected
                FROM f WHERE explicit_neg OR NOT clicked
            ),
            paired AS (
                SELECT p.src_id, p.chosen, p.gain, EPOCH(p.ts) AS tcut, n.rejected,
                       ROW_NUMBER() OVER (PARTITION BY p.src_id ORDER BY p.ts, p.chosen, n.rejected) AS rn
                FROM pos p
                JOIN neg n ON p.src_id = n.src_id AND p.chosen <> n.rejected
            )
            SELECT src_id, chosen, rejected, gain, tcut
            FROM paired
            WHERE rn <= {int(multi)}
            ORDER BY src_id, tcut, chosen, rejected
            LIMIT {int(max_pairs)}
            """
        ).df()
    finally:
        con.close()
    return df
