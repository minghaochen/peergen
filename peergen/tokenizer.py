"""Stage 1: Graph-aware hierarchical Semantic ID tokenization (§3.1).

Maps each player's standardized profile/behavior features concatenated with a
32-dimensional TruncatedSVD social graph embedding (over the symmetric union of
the friendship snapshot and training-window interactions) into a 3-level
residual k-means code triple (c1, c2, c3).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from .data_utils import duckdb_connect, normalize_path
from .vocab import K

LEVELS = 3


def build_features(
    data_dir: str | os.PathLike[str],
    graph_aware: bool = True,
    svd_dim: int = 32,
    memory_limit: str = "16GB",
    threads: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [phi(u) || psi(u)] feature matrix for all players in user_feat.parquet."""
    t0 = time.time()
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="tok", memory_limit=memory_limit, threads=threads)
    try:
        uf = con.execute(f"SELECT * FROM read_parquet('{root}/user_feat.parquet')").df()
        uid = uf["uid_id"].to_numpy(dtype=np.int64)
        X = uf.drop(columns=["uid_id"]).fillna(0).to_numpy(dtype=np.float32)
        X = np.log1p(np.clip(X, 0.0, None))
        X = StandardScaler().fit_transform(X).astype(np.float32)
        print(f"[{time.time() - t0:.1f}s] base features: {X.shape}", flush=True)

        if graph_aware:
            con.execute("CREATE OR REPLACE TABLE umap AS SELECT UNNEST(?) AS uid_id", [uid.tolist()])
            con.execute("ALTER TABLE umap ADD COLUMN row_idx BIGINT")
            con.execute("UPDATE umap SET row_idx = rowid")
            edges = con.execute(
                f"""
                SELECT ma.row_idx AS a, mb.row_idx AS b
                FROM (
                    SELECT uid_id AS s, friend_id AS d FROM read_parquet('{root}/graph_snapshot.parquet')
                    UNION ALL
                    SELECT src_id AS s, dst_id AS d FROM read_parquet('{root}/events_l1/*.parquet')
                    WHERE split = 'train' AND dst_id > 0
                ) e
                JOIN umap ma ON e.s = ma.uid_id
                JOIN umap mb ON e.d = mb.uid_id
                """
            ).df()
            e = edges.to_numpy(dtype=np.int64)
            n = len(uid)
            if len(e) > 0:
                e_sym = np.concatenate([e, e[:, ::-1]], axis=0)
                A = coo_matrix(
                    (np.ones(len(e_sym), dtype=np.float32), (e_sym[:, 0], e_sym[:, 1])),
                    shape=(n, n),
                ).tocsr()
                eff_dim = min(svd_dim, max(1, n - 1))
                Z = TruncatedSVD(n_components=eff_dim, n_iter=4, random_state=0).fit_transform(A)
                Z = StandardScaler().fit_transform(Z).astype(np.float32)
                if eff_dim < svd_dim:
                    pad = np.zeros((n, svd_dim - eff_dim), dtype=np.float32)
                    Z = np.concatenate([Z, pad], axis=1)
                print(
                    f"[{time.time() - t0:.1f}s] graph SVD: shape={Z.shape}, nnz={A.nnz:,}",
                    flush=True,
                )
            else:
                Z = np.zeros((n, svd_dim), dtype=np.float32)
            X = np.concatenate([X, Z], axis=1)
    finally:
        con.close()
    return uid, X


def train_residual_kmeans(
    uid: np.ndarray,
    X: np.ndarray,
    out_dir: str | os.PathLike[str],
    k: int = K,
    levels: int = LEVELS,
    batch_size: int = 65536,
    n_init: int = 3,
    max_iter: int = 120,
    sid_file: str = "sid.parquet",
    seed: int = 0,
) -> pd.DataFrame:
    """Fit 3-level residual MiniBatchKMeans and write (uid_id, c1, c2, c3) parquet."""
    t0 = time.time()
    n = len(X)
    eff_k = min(k, max(1, n))
    codes = np.zeros((n, levels), dtype=np.int32)
    resid = X.copy()
    for level in range(levels):
        km = MiniBatchKMeans(
            n_clusters=eff_k,
            batch_size=min(batch_size, max(256, n)),
            n_init=n_init,
            max_iter=max_iter,
            random_state=seed + level,
            verbose=0,
        )
        km.fit(resid)
        labels = km.predict(resid)
        codes[:, level] = labels
        resid -= km.cluster_centers_[labels].astype(np.float32)
        used = int(len(np.unique(labels)))
        print(
            f"[{time.time() - t0:.1f}s] RQ level {level + 1}/{levels}: "
            f"inertia={km.inertia_:.1f}, used_codes={used}/{eff_k}",
            flush=True,
        )

    out_path = Path(out_dir) / sid_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"uid_id": uid, "c1": codes[:, 0], "c2": codes[:, 1], "c3": codes[:, 2]})
    df.to_parquet(out_path, index=False, compression="zstd")
    print(f"[{time.time() - t0:.1f}s] saved {out_path} ({len(df):,} users)", flush=True)
    return df


def compatibility_check(
    data_dir: str | os.PathLike[str],
    sid_file: str = "sid.parquet",
    sample_rows: int = 500_000,
    memory_limit: str = "16GB",
    threads: int = 4,
    seed: int = 0,
) -> dict[str, float]:
    """Compare L1 code match rate on accepted training pairs vs. a random permutation."""
    root = normalize_path(data_dir)
    con = duckdb_connect(root, tag="compat", memory_limit=memory_limit, threads=threads)
    try:
        ack_path = Path(data_dir) / "events_l1" / "ack.parquet"
        src_tbl = (
            f"read_parquet('{root}/events_l1/ack.parquet')"
            if ack_path.exists()
            else f"read_parquet('{root}/events_l1/*.parquet')"
        )
        acc = con.execute(
            f"""
            SELECT s1.c1 AS a, s2.c1 AS b
            FROM {src_tbl} e
            JOIN read_parquet('{root}/{sid_file}') s1 ON e.src_id = s1.uid_id
            JOIN read_parquet('{root}/{sid_file}') s2 ON e.dst_id = s2.uid_id
            WHERE e.etype_id = 2 AND e.split = 'train'
            USING SAMPLE {int(sample_rows)} ROWS
            """
        ).df()
    finally:
        con.close()

    if len(acc) == 0:
        return {"real_match": 0.0, "random_match": 0.0, "lift": 1.0, "n": 0}
    real = float((acc["a"].to_numpy() == acc["b"].to_numpy()).mean())
    rng = np.random.default_rng(seed)
    rand = float((acc["a"].to_numpy() == rng.permutation(acc["b"].to_numpy())).mean())
    lift = real / max(rand, 1e-9)
    print(
        f"[compat] accepted L1-match={real:.4f}, random={rand:.4f}, lift={lift:.2f}x (n={len(acc):,})",
        flush=True,
    )
    return {"real_match": real, "random_match": rand, "lift": lift, "n": int(len(acc))}


def main(args: argparse.Namespace | None = None) -> None:
    ap = argparse.ArgumentParser(description="Graph-aware residual-k-means SID tokenizer.")
    ap.add_argument("--data-dir", required=True, help="Processed parquet directory.")
    ap.add_argument("--k", type=int, default=K, help="Codebook size per residual level.")
    ap.add_argument("--svd-dim", type=int, default=32, help="Graph TruncatedSVD dimension.")
    ap.add_argument("--no-graph", action="store_true", help="Disable graph SVD features (ablation).")
    ap.add_argument("--sid-file", default="sid.parquet", help="Output SID parquet filename.")
    ap.add_argument("--memory-limit", default="16GB")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    parsed = ap.parse_args() if args is None else args

    uid, X = build_features(
        parsed.data_dir,
        graph_aware=not parsed.no_graph,
        svd_dim=parsed.svd_dim,
        memory_limit=parsed.memory_limit,
        threads=parsed.threads,
    )
    train_residual_kmeans(
        uid,
        X,
        parsed.data_dir,
        k=parsed.k,
        sid_file=parsed.sid_file,
        seed=parsed.seed,
    )
    compatibility_check(
        parsed.data_dir,
        sid_file=parsed.sid_file,
        memory_limit=parsed.memory_limit,
        threads=parsed.threads,
        seed=parsed.seed,
    )


if __name__ == "__main__":
    main()
