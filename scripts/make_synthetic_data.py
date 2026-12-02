"""Generate a schema-faithful synthetic social-game dataset for PeerGen testing."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_dataset(
    output_dir: str | Path,
    n_users: int = 400,
    n_clusters: int = 8,
    seed: int = 42,
) -> Path:
    """Create uid_map, user_feat, graph_snapshot, events_l1/*.parquet, and funnel/funnel.parquet."""
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    ev_dir = out / "events_l1"
    fun_dir = out / "funnel"
    ev_dir.mkdir(parents=True, exist_ok=True)
    fun_dir.mkdir(parents=True, exist_ok=True)

    uids = np.arange(1, n_users + 1, dtype=np.int64)
    clusters = rng.integers(0, n_clusters, size=n_users)
    # Latent compatibility pairing: each cluster pairs preferentially with (c + 1) % n_clusters.
    compat_cluster = (clusters + 1) % n_clusters

    # 1. uid_map.parquet
    pd.DataFrame({"uid": 10_000_000 + uids, "uid_id": uids}).to_parquet(
        out / "uid_map.parquet", index=False
    )

    # 2. graph_snapshot.parquet (sparse community edges)
    edge_rows = []
    for u_idx in range(n_users):
        u = int(uids[u_idx])
        if rng.random() < 0.35:  # keep ~65% sparse for realistic FoF coverage
            same_c = uids[clusters == clusters[u_idx]]
            same_c = same_c[same_c != u]
            if len(same_c) > 0:
                deg = int(rng.integers(1, min(6, len(same_c) + 1)))
                friends = rng.choice(same_c, size=deg, replace=False)
                for f in friends:
                    edge_rows.append((u, int(f), int(rng.integers(1, 5)), int(rng.integers(5, 100))))
    graph_df = pd.DataFrame(edge_rows, columns=["uid_id", "friend_id", "ftf", "intim"])
    graph_df.to_parquet(out / "graph_snapshot.parquet", index=False)

    # 3. Events & Funnel over 90 days (train: d0..d59, val: d60..d69, test: d70..d89)
    t0 = datetime(2026, 4, 1, 0, 0, 0)
    val_start = t0 + timedelta(days=60)
    test_start = t0 + timedelta(days=70)

    def _split_of(ts: datetime) -> str:
        if ts >= test_start:
            return "test"
        if ts >= val_start:
            return "val"
        return "train"

    expose_rows = []
    req_rows = []
    ack_rows = []
    other_rows = []
    funnel_rows = []

    # Pre-populate background train/val/test behavioral histories for all users.
    for u_idx in range(n_users):
        u = int(uids[u_idx])
        c_u = int(clusters[u_idx])
        same_pool = uids[clusters == c_u]
        same_pool = same_pool[same_pool != u]
        for step_idx in range(8):
            day = float(rng.uniform(0, 55))
            ts = t0 + timedelta(days=day, seconds=int(rng.integers(0, 86400)))
            dst = int(rng.choice(same_pool)) if len(same_pool) > 0 else int(rng.choice(uids[uids != u]))
            et = int(rng.choice([0, 1, 7, 8, 6]))
            val = int(rng.integers(1, 15)) if et in (6, 8) else 0
            rec = (ts, u, dst, et, val, 0, _split_of(ts))
            if et == 0:
                expose_rows.append(rec)
            elif et == 1:
                req_rows.append(rec)
            else:
                other_rows.append(rec)

    # Create funnel anchors across days 10..85 so <70th and >=70th quantiles both have rich anchors.
    n_anchors = min(n_users, 240)
    anchor_uids = rng.choice(uids, size=n_anchors, replace=False)
    for idx_a, u in enumerate(anchor_uids):
        u = int(u)
        u_idx = u - 1
        anchor_day = 10.0 + (75.0 * idx_a / max(1, n_anchors - 1))
        ts_anchor = t0 + timedelta(days=anchor_day)
        split_a = _split_of(ts_anchor)

        # Positive durable friend from compatible cluster (outside same-cluster history).
        comp_pool = uids[clusters == compat_cluster[u_idx]]
        comp_pool = comp_pool[comp_pool != u]
        pos_dst = int(rng.choice(comp_pool)) if len(comp_pool) > 0 else int(rng.choice(uids[uids != u]))

        # Positive funnel + request + accept + multi-day intimacy events
        gain = int(rng.choice([8, 18, 65]))
        expose_rows.append((ts_anchor, u, pos_dst, 0, 80, 1, split_a))
        req_ts = ts_anchor + timedelta(hours=2)
        req_rows.append((req_ts, u, pos_dst, 1, 0, 1, _split_of(req_ts)))
        acc_ts = ts_anchor + timedelta(hours=12)
        ack_rows.append((acc_ts, u, pos_dst, 2, 0, 0, _split_of(acc_ts)))

        n_int_days = int(rng.choice([1, 4, 8]))
        per_day = max(1, gain // n_int_days)
        for d_off in np.linspace(1, 22, num=n_int_days):
            its = ts_anchor + timedelta(days=float(d_off))
            other_rows.append((its, u, pos_dst, 6, per_day, gain, _split_of(its)))
        if rng.random() < 0.15:
            dts = ts_anchor + timedelta(days=20)
            other_rows.append((dts, u, pos_dst, 4, 1728000, 1, _split_of(dts)))

        funnel_rows.append((ts_anchor, u, pos_dst, 80, 1, split_a, True, True, False, gain))

        # Hard negatives exposed at the same anchor window:
        # mix of echo-chamber same-cluster failures, requested-but-failed, and accepted-zero-gain.
        same_pool = uids[(clusters == clusters[u_idx]) & (uids != u) & (uids != pos_dst)]
        other_pool = uids[(uids != u) & (uids != pos_dst)]
        neg_picks: list[int] = []
        if len(same_pool) >= 4:
            neg_picks.extend(rng.choice(same_pool, size=4, replace=False).tolist())
        while len(neg_picks) < 8:
            cand = int(rng.choice(other_pool))
            if cand not in neg_picks:
                neg_picks.append(cand)

        for ni, nd in enumerate(neg_picks):
            nts = ts_anchor + timedelta(minutes=ni + 1)
            nsplit = _split_of(nts)
            expose_rows.append((nts, u, nd, 0, 90 - ni, 1, nsplit))
            if ni == 0:
                # Requested but failed (rejected / unaccepted)
                r_ts = nts + timedelta(hours=3)
                req_rows.append((r_ts, u, nd, 1, 0, 1, _split_of(r_ts)))
                a_ts = nts + timedelta(hours=18)
                ack_rows.append((a_ts, u, nd, 3, 0, 0, _split_of(a_ts)))
                funnel_rows.append((nts, u, nd, 90 - ni, 1, nsplit, True, False, True, 0))
            elif ni == 1:
                # Accepted but zero 30-day intimacy gain
                r_ts = nts + timedelta(hours=3)
                req_rows.append((r_ts, u, nd, 1, 0, 1, _split_of(r_ts)))
                a_ts = nts + timedelta(hours=18)
                ack_rows.append((a_ts, u, nd, 2, 0, 0, _split_of(a_ts)))
                funnel_rows.append((nts, u, nd, 90 - ni, 1, nsplit, True, True, False, 0))
            else:
                # Exposed, unclicked or explicit_neg
                is_neg = ni % 2 == 0
                funnel_rows.append((nts, u, nd, 90 - ni, 1, nsplit, False, False, is_neg, 0))

    # Extra test make_req events for general evaluation helpers
    for u in rng.choice(uids, size=min(80, n_users), replace=False):
        u = int(u)
        dst = int(rng.choice(uids[uids != u]))
        ts = test_start + timedelta(days=float(rng.uniform(0, 15)))
        req_rows.append((ts, u, dst, 1, 0, 1, "test"))

    cols_ev = ["ts", "src_id", "dst_id", "etype_id", "value", "aux", "split"]
    pd.DataFrame(expose_rows, columns=cols_ev).to_parquet(ev_dir / "expose.parquet", index=False)
    pd.DataFrame(req_rows, columns=cols_ev).to_parquet(ev_dir / "make_req.parquet", index=False)
    pd.DataFrame(ack_rows, columns=cols_ev).to_parquet(ev_dir / "ack.parquet", index=False)
    pd.DataFrame(other_rows, columns=cols_ev).to_parquet(ev_dir / "interactions.parquet", index=False)

    cols_fun = [
        "ts", "src_id", "dst_id", "value", "aux", "split",
        "clicked", "accepted", "explicit_neg", "intimacy_gain_30d",
    ]
    pd.DataFrame(funnel_rows, columns=cols_fun).to_parquet(fun_dir / "funnel.parquet", index=False)

    # 4. user_feat.parquet (14 profile cols + 10 behavior cols = 24 features)
    all_ev = pd.DataFrame(expose_rows + req_rows + ack_rows + other_rows, columns=cols_ev)
    tr_ev = all_ev[all_ev["split"] == "train"]
    req_out = tr_ev[tr_ev["etype_id"] == 1].groupby("src_id").size()
    req_in = tr_ev[tr_ev["etype_id"] == 1].groupby("dst_id").size()
    acc_given = tr_ev[tr_ev["etype_id"] == 2].groupby("dst_id").size()
    visit_out = tr_ev[tr_ev["etype_id"] == 7].groupby("src_id").size()
    visit_in = tr_ev[tr_ev["etype_id"] == 7].groupby("dst_id").size()
    exp_cand = tr_ev[tr_ev["etype_id"] == 0].groupby("dst_id").size()
    chat_msgs = tr_ev[tr_ev["etype_id"] == 8].groupby("src_id")["value"].sum()
    intim_out = tr_ev[tr_ev["etype_id"] == 6].groupby("src_id")["value"].sum()
    intim_in = tr_ev[tr_ev["etype_id"] == 6].groupby("dst_id")["value"].sum()
    partners = tr_ev[tr_ev["dst_id"] > 0].groupby("src_id")["dst_id"].nunique()

    # Encode cluster signal into profile features so SID quantization captures communities.
    prof_lv = 10 + clusters * 15 + rng.integers(0, 8, size=n_users)
    prof_charm = 20 + clusters * 25 + rng.integers(0, 15, size=n_users)
    feat_df = pd.DataFrame(
        {
            "uid_id": uids,
            "lv": prof_lv,
            "speed_rank": rng.integers(1, 100, size=n_users),
            "prop_rank": rng.integers(1, 100, size=n_users),
            "vip": rng.integers(0, 10, size=n_users),
            "charm": prof_charm,
            "friends_num": rng.integers(1, 50, size=n_users),
            "intimates_num": rng.integers(0, 10, size=n_users),
            "gender": rng.integers(0, 2, size=n_users),
            "reg_time": rng.integers(100, 1000, size=n_users),
            "active_days": rng.integers(1, 60, size=n_users),
            "dress": rng.integers(0, 20, size=n_users),
            "marriage": rng.integers(0, 2, size=n_users),
            "license": rng.integers(0, 5, size=n_users),
            "grandslam": rng.integers(0, 3, size=n_users),
            "req_out": pd.Series(uids).map(req_out).fillna(0).to_numpy(dtype=np.float32),
            "req_in": pd.Series(uids).map(req_in).fillna(0).to_numpy(dtype=np.float32),
            "acc_given": pd.Series(uids).map(acc_given).fillna(0).to_numpy(dtype=np.float32),
            "visit_out": pd.Series(uids).map(visit_out).fillna(0).to_numpy(dtype=np.float32),
            "visit_in": pd.Series(uids).map(visit_in).fillna(0).to_numpy(dtype=np.float32),
            "exposed_as_cand": pd.Series(uids).map(exp_cand).fillna(0).to_numpy(dtype=np.float32),
            "chat_msgs": pd.Series(uids).map(chat_msgs).fillna(0).to_numpy(dtype=np.float32),
            "intim_out": pd.Series(uids).map(intim_out).fillna(0).to_numpy(dtype=np.float32),
            "intim_in": pd.Series(uids).map(intim_in).fillna(0).to_numpy(dtype=np.float32),
            "partners": pd.Series(uids).map(partners).fillna(0).to_numpy(dtype=np.float32),
        }
    )
    feat_df.to_parquet(out / "user_feat.parquet", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic PeerGen dataset.")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n-users", type=int, default=400)
    ap.add_argument("--n-clusters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = generate_synthetic_dataset(args.output_dir, args.n_users, args.n_clusters, args.seed)
    print(f"Generated synthetic dataset in {out}", flush=True)


if __name__ == "__main__":
    main()
