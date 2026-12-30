"""SQL window-function feature store (SQLite built-in, optional DuckDB backend).

All temporal features are strictly causal (computed only from rows strictly at
or before the current transaction's timestamp) to guarantee zero data leakage
across train/val/test time splits.
"""

from __future__ import annotations

from collections import defaultdict, deque
import math
import sqlite3
from typing import Sequence

import numpy as np

from payguard_graph.data import TransactionRecord


FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "amount_ratio_acct_prev",
    "amount_ratio_mcht_prev",
    "acct_txns_24h",
    "acct_txns_7d",
    "acct_time_since_prev_h",
    "acct_distinct_mchts_24h",
    "mcht_txns_24h",
    "mcht_avg_amt_prev",
    "dev_distinct_accts_prev",
    "dev_txns_24h",
    "is_new_device",
    "account_age_log",
    "channel_web",
    "channel_mobile",
    "tier_micro",
    "tier_enterprise",
)


SQL_FEATURE_QUERY = """
WITH ordered AS (
    SELECT
        txn_id,
        ts_hour,
        account_id,
        merchant_id,
        device_id,
        amount,
        channel,
        merchant_tier,
        account_age_days,
        is_new_device,
        is_fraud,
        LAG(ts_hour) OVER (PARTITION BY account_id ORDER BY ts_hour, txn_id) AS prev_acct_ts,
        AVG(amount) OVER (
            PARTITION BY account_id
            ORDER BY ts_hour, txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prev_acct_avg_amt,
        AVG(amount) OVER (
            PARTITION BY merchant_id
            ORDER BY ts_hour, txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prev_mcht_avg_amt
    FROM transactions
),
windowed AS (
    SELECT
        o.*,
        (
            SELECT COUNT(*) FROM transactions t2
            WHERE t2.account_id = o.account_id
              AND t2.ts_hour BETWEEN o.ts_hour - 24 AND o.ts_hour
              AND (t2.ts_hour < o.ts_hour OR t2.txn_id < o.txn_id)
        ) AS acct_txns_24h,
        (
            SELECT COUNT(*) FROM transactions t2
            WHERE t2.account_id = o.account_id
              AND t2.ts_hour BETWEEN o.ts_hour - 168 AND o.ts_hour
              AND (t2.ts_hour < o.ts_hour OR t2.txn_id < o.txn_id)
        ) AS acct_txns_7d,
        (
            SELECT COUNT(DISTINCT t2.merchant_id) FROM transactions t2
            WHERE t2.account_id = o.account_id
              AND t2.ts_hour BETWEEN o.ts_hour - 24 AND o.ts_hour
              AND (t2.ts_hour < o.ts_hour OR t2.txn_id < o.txn_id)
        ) AS acct_distinct_mchts_24h,
        (
            SELECT COUNT(*) FROM transactions t2
            WHERE t2.merchant_id = o.merchant_id
              AND t2.ts_hour BETWEEN o.ts_hour - 24 AND o.ts_hour
              AND (t2.ts_hour < o.ts_hour OR t2.txn_id < o.txn_id)
        ) AS mcht_txns_24h,
        (
            SELECT COUNT(DISTINCT t2.account_id) FROM transactions t2
            WHERE t2.device_id = o.device_id
              AND (t2.ts_hour < o.ts_hour OR (t2.ts_hour = o.ts_hour AND t2.txn_id < o.txn_id))
        ) AS dev_distinct_accts_prev,
        (
            SELECT COUNT(*) FROM transactions t2
            WHERE t2.device_id = o.device_id
              AND t2.ts_hour BETWEEN o.ts_hour - 24 AND o.ts_hour
              AND (t2.ts_hour < o.ts_hour OR t2.txn_id < o.txn_id)
        ) AS dev_txns_24h
    FROM ordered o
)
SELECT
    txn_id,
    ts_hour,
    amount,
    prev_acct_avg_amt,
    prev_mcht_avg_amt,
    acct_txns_24h,
    acct_txns_7d,
    prev_acct_ts,
    acct_distinct_mchts_24h,
    mcht_txns_24h,
    dev_distinct_accts_prev,
    dev_txns_24h,
    is_new_device,
    account_age_days,
    channel,
    merchant_tier,
    is_fraud
FROM windowed
ORDER BY ts_hour, txn_id
"""


class SQLFeatureStore:
    """In-memory or file-backed SQLite feature store supporting SQL lookups."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                txn_id TEXT PRIMARY KEY,
                ts_hour INTEGER NOT NULL,
                account_id TEXT NOT NULL,
                merchant_id TEXT NOT NULL,
                device_id TEXT NOT NULL,
                amount REAL NOT NULL,
                channel TEXT NOT NULL,
                merchant_tier TEXT NOT NULL,
                account_age_days INTEGER NOT NULL,
                is_new_device INTEGER NOT NULL,
                is_fraud INTEGER NOT NULL,
                fraud_pattern TEXT NOT NULL,
                case_id TEXT
            )
            """
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_acct_ts ON transactions(account_id, ts_hour)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_mcht_ts ON transactions(merchant_id, ts_hour)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_dev_ts ON transactions(device_id, ts_hour)")
        self.conn.commit()

    def load_records(self, records: Sequence[TransactionRecord]) -> None:
        self.conn.execute("DELETE FROM transactions")
        self.conn.executemany(
            """
            INSERT INTO transactions (
                txn_id, ts_hour, account_id, merchant_id, device_id, amount,
                channel, merchant_tier, account_age_days, is_new_device,
                is_fraud, fraud_pattern, case_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.txn_id, r.ts_hour, r.account_id, r.merchant_id, r.device_id,
                    r.amount, r.channel, r.merchant_tier, r.account_age_days,
                    r.is_new_device, r.is_fraud, r.fraud_pattern, r.case_id,
                )
                for r in records
            ],
        )
        self.conn.commit()

    def extract_feature_matrix(self, use_sql_subqueries: bool = False) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Extract strictly causal temporal features ordered by ``(ts_hour, txn_id)``.

        Defaults to an ``O(N)`` amortized sliding-window pass over the SQLite-ordered
        stream so 50k–590k IEEE-CIS rows finish in seconds; pass
        ``use_sql_subqueries=True`` on small tables to run the literal correlated
        ``SQL_FEATURE_QUERY`` directly inside SQLite.
        """
        if use_sql_subqueries:
            rows = self.conn.execute(SQL_FEATURE_QUERY).fetchall()
            txn_ids: list[str] = []
            feats: list[list[float]] = []
            labels: list[int] = []
            for r in rows:
                txn_ids.append(r["txn_id"])
                amt = float(r["amount"])
                prev_acct_avg = float(r["prev_acct_avg_amt"]) if r["prev_acct_avg_amt"] is not None else amt
                prev_mcht_avg = float(r["prev_mcht_avg_amt"]) if r["prev_mcht_avg_amt"] is not None else amt
                prev_ts = r["prev_acct_ts"]
                gap_h = float(r["ts_hour"] - prev_ts) if prev_ts is not None else 720.0
                feats.append(
                    [
                        math.log1p(max(0.0, amt)),
                        min(10.0, amt / max(1.0, prev_acct_avg)),
                        min(10.0, amt / max(1.0, prev_mcht_avg)),
                        float(r["acct_txns_24h"]),
                        float(r["acct_txns_7d"]),
                        math.log1p(max(0.0, gap_h)),
                        float(r["acct_distinct_mchts_24h"]),
                        float(r["mcht_txns_24h"]),
                        math.log1p(max(0.0, prev_mcht_avg)),
                        float(r["dev_distinct_accts_prev"]),
                        float(r["dev_txns_24h"]),
                        float(r["is_new_device"]),
                        math.log1p(max(0, int(r["account_age_days"]))),
                        1.0 if r["channel"] == "web" else 0.0,
                        1.0 if r["channel"] == "mobile" else 0.0,
                        1.0 if r["merchant_tier"] == "micro" else 0.0,
                        1.0 if r["merchant_tier"] == "enterprise" else 0.0,
                    ]
                )
                labels.append(int(r["is_fraud"]))
            return txn_ids, np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.int64)

        rows = self.conn.execute(
            """
            SELECT txn_id, ts_hour, account_id, merchant_id, device_id, amount,
                   channel, merchant_tier, account_age_days, is_new_device, is_fraud
            FROM transactions
            ORDER BY ts_hour, txn_id
            """
        ).fetchall()

        acct_sum: defaultdict[str, float] = defaultdict(float)
        acct_cnt: defaultdict[str, int] = defaultdict(int)
        acct_prev_ts: dict[str, int] = {}
        acct_24h: defaultdict[str, deque[tuple[int, str]]] = defaultdict(deque)
        acct_7d: defaultdict[str, deque[int]] = defaultdict(deque)
        acct_mcht_24h_cnt: defaultdict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))

        mcht_sum: defaultdict[str, float] = defaultdict(float)
        mcht_cnt: defaultdict[str, int] = defaultdict(int)
        mcht_24h: defaultdict[str, deque[int]] = defaultdict(deque)

        dev_accts_prev: defaultdict[str, set[str]] = defaultdict(set)
        dev_24h: defaultdict[str, deque[int]] = defaultdict(deque)

        txn_ids = []
        feats = []
        labels = []

        for r in rows:
            tid = str(r["txn_id"])
            ts = int(r["ts_hour"])
            acct = str(r["account_id"])
            mcht = str(r["merchant_id"])
            dev = str(r["device_id"])
            amt = float(r["amount"])

            # Evict strictly expired entries (>24h / >168h prior) before reading causal stats
            q_a24 = acct_24h[acct]
            while q_a24 and q_a24[0][0] < ts - 24:
                _, old_m = q_a24.popleft()
                c_map = acct_mcht_24h_cnt[acct]
                c_map[old_m] -= 1
                if c_map[old_m] <= 0:
                    del c_map[old_m]

            q_a7 = acct_7d[acct]
            while q_a7 and q_a7[0] < ts - 168:
                q_a7.popleft()

            q_m24 = mcht_24h[mcht]
            while q_m24 and q_m24[0] < ts - 24:
                q_m24.popleft()

            q_d24 = dev_24h[dev]
            while q_d24 and q_d24[0] < ts - 24:
                q_d24.popleft()

            prev_acct_avg = acct_sum[acct] / acct_cnt[acct] if acct_cnt[acct] > 0 else amt
            prev_mcht_avg = mcht_sum[mcht] / mcht_cnt[mcht] if mcht_cnt[mcht] > 0 else amt
            gap_h = float(ts - acct_prev_ts[acct]) if acct in acct_prev_ts else 720.0

            txn_ids.append(tid)
            feats.append(
                [
                    math.log1p(max(0.0, amt)),
                    min(10.0, amt / max(1.0, prev_acct_avg)),
                    min(10.0, amt / max(1.0, prev_mcht_avg)),
                    float(len(q_a24)),
                    float(len(q_a7)),
                    math.log1p(max(0.0, gap_h)),
                    float(len(acct_mcht_24h_cnt[acct])),
                    float(len(q_m24)),
                    math.log1p(max(0.0, prev_mcht_avg)),
                    float(len(dev_accts_prev[dev])),
                    float(len(q_d24)),
                    float(r["is_new_device"]),
                    math.log1p(max(0, int(r["account_age_days"]))),
                    1.0 if r["channel"] == "web" else 0.0,
                    1.0 if r["channel"] == "mobile" else 0.0,
                    1.0 if r["merchant_tier"] == "micro" else 0.0,
                    1.0 if r["merchant_tier"] == "enterprise" else 0.0,
                ]
            )
            labels.append(int(r["is_fraud"]))

            # Update running causal state AFTER recording this transaction's features
            acct_sum[acct] += amt
            acct_cnt[acct] += 1
            acct_prev_ts[acct] = ts
            q_a24.append((ts, mcht))
            acct_mcht_24h_cnt[acct][mcht] += 1
            q_a7.append(ts)

            mcht_sum[mcht] += amt
            mcht_cnt[mcht] += 1
            q_m24.append(ts)

            dev_accts_prev[dev].add(acct)
            q_d24.append(ts)

        return txn_ids, np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.int64)

    def account_velocity_summary(self, account_id: str, as_of_hour: int) -> dict[str, object]:
        row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_txns,
                COALESCE(SUM(CASE WHEN ts_hour >= ? THEN 1 ELSE 0 END), 0) AS txns_24h,
                COALESCE(SUM(CASE WHEN ts_hour >= ? THEN 1 ELSE 0 END), 0) AS txns_7d,
                COALESCE(AVG(amount), 0.0) AS avg_amount,
                COUNT(DISTINCT device_id) AS distinct_devices,
                COUNT(DISTINCT merchant_id) AS distinct_merchants
            FROM transactions
            WHERE account_id = ? AND ts_hour <= ?
            """,
            (as_of_hour - 24, as_of_hour - 168, account_id, as_of_hour),
        ).fetchone()
        sample_txns = self.conn.execute(
            """
            SELECT txn_id, ts_hour, merchant_id, device_id, amount
            FROM transactions
            WHERE account_id = ? AND ts_hour <= ?
            ORDER BY ts_hour DESC, txn_id DESC
            LIMIT 5
            """,
            (account_id, as_of_hour),
        ).fetchall()
        return {
            "account_id": account_id,
            "as_of_hour": as_of_hour,
            "total_txns": int(row["total_txns"]),
            "txns_24h": int(row["txns_24h"]),
            "txns_7d": int(row["txns_7d"]),
            "avg_amount": round(float(row["avg_amount"]), 2),
            "distinct_devices": int(row["distinct_devices"]),
            "distinct_merchants": int(row["distinct_merchants"]),
            "recent_txns": [dict(t) for t in sample_txns],
        }

    def close(self) -> None:
        self.conn.close()


def temporal_split_indices(
    records: Sequence[TransactionRecord],
    train_frac: float = 0.65,
    val_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict chronological split indices ensuring zero future leakage."""
    n = len(records)
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    return (
        np.arange(0, t_end, dtype=np.int64),
        np.arange(t_end, v_end, dtype=np.int64),
        np.arange(v_end, n, dtype=np.int64),
    )
