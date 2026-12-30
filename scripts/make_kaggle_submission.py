"""Generate a verified Kaggle Late-Submission CSV for IEEE-CIS Fraud Detection.

Uses PayGuard-Graph's Inductive GraphSAGE + 17 strictly causal SQL-parity features
trained on all 590,540 train rows (chronological 85/15 train/val for early stopping
and temperature calibration) and scores all 506,691 test rows.

Outputs ``artifacts_ieee_full/submission.csv`` aligned exactly to ``sample_submission.csv``.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payguard_graph.data import TransactionRecord, _stable_id
from payguard_graph.features import SQLFeatureStore
from payguard_graph.graph import build_sage_tensors
from payguard_graph.metrics import evaluate_predictions
from payguard_graph.models import train_graphsage_inductive


def _load_identity_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            tid = row.get("TransactionID", "")
            # NOTE: Kaggle test_identity.csv uses hyphens (id-31) while train uses underscores (id_31)
            dev = (
                row.get("DeviceInfo")
                or row.get("id_31")
                or row.get("id-31")
                or row.get("DeviceType")
                or ""
            )
            if dev:
                out[tid] = _stable_id("dev", dev)
    return out


def _load_transactions(txn_path: Path, identity_map: dict[str, str], is_test: bool) -> list[TransactionRecord]:
    records: list[TransactionRecord] = []
    with txn_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            amt = float(row.get("TransactionAmt") or 0.0)
            tier = "micro" if amt < 50 else ("mid" if amt < 250 else "enterprise")
            ts_sec = float(row.get("TransactionDT") or 0.0)
            tid = str(row.get("TransactionID", idx))
            card1 = row.get("card1") or "0"
            card2 = row.get("card2") or "0"
            prod = row.get("ProductCD") or "W"
            addr = row.get("addr1") or "0"
            p_email = row.get("P_emaildomain") or "unknown"
            acct_key = f"{card1}_{card2}"
            mcht_key = f"{prod}_{addr}_{p_email}"
            dev_id = identity_map.get(tid, _stable_id("dev", f"{card1}_{addr}_{p_email}"))
            label = 0 if is_test else int(float(row.get("isFraud") or 0))
            records.append(
                TransactionRecord(
                    txn_id=tid,
                    ts_hour=int(ts_sec // 3600),
                    account_id=_stable_id("acct", acct_key),
                    merchant_id=_stable_id("mcht", mcht_key),
                    device_id=dev_id,
                    amount=amt,
                    channel="web" if prod in ("W", "C", "R") else ("mobile" if prod == "H" else "pos"),
                    merchant_tier=tier,
                    account_age_days=int(max(0.0, float(row["D1"]))) if row.get("D1") else 180,
                    is_new_device=1 if (row.get("D1") in ("", "0", "0.0")) else 0,
                    is_fraud=label,
                    fraud_pattern="test" if is_test else ("ieee_cis_labeled" if label == 1 else "none"),
                )
            )
    return records


def main() -> None:
    t0 = time.perf_counter()
    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "artifacts_ieee_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading identity maps...")
    tr_id = _load_identity_map(raw_dir / "train_identity.csv")
    te_id = _load_identity_map(raw_dir / "test_identity.csv")

    print("Loading train + test transactions...")
    train_recs = _load_transactions(raw_dir / "train_transaction.csv", tr_id, is_test=False)
    test_recs = _load_transactions(raw_dir / "test_transaction.csv", te_id, is_test=True)
    test_id_set = {r.txn_id for r in test_recs}

    all_recs = [*train_recs, *test_recs]
    all_recs.sort(key=lambda r: (r.ts_hour, r.txn_id))
    n_train_total = len(train_recs)
    print(f"Total rows: {len(all_recs):,} (train={n_train_total:,}, test={len(test_recs):,})")

    print("Computing strictly causal SQL-parity window features...")
    store = SQLFeatureStore(":memory:")
    store.load_records(all_recs)
    txn_ids, x_all, y_all = store.extract_feature_matrix(use_sql_subqueries=False)
    store.close()

    rec_map = {r.txn_id: r for r in all_recs}
    ordered = [rec_map[tid] for tid in txn_ids]

    # Identify chronological positions of train vs. test rows
    train_positions = np.asarray([i for i, r in enumerate(ordered) if r.txn_id not in test_id_set], dtype=np.int64)
    test_positions = np.asarray([i for i, r in enumerate(ordered) if r.txn_id in test_id_set], dtype=np.int64)

    # 85/15 chronological split inside train for early stopping & temperature calibration
    cut = int(0.85 * len(train_positions))
    tr_idx = train_positions[:cut]
    va_idx = train_positions[cut:]
    t_end = int(tr_idx[-1]) + 1
    v_end = int(va_idx[-1]) + 1

    print("Building sparse entity graphs (strict inductive train / val / full unlabeled test)...")
    _, nf_tr, adj_tr, emap_tr = build_sage_tensors(ordered, x_all, feature_end_idx=t_end)
    _, nf_va, adj_va, emap_va = build_sage_tensors(ordered, x_all, feature_end_idx=v_end)
    _, nf_te, adj_te, emap_te = build_sage_tensors(ordered, x_all, feature_end_idx=len(ordered))

    tri_tr = np.asarray([emap_tr[ordered[i].txn_id] for i in tr_idx], dtype=np.int64)
    tri_va = np.asarray([emap_va[ordered[i].txn_id] for i in va_idx], dtype=np.int64)
    tri_te = np.asarray([emap_te[ordered[i].txn_id] for i in test_positions], dtype=np.int64)

    print("Training Inductive GraphSAGE (60 epochs)...")
    _, val_prob, test_prob, temp = train_graphsage_inductive(
        train_node_features=nf_tr,
        train_adj=adj_tr,
        train_triplets=tri_tr,
        val_node_features=nf_va,
        val_adj=adj_va,
        val_triplets=tri_va,
        test_node_features=nf_te,
        test_adj=adj_te,
        test_triplets=tri_te,
        x_txn=x_all,
        y_all=y_all,
        train_idx=tr_idx,
        val_idx=va_idx,
        test_idx=test_positions,
        epochs=60,
        seed=42,
    )
    val_metrics = evaluate_predictions(y_all[va_idx], val_prob)
    val_metrics["temperature"] = temp.temperature
    print("Holdout Val Metrics:", val_metrics)

    # Map predictions strictly in sample_submission.csv order
    pred_map = {ordered[int(pos)].txn_id: float(np.clip(p, 0.0, 1.0)) for pos, p in zip(test_positions, test_prob)}
    sub_path = out_dir / "submission.csv"
    sample_path = raw_dir / "sample_submission.csv"
    count = 0
    vals: list[float] = []
    with sample_path.open("r", newline="", encoding="utf-8") as fin, sub_path.open("w", newline="", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["TransactionID", "isFraud"])
        for row in reader:
            tid = row["TransactionID"]
            prob = pred_map[tid]
            if not np.isfinite(prob):
                raise ValueError(f"Non-finite prediction for {tid}")
            writer.writerow([tid, f"{prob:.6f}"])
            vals.append(prob)
            count += 1

    arr = np.asarray(vals, dtype=np.float64)
    print(f"Wrote {sub_path} ({count:,} rows) in {time.perf_counter() - t0:.1f}s")
    print(
        f"Stats -> min={arr.min():.5f} p50={np.median(arr):.5f} mean={arr.mean():.5f} "
        f"p95={np.percentile(arr, 95):.5f} max={arr.max():.5f}"
    )


if __name__ == "__main__":
    main()
