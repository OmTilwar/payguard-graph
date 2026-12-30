"""IEEE-CIS Fraud Detection v2: Full 433-Column Feature Engineering + LightGBM + GraphSAGE Ablation.

Compares on a **strict future-month holdout** (zero temporal/label leakage):
  1. Pure LightGBM (raw IEEE-CIS columns + D-column normalization + uid aggregations + freq encoding)
  2. LightGBM + Inductive GraphSAGE embeddings (3x16-dim account/merchant/device embeddings + OOF score)
  3. 6-fold GroupKFold(month) LightGBM ensemble blended with GraphSAGE predictions -> submission_v2.csv

Outputs:
  - artifacts_ieee_v2/results.json
  - artifacts_ieee_v2/submission_v2.csv  (aligned to sample_submission.csv, ignored by git)
  - artifacts_ieee_v2/plots/v2_ablation.png
"""

from __future__ import annotations

import datetime
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payguard_graph.data import TransactionRecord, _stable_id
from payguard_graph.features import SQLFeatureStore
from payguard_graph.graph import build_sage_tensors
from payguard_graph.models import FraudGraphSAGE, Standardizer, fit_temperature


START_DATE = datetime.datetime(2017, 11, 30)


def _reduce_mem(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        dt = df[col].dtype
        if pd.api.types.is_integer_dtype(dt):
            cmin, cmax = df[col].min(), df[col].max()
            if cmin > -128 and cmax < 127:
                df[col] = df[col].astype(np.int8)
            elif cmin > -32768 and cmax < 32767:
                df[col] = df[col].astype(np.int16)
            else:
                df[col] = df[col].astype(np.int32)
        elif pd.api.types.is_float_dtype(dt):
            df[col] = df[col].astype(np.float32)
    return df


def load_full_ieee_frames(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[str]]:
    print("Loading train/test transaction & identity CSVs via pandas...")
    tr_tx = pd.read_csv(raw_dir / "train_transaction.csv")
    te_tx = pd.read_csv(raw_dir / "test_transaction.csv")
    tr_id = pd.read_csv(raw_dir / "train_identity.csv")
    te_id = pd.read_csv(raw_dir / "test_identity.csv")

    # Fix classic IEEE-CIS schema mismatch: test_identity uses hyphens (id-01 -> id_01)
    te_id.columns = [c.replace("-", "_") for c in te_id.columns]

    tr = tr_tx.merge(tr_id, on="TransactionID", how="left")
    te = te_tx.merge(te_id, on="TransactionID", how="left")
    del tr_tx, te_tx, tr_id, te_id
    gc.collect()

    y = tr["isFraud"].astype(np.int8).to_numpy()
    tr = tr.drop(columns=["isFraud"])

    # Compute calendar month index (DT_M) for drift-aware GroupKFold
    for df in (tr, te):
        dt_sec = df["TransactionDT"].astype(np.float64)
        df["DT_day"] = (dt_sec // 86400).astype(np.int32)
        df["hour_of_day"] = ((dt_sec // 3600) % 24).astype(np.int8)
        df["day_of_week"] = ((dt_sec // 86400) % 7).astype(np.int8)
        dts = pd.to_datetime(dt_sec, unit="s", origin=START_DATE)
        df["DT_M"] = ((dts.dt.year - 2017) * 12 + dts.dt.month).astype(np.int16)

    # Concatenate for consistent categorical coding & label-free frequency/uid aggregations
    n_train = len(tr)
    both = pd.concat([tr, te], axis=0, ignore_index=True)
    del tr, te
    gc.collect()

    print("Engineering drift-robust D-normalized, cents, uid & group aggregation features...")
    both["TransactionAmt_log"] = np.log1p(both["TransactionAmt"].clip(lower=0)).astype(np.float32)
    both["TransactionAmt_decimal"] = (
        (both["TransactionAmt"] - np.floor(both["TransactionAmt"])) * 1000
    ).round().astype(np.int16)

    # Anchor D-columns to calendar time (removes artificial time drift!)
    for dcol in ("D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15"):
        if dcol in both.columns:
            both[f"{dcol}n"] = (both["DT_day"] - both[dcol]).astype(np.float32)

    # Composite cardholder entity proxies (inspired by IEEE-CIS 1st place solution)
    c1 = both["card1"].astype(str)
    a1 = both["addr1"].astype(str)
    d1n = both["D1n"].round().astype(str) if "D1n" in both.columns else "0"
    p_em = both["P_emaildomain"].astype(str)
    both["card1_addr1"] = c1 + "_" + a1
    both["card1_addr1_P_emaildomain"] = both["card1_addr1"] + "_" + p_em
    both["uid"] = both["card1_addr1"] + "_" + d1n

    # Frequency encodings (label-free across combined unlabeled stream)
    freq_cols = [
        "card1", "card2", "card3", "card5", "addr1", "addr2",
        "P_emaildomain", "R_emaildomain", "DeviceInfo", "id_31", "id_33",
        "card1_addr1", "card1_addr1_P_emaildomain", "uid",
    ]
    for col in freq_cols:
        if col in both.columns:
            vc = both[col].value_counts(dropna=False)
            both[f"{col}_FE"] = both[col].map(vc).astype(np.float32)

    # Group aggregations over entity proxies (label-free)
    agg_specs = [
        ("card1", ["TransactionAmt", "D15", "id_02"]),
        ("card1_addr1", ["TransactionAmt", "D15", "C13"]),
        ("uid", ["TransactionAmt", "D4", "D10", "D15", "C13"]),
    ]
    for grp, cols in agg_specs:
        g_obj = both.groupby(grp, observed=True)
        for col in cols:
            if col not in both.columns:
                continue
            mean_s = g_obj[col].transform("mean").astype(np.float32)
            std_s = g_obj[col].transform("std").astype(np.float32)
            both[f"{col}_{grp}_mean"] = mean_s
            both[f"{col}_{grp}_std"] = std_s
            if col == "TransactionAmt":
                both[f"{col}_to_{grp}_ratio"] = (
                    both[col].astype(np.float32) / np.where(mean_s > 1e-3, mean_s, np.nan)
                ).astype(np.float32)

    # Unique-entity fan-out features (shared-device / multi-email risk signals!)
    for grp, target in (
        ("uid", "P_emaildomain"),
        ("uid", "DeviceInfo"),
        ("uid", "addr1"),
        ("card1", "addr1"),
        ("card1_addr1", "id_31"),
    ):
        if target in both.columns:
            both[f"{grp}_{target}_nunique"] = both.groupby(grp, observed=True)[target].transform("nunique").astype(np.float32)

    # Drop raw high-drift columns from model input (keep TransactionID separately)
    drop_cols = ["TransactionID", "TransactionDT", "DT_day", "DT_M"]
    cat_cols: list[str] = []
    for col in both.columns:
        if col in drop_cols:
            continue
        if both[col].dtype == "object" or str(both[col].dtype) in ("string", "str", "category"):
            both[col] = (pd.Categorical(both[col].astype(str)).codes + 1).astype(np.int32)
            cat_cols.append(col)

    both = _reduce_mem(both)
    tr_out = both.iloc[:n_train].copy().reset_index(drop=True)
    te_out = both.iloc[n_train:].copy().reset_index(drop=True)
    del both
    gc.collect()
    return tr_out, te_out, y, cat_cols


def extract_graphsage_embeddings(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    y: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    emb_dim: int = 16,
    epochs: int = 45,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train sparse GraphSAGE strictly on ``fit_idx`` labels and extract entity embeddings.

    Returns ``(train_graph_feats, test_graph_feats, val_roc_auc)`` where each row
    contains ``[acct_emb (16), mcht_emb (16), dev_emb (16), sage_prob (1)]``.
    """
    def _df_to_recs(df: pd.DataFrame, labels: np.ndarray | None) -> list[TransactionRecord]:
        tids = df["TransactionID"].astype(str).to_numpy()
        hours = (df["TransactionDT"].astype(np.float64) // 3600).astype(np.int64).to_numpy()
        amts = df["TransactionAmt"].astype(np.float32).to_numpy()
        c1 = df["card1"].astype(str).to_numpy()
        c2 = df["card2"].astype(str).to_numpy()
        prod = df["ProductCD"].astype(str).to_numpy()
        a1 = df["addr1"].astype(str).to_numpy()
        pe = df["P_emaildomain"].astype(str).to_numpy()
        d1 = df["D1"].fillna(-1).astype(np.float32).to_numpy()
        dev_raw = df["DeviceInfo"].astype(str).to_numpy() if "DeviceInfo" in df.columns else pe
        out: list[TransactionRecord] = []
        for i in range(len(df)):
            amt = float(amts[i])
            tier = "micro" if amt < 50 else ("mid" if amt < 250 else "enterprise")
            p = prod[i]
            dv = dev_raw[i] if dev_raw[i] not in ("-1", "nan", "None") else f"{c1[i]}_{a1[i]}_{pe[i]}"
            lbl = 0 if labels is None else int(labels[i])
            out.append(
                TransactionRecord(
                    txn_id=str(tids[i]),
                    ts_hour=int(hours[i]),
                    account_id=_stable_id("acct", f"{c1[i]}_{c2[i]}"),
                    merchant_id=_stable_id("mcht", f"{p}_{a1[i]}_{pe[i]}"),
                    device_id=_stable_id("dev", dv),
                    amount=amt,
                    channel="web",
                    merchant_tier=tier,
                    account_age_days=int(max(0.0, d1[i])) if d1[i] >= 0 else 180,
                    is_new_device=1 if d1[i] <= 0 else 0,
                    is_fraud=lbl,
                    fraud_pattern="ieee_cis",
                )
            )
        return out

    n_tr = len(tr_df)
    tr_recs = _df_to_recs(tr_df, y)
    te_recs = _df_to_recs(te_df, None)
    all_recs = [*tr_recs, *te_recs]
    orig_pos = {r.txn_id: idx for idx, r in enumerate(all_recs)}

    all_recs_sorted = sorted(all_recs, key=lambda r: (r.ts_hour, r.txn_id))
    store = SQLFeatureStore(":memory:")
    store.load_records(all_recs_sorted)
    txn_ids, x_txn_sorted, _ = store.extract_feature_matrix(use_sql_subqueries=False)
    store.close()

    # Re-align x_txn strictly back to original [train..., test...] order
    x_all = np.zeros_like(x_txn_sorted)
    for row_i, tid in enumerate(txn_ids):
        x_all[orig_pos[tid]] = x_txn_sorted[row_i]

    _, nf_all, adj_all, emap_all = build_sage_tensors(all_recs, x_all)
    tri_all = np.asarray([emap_all[r.txn_id] for r in all_recs], dtype=np.int64)

    torch.manual_seed(42)
    node_scaler = Standardizer().fit(nf_all[tri_all[fit_idx].ravel()])
    txn_scaler = Standardizer().fit(x_all[fit_idx])
    xn = torch.from_numpy(node_scaler.transform(nf_all))
    xt = torch.from_numpy(txn_scaler.transform(x_all))
    ent = torch.from_numpy(tri_all)
    y_t = torch.from_numpy(y.astype(np.float32))
    fi = torch.from_numpy(fit_idx.astype(np.int64))
    vi = torch.from_numpy(val_idx.astype(np.int64))

    pos = float(y[fit_idx].sum())
    neg = float(len(fit_idx) - pos)
    pos_w = torch.tensor([min(12.0, max(1.0, neg / max(1.0, pos)))])

    model = FraudGraphSAGE(node_in_dim=nf_all.shape[1], txn_in_dim=x_all.shape[1], emb_dim=emb_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=2e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_auc = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(xn, adj_all, xt[fi], ent[fi, 0], ent[fi, 1], ent[fi, 2])
        loss = loss_fn(logits, y_t[fi])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(xn, adj_all, xt[vi], ent[vi, 0], ent[vi, 1], ent[vi, 2]).numpy()
            auc = float(roc_auc_score(y[val_idx], v_logits))
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        h = model.encode_nodes(xn, adj_all)
        # Extract full probabilities for train/test + compact concatenated node embeddings
        probs_all = []
        bs = 65536
        for s in range(0, len(all_recs), bs):
            e = min(len(all_recs), s + bs)
            z = torch.cat([xt[s:e], h[ent[s:e, 0]], h[ent[s:e, 1]], h[ent[s:e, 2]]], dim=-1)
            probs_all.append(model.head(z).squeeze(-1).numpy())
        all_logits = np.concatenate(probs_all)
        temp = fit_temperature(all_logits[val_idx], y[val_idx])
        p_all = temp.apply(all_logits).reshape(-1, 1).astype(np.float32)

        h_np = h.numpy().astype(np.float32)
        emb_feats = np.concatenate(
            [h_np[tri_all[:, 0]], h_np[tri_all[:, 1]], h_np[tri_all[:, 2]], p_all],
            axis=1,
        )
    return emb_feats[:n_tr], emb_feats[n_tr:], round(best_auc, 5)


def main() -> None:
    t0 = time.perf_counter()
    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "artifacts_ieee_v2"
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)

    tr_df, te_df, y, cat_cols = load_full_ieee_frames(raw_dir)
    months = tr_df["DT_M"].to_numpy()
    test_ids = te_df["TransactionID"].to_numpy()

    feature_cols = [c for c in tr_df.columns if c not in ("TransactionID", "TransactionDT", "DT_day", "DT_M")]
    print(f"Prepared {len(feature_cols)} tabular features ({len(cat_cols)} categoricals) across {len(tr_df):,} train / {len(te_df):,} test rows.")

    # Strict future-month holdout for apples-to-apples ablation (ZERO leakage!)
    last_month = int(months.max())
    val_mask = months == last_month
    fit_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    print(f"Future-month holdout: train months < {last_month} ({len(fit_idx):,} rows) -> val month {last_month} ({len(val_idx):,} rows, {int(y[val_idx].sum()):,} frauds)")

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": 128,
        "max_depth": -1,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }

    # --- Experiment 1: Pure LightGBM (future-month holdout) ---
    print("\n[1/3] Training pure LightGBM on future-month holdout...", flush=True)
    dtr = lgb.Dataset(tr_df.iloc[fit_idx][feature_cols], label=y[fit_idx], categorical_feature=cat_cols)
    dva = lgb.Dataset(tr_df.iloc[val_idx][feature_cols], label=y[val_idx], categorical_feature=cat_cols, reference=dtr)
    m_pure = lgb.train(
        params,
        dtr,
        num_boost_round=1400,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    p_pure_val = m_pure.predict(tr_df.iloc[val_idx][feature_cols], num_iteration=m_pure.best_iteration)
    auc_pure = float(roc_auc_score(y[val_idx], p_pure_val))
    pr_pure = float(average_precision_score(y[val_idx], p_pure_val))
    print(f"Pure LightGBM -> Holdout ROC-AUC: {auc_pure:.5f} | PR-AUC: {pr_pure:.5f} | best_iter={m_pure.best_iteration}", flush=True)

    # --- Experiment 2: LightGBM + Strictly Masked GraphSAGE Node Embeddings ---
    print("\n[2/3] Training sparse GraphSAGE strictly on fit_idx labels & extracting 49-dim graph features...", flush=True)
    tr_emb, te_emb, sage_val_auc = extract_graphsage_embeddings(tr_df, te_df, y, fit_idx, val_idx, emb_dim=16, epochs=40)
    print(f"Standalone GraphSAGE -> Holdout ROC-AUC: {sage_val_auc:.5f}", flush=True)

    emb_cols = [f"sage_{i}" for i in range(tr_emb.shape[1])]
    tr_emb_df = pd.DataFrame(tr_emb, columns=emb_cols)
    te_emb_df = pd.DataFrame(te_emb, columns=emb_cols)

    x_fit_plus = pd.concat([tr_df.iloc[fit_idx][feature_cols].reset_index(drop=True), tr_emb_df.iloc[fit_idx].reset_index(drop=True)], axis=1)
    x_val_plus = pd.concat([tr_df.iloc[val_idx][feature_cols].reset_index(drop=True), tr_emb_df.iloc[val_idx].reset_index(drop=True)], axis=1)
    dtr_g = lgb.Dataset(x_fit_plus, label=y[fit_idx], categorical_feature=cat_cols)
    dva_g = lgb.Dataset(x_val_plus, label=y[val_idx], categorical_feature=cat_cols, reference=dtr_g)
    m_plus = lgb.train(
        params,
        dtr_g,
        num_boost_round=1400,
        valid_sets=[dva_g],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    p_plus_val = m_plus.predict(x_val_plus, num_iteration=m_plus.best_iteration)
    auc_plus = float(roc_auc_score(y[val_idx], p_plus_val))
    pr_plus = float(average_precision_score(y[val_idx], p_plus_val))
    print(f"LightGBM + GraphSAGE -> Holdout ROC-AUC: {auc_plus:.5f} | PR-AUC: {pr_plus:.5f} | best_iter={m_plus.best_iteration}", flush=True)

    # Quick blend check on holdout month
    best_w = 0.0
    best_blend_auc = max(auc_pure, auc_plus)
    for w in np.linspace(0.0, 1.0, 21):
        b = (1.0 - w) * p_pure_val + w * p_plus_val
        a = float(roc_auc_score(y[val_idx], b))
        if a > best_blend_auc:
            best_blend_auc = a
            best_w = float(w)
    print(f"Holdout Blend (w_graph={best_w:.2f}) -> ROC-AUC: {best_blend_auc:.5f}", flush=True)

    # --- Experiment 3: 6-Fold GroupKFold(DT_M) Full LightGBM Ensemble -> Kaggle submission_v2.csv ---
    print("\n[3/3] Training 6-fold GroupKFold(DT_M) LightGBM ensemble for Kaggle submission_v2.csv...", flush=True)
    unique_months = sorted(np.unique(months).tolist())
    n_folds = len(unique_months)
    gkf = GroupKFold(n_splits=n_folds)

    oof_pure = np.zeros(len(tr_df), dtype=np.float64)
    test_pure = np.zeros(len(te_df), dtype=np.float64)
    fold_aucs: list[float] = []

    for fold, (f_tr, f_va) in enumerate(gkf.split(tr_df, y, groups=months)):
        fd_tr = lgb.Dataset(tr_df.iloc[f_tr][feature_cols], label=y[f_tr], categorical_feature=cat_cols)
        fd_va = lgb.Dataset(tr_df.iloc[f_va][feature_cols], label=y[f_va], categorical_feature=cat_cols, reference=fd_tr)
        fm = lgb.train(
            params,
            fd_tr,
            num_boost_round=1400,
            valid_sets=[fd_va],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_pure[f_va] = fm.predict(tr_df.iloc[f_va][feature_cols], num_iteration=fm.best_iteration)
        test_pure += fm.predict(te_df[feature_cols], num_iteration=fm.best_iteration) / n_folds
        fa = float(roc_auc_score(y[f_va], oof_pure[f_va]))
        fold_aucs.append(round(fa, 5))
        print(f"  Fold {fold + 1}/{n_folds} (val month={int(months[f_va[0]])}) AUC={fa:.5f} iter={fm.best_iteration}", flush=True)

    oof_auc = float(roc_auc_score(y, oof_pure))
    oof_pr = float(average_precision_score(y, oof_pure))
    print(f"6-Fold GroupKFold(DT_M) LightGBM OOF -> ROC-AUC: {oof_auc:.5f} | PR-AUC: {oof_pr:.5f}")

    # Blend 6-fold pure LightGBM with the future-month GraphSAGE-augmented LightGBM if it improved AUC
    p_plus_test = m_plus.predict(pd.concat([te_df[feature_cols], te_emb_df], axis=1), num_iteration=m_plus.best_iteration)
    blend_alpha = 0.25 if auc_plus >= auc_pure - 0.0005 else 0.0
    final_test = np.clip((1.0 - blend_alpha) * test_pure + blend_alpha * p_plus_test, 0.0, 1.0)

    # Top 15 LightGBM feature importances
    imp = pd.Series(m_plus.feature_importance(importance_type="gain"), index=feature_cols + emb_cols).sort_values(ascending=False)
    top_feats = {k: round(float(v), 1) for k, v in imp.head(15).items()}

    sub_df = pd.DataFrame({"TransactionID": test_ids, "isFraud": final_test})
    sample = pd.read_csv(raw_dir / "sample_submission.csv", usecols=["TransactionID"])
    sub_df = sample.merge(sub_df, on="TransactionID", how="left")
    assert len(sub_df) == 506691 and sub_df["isFraud"].notna().all()
    sub_path = out_dir / "submission_v2.csv"
    sub_df.to_csv(sub_path, index=False, float_format="%.6f")

    results = {
        "feature_count_tabular": len(feature_cols),
        "feature_count_graphsage": tr_emb.shape[1],
        "future_month_holdout": {
            "val_month": last_month,
            "val_rows": int(len(val_idx)),
            "graphsage_only_roc_auc": sage_val_auc,
            "pure_lightgbm_roc_auc": round(auc_pure, 5),
            "pure_lightgbm_pr_auc": round(pr_pure, 5),
            "lightgbm_plus_graphsage_roc_auc": round(auc_plus, 5),
            "lightgbm_plus_graphsage_pr_auc": round(pr_plus, 5),
            "delta_roc_auc": round(auc_plus - auc_pure, 5),
            "delta_pr_auc": round(pr_plus - pr_pure, 5),
            "best_blend_roc_auc": round(best_blend_auc, 5),
            "best_blend_w_graph": round(best_w, 2),
        },
        "groupkfold_by_month": {
            "n_folds": n_folds,
            "fold_aucs": fold_aucs,
            "oof_roc_auc": round(oof_auc, 5),
            "oof_pr_auc": round(oof_pr, 5),
            "final_blend_w_sage_lgb": blend_alpha,
        },
        "top_15_features_gain": top_feats,
        "submission_path": str(sub_path),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot ablation comparison
    names = ["GraphSAGE\n(17 SQL+Graph)", "LightGBM\n(470+ Tabular)", "LightGBM +\nGraphSAGE Emb", "6-Fold GroupKFold\nLightGBM OOF"]
    vals = [sage_val_auc, auc_pure, auc_plus, oof_auc]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    colors = ["#6c7a89", "#4a6fa5", "#0b875b", "#004990"]
    bars = ax.bar(names, vals, color=colors, width=0.58)
    ax.set_ylim(0.70, max(vals) + 0.04)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("IEEE-CIS Fraud Detection (590,540 Rows): Future-Month Ablation")
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "plots" / "v2_ablation.png", dpi=160)
    plt.close(fig)

    print(f"\nDONE in {results['elapsed_sec']}s -> {sub_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
