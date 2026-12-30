"""Generate publication-ready matplotlib evaluation figures for PayGuard-Graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_all_results(results: dict[str, Any], out_dir: Path) -> list[str]:
    paths: list[str] = []

    # 1. Tabular MLP vs. Inductive GraphSAGE (and optional Transductive GraphSAGE)
    tab = results["models"]["tabular_mlp"]
    sage_ind = results["models"].get("graphsage_inductive")
    sage_trn = results["models"].get("graphsage_transductive") or results["models"].get("graphsage")
    labels = ["PR-AUC", "ROC-AUC", "Recall@1% FPR", "Recall@5% FPR"]
    keys = ["pr_auc", "roc_auc", "recall_at_1pct_fpr", "recall_at_5pct_fpr"]
    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    if sage_ind is not None and sage_trn is not None:
        bw = 0.25
        ax.bar(x - bw, [tab[k] for k in keys], width=bw, label="Tabular MLP (SQL only)", color="#6c7a89")
        ax.bar(x, [sage_ind[k] for k in keys], width=bw, label="GraphSAGE Inductive", color="#0b875b")
        ax.bar(x + bw, [sage_trn[k] for k in keys], width=bw, label="GraphSAGE Transductive", color="#004990")
        for i, k in enumerate(keys):
            ax.text(i - bw, tab[k] + 0.015, f"{tab[k]:.3f}", ha="center", fontsize=7.2)
            ax.text(i, sage_ind[k] + 0.015, f"{sage_ind[k]:.3f}", ha="center", fontsize=7.2)
            ax.text(i + bw, sage_trn[k] + 0.015, f"{sage_trn[k]:.3f}", ha="center", fontsize=7.2)
    else:
        sage = sage_ind or sage_trn
        ax.bar(x - w / 2, [tab[k] for k in keys], width=w, label="Tabular MLP (SQL only)", color="#6c7a89")
        ax.bar(x + w / 2, [sage[k] for k in keys], width=w, label="GraphSAGE + SQL", color="#004990")
        for i, k in enumerate(keys):
            ax.text(i - w / 2, tab[k] + 0.02, f"{tab[k]:.3f}", ha="center", fontsize=8)
            ax.text(i + w / 2, sage[k] + 0.02, f"{sage[k]:.3f}", ha="center", fontsize=8)
    ymax = max(
        [tab[k] for k in keys]
        + ([sage_ind[k] for k in keys] if sage_ind else [])
        + ([sage_trn[k] for k in keys] if sage_trn else [])
    )
    ax.set_ylim(0, min(1.12, max(0.55, ymax + 0.14)))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("PayGuard-Graph: Fraud Model Ablation (Strict Time Split)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p1 = out_dir / "model_ablation.png"
    _save_fig(fig, p1)
    paths.append(str(p1))

    # 2. Dense RAG vs. 2-Hop GraphRAG (only when memo benchmark ran)
    if not results.get("graphrag", {}).get("skipped", False):
        d = results["graphrag"]["dense_tfidf"]
        g = results["graphrag"]["graphrag_2hop"]
        rlabels = ["Recall@1", "Recall@3", "Recall@5", "MRR"]
        rkeys = ["recall_at_1", "recall_at_3", "recall_at_5", "mrr"]
        x2 = np.arange(len(rlabels))
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.bar(x2 - w / 2, [d[k] for k in rkeys], width=w, label="Dense TF-IDF (Text Only)", color="#9aa5b1")
        ax.bar(x2 + w / 2, [g[k] for k in rkeys], width=w, label="GraphRAG (2-Hop Entity)", color="#0b875b")
        ax.set_ylim(0, 1.08)
        ax.set_xticks(x2)
        ax.set_xticklabels(rlabels)
        ax.set_ylabel("Score")
        ax.set_title("Multi-Hop Case Retrieval: Dense Baseline vs. GraphRAG")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        for i, k in enumerate(rkeys):
            ax.text(i - w / 2, d[k] + 0.02, f"{d[k]:.3f}", ha="center", fontsize=8)
            ax.text(i + w / 2, g[k] + 0.02, f"{g[k]:.3f}", ha="center", fontsize=8)
        p2 = out_dir / "graphrag_ablation.png"
        _save_fig(fig, p2)
        paths.append(str(p2))

    # 3. Fairness subgroup FPR before vs. after calibration
    fair = results["fairness"]
    tiers = sorted(fair["before_global_threshold"].keys())
    xf = np.arange(len(tiers))
    before_fpr = [fair["before_global_threshold"][t]["fpr"] for t in tiers]
    after_fpr = [fair["after_group_calibration"][t]["fpr"] for t in tiers]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.bar(xf - w / 2, before_fpr, width=w, label="Global Threshold", color="#d9534f")
    ax.bar(xf + w / 2, after_fpr, width=w, label="Per-Tier Calibrated", color="#004990")
    ax.axhline(fair["target_fpr"], color="#333333", linestyle="--", linewidth=1.0, label=f"Target FPR ({fair['target_fpr']:.2%})")
    ax.set_xticks(xf)
    ax.set_xticklabels([t.title() for t in tiers])
    ax.set_ylabel("False Positive Rate (FPR)")
    ax.set_title("Merchant-Tier Fairness Audit: FPR Before vs. After Calibration")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p3 = out_dir / "fairness_fpr.png"
    _save_fig(fig, p3)
    paths.append(str(p3))

    return paths
