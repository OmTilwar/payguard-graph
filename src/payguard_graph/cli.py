"""CLI entrypoint running the full PayGuard-Graph pipeline and saving JSON/plot artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from payguard_graph.agents import FraudInvestigatorWorkflow
from payguard_graph.data import (
    generate_synthetic_transactions,
    load_ieee_cis_subset,
    save_transactions_csv,
)
from payguard_graph.features import SQLFeatureStore, temporal_split_indices
from payguard_graph.graph import build_entity_graph, build_sage_tensors
from payguard_graph.graphrag import HybridCaseRetriever, benchmark_retrievers, build_multihop_queries
from payguard_graph.mcp_server import PayGuardMCPServer
from payguard_graph.metrics import evaluate_predictions, fairness_audit_and_calibrate
from payguard_graph.models import train_graphsage, train_graphsage_inductive, train_tabular_baseline
from payguard_graph.plots import plot_all_results


def run_benchmark(
    out_dir: Path,
    seed: int = 42,
    ieee_csv: Path | None = None,
    identity_csv: Path | None = None,
    max_rows: int = 25000,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if ieee_csv and ieee_csv.exists():
        records = load_ieee_cis_subset(ieee_csv, identity_csv, max_rows=max_rows)
        case_docs = []
        data_source = f"ieee_cis_subset ({len(records)} rows)"
    else:
        records, case_docs = generate_synthetic_transactions(seed=seed)
        save_transactions_csv(records, out_dir / "synthetic_transactions.csv")
        data_source = "synthetic_heterogeneous_benchmark"

    store = SQLFeatureStore(":memory:")
    store.load_records(records)
    txn_ids, x_txn, y_all = store.extract_feature_matrix()
    txn_map = {r.txn_id: r for r in records}
    ordered_records = [txn_map[tid] for tid in txn_ids]

    train_idx, val_idx, test_idx = temporal_split_indices(ordered_records)

    # 1. Tabular baseline (SQL causal features only)
    _, tab_test_prob, tab_temp = train_tabular_baseline(
        x_txn[train_idx], y_all[train_idx],
        x_txn[val_idx], y_all[val_idx],
        x_txn[test_idx],
        seed=seed,
    )
    tab_metrics = evaluate_predictions(y_all[test_idx], tab_test_prob)
    tab_metrics["temperature"] = tab_temp.temperature

    # 2a. Strict Inductive Temporal GraphSAGE (zero val/test edges in train graph!)
    t_end = int(train_idx[-1]) + 1
    v_end = int(val_idx[-1]) + 1
    _, nf_tr, adj_tr, emap_tr = build_sage_tensors(ordered_records, x_txn, feature_end_idx=t_end)
    _, nf_va, adj_va, emap_va = build_sage_tensors(ordered_records, x_txn, feature_end_idx=v_end)
    _, nf_te, adj_te, emap_te = build_sage_tensors(ordered_records, x_txn, feature_end_idx=len(ordered_records))

    tri_tr = np.asarray([emap_tr[ordered_records[i].txn_id] for i in train_idx], dtype=np.int64)
    tri_va = np.asarray([emap_va[ordered_records[i].txn_id] for i in val_idx], dtype=np.int64)
    tri_te = np.asarray([emap_te[ordered_records[i].txn_id] for i in test_idx], dtype=np.int64)

    sage_epochs = 65 if len(ordered_records) >= 200000 else 100
    _, sage_ind_val_prob, sage_ind_test_prob, sage_ind_temp = train_graphsage_inductive(
        train_node_features=nf_tr,
        train_adj=adj_tr,
        train_triplets=tri_tr,
        val_node_features=nf_va,
        val_adj=adj_va,
        val_triplets=tri_va,
        test_node_features=nf_te,
        test_adj=adj_te,
        test_triplets=tri_te,
        x_txn=x_txn,
        y_all=y_all,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        epochs=sage_epochs,
        seed=seed,
    )
    sage_ind_metrics = evaluate_predictions(y_all[test_idx], sage_ind_test_prob)
    sage_ind_metrics["temperature"] = sage_ind_temp.temperature

    # 2b. Transductive GraphSAGE (unlabeled full topology, masked train labels — comparison row)
    entity_triplets = np.asarray([emap_te[tid] for tid in txn_ids], dtype=np.int64)
    _, sage_trn_val_prob, sage_trn_test_prob, sage_trn_temp = train_graphsage(
        node_features=nf_te,
        adj_norm=adj_te,
        x_txn=x_txn,
        y_all=y_all,
        entity_triplets=entity_triplets,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        epochs=sage_epochs,
        seed=seed,
    )
    sage_trn_metrics = evaluate_predictions(y_all[test_idx], sage_trn_test_prob)
    sage_trn_metrics["temperature"] = sage_trn_temp.temperature

    # 3. Subgroup fairness audit on the strict INDUCTIVE model across merchant tiers
    val_groups = [ordered_records[i].merchant_tier for i in val_idx]
    test_groups = [ordered_records[i].merchant_tier for i in test_idx]
    fairness = fairness_audit_and_calibrate(
        y_all[val_idx], sage_ind_val_prob, val_groups,
        y_all[test_idx], sage_ind_test_prob, test_groups,
        target_fpr=0.03,
    )

    # 4. GraphRAG vs. Dense TF-IDF retrieval benchmark
    full_graph = build_entity_graph(ordered_records)
    retriever = HybridCaseRetriever(case_docs, full_graph)
    if case_docs:
        queries = build_multihop_queries(case_docs)
        rag_metrics = benchmark_retrievers(retriever, queries)
    else:
        rag_metrics = {"skipped": True, "reason": "No investigation memos provided for external CSV."}

    # 5. End-to-end 2-agent investigation & grounding verification audit (using inductive scores)
    score_lookup: dict[str, float] = {
        ordered_records[i].txn_id: float(p)
        for i, p in zip(test_idx, sage_ind_test_prob)
    }
    mcp = PayGuardMCPServer(store, full_graph, retriever, score_lookup)
    workflow = FraudInvestigatorWorkflow(mcp)

    top_order = np.argsort(-sage_ind_test_prob)[: min(40, len(test_idx))]
    reports = [workflow.investigate(ordered_records[int(test_idx[k])]) for k in top_order]
    ungrounded_total = sum(len(r.ungrounded_ids) for r in reports)
    grounding_pass_rate = sum(1 for r in reports if r.grounding_passed) / max(1, len(reports))

    results: dict[str, object] = {
        "data_source": data_source,
        "seed": seed,
        "dataset_summary": {
            "total_txns": len(ordered_records),
            "fraud_rate": round(float(y_all.mean()), 4),
            "train_txns": int(len(train_idx)),
            "val_txns": int(len(val_idx)),
            "test_txns": int(len(test_idx)),
            "test_positives": int(y_all[test_idx].sum()),
            "train_graph_nodes": int(nf_tr.shape[0]),
            "graph_nodes": full_graph.number_of_nodes(),
            "graph_edges": full_graph.number_of_edges(),
            "case_memos": len(case_docs),
        },
        "models": {
            "tabular_mlp": tab_metrics,
            "graphsage_inductive": sage_ind_metrics,
            "graphsage_transductive": sage_trn_metrics,
            "delta_inductive_pr_auc": round(sage_ind_metrics["pr_auc"] - tab_metrics["pr_auc"], 4),
            "delta_inductive_recall_at_1pct_fpr": round(
                sage_ind_metrics["recall_at_1pct_fpr"] - tab_metrics["recall_at_1pct_fpr"], 4
            ),
            "delta_transductive_pr_auc": round(sage_trn_metrics["pr_auc"] - tab_metrics["pr_auc"], 4),
        },
        "fairness": fairness,
        "graphrag": rag_metrics,
        "agent_investigation_audit": {
            "n_investigated_top_risk": len(reports),
            "grounding_pass_rate": round(grounding_pass_rate, 4),
            "ungrounded_id_count": ungrounded_total,
            "sample_report": reports[0].to_dict() if reports else None,
        },
    }

    plot_paths = plot_all_results(results, out_dir / "plots")
    results["plots"] = plot_paths
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    store.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="PayGuard-Graph CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run full fraud model, GraphRAG, fairness & agent audit.")
    run_p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--ieee-csv", type=Path, default=None)
    run_p.add_argument("--identity-csv", type=Path, default=None)
    run_p.add_argument("--max-rows", type=int, default=25000)

    args = parser.parse_args()
    if args.cmd == "run":
        res = run_benchmark(args.out_dir, args.seed, args.ieee_csv, args.identity_csv, args.max_rows)
        print(json.dumps({k: v for k, v in res.items() if k != "agent_investigation_audit"}, indent=2))
        audit = res["agent_investigation_audit"]
        print(
            f"\nAgent grounding audit: {audit['n_investigated_top_risk']} cases, "  # type: ignore[index]
            f"pass_rate={audit['grounding_pass_rate']:.2%}, "  # type: ignore[index]
            f"ungrounded_ids={audit['ungrounded_id_count']}"  # type: ignore[index]
        )


if __name__ == "__main__":
    main()
