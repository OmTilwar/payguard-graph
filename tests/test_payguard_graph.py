"""Automated test suite for PayGuard-Graph (uses stdlib unittest; compatible with pytest)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from payguard_graph.agents import FraudInvestigatorWorkflow, verify_grounding
from payguard_graph.data import generate_synthetic_transactions
from payguard_graph.features import SQLFeatureStore, temporal_split_indices
from payguard_graph.graph import build_entity_graph, build_sage_tensors, k_hop_subgraph_summary
from payguard_graph.graphrag import HybridCaseRetriever, benchmark_retrievers, build_multihop_queries
from payguard_graph.mcp_server import PayGuardMCPServer
from payguard_graph.metrics import (
    expected_calibration_error,
    fairness_audit_and_calibrate,
    pr_auc,
    recall_at_fpr,
    roc_auc,
)
from payguard_graph.models import train_graphsage, train_tabular_baseline


class TestPayGuardGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records, cls.case_docs = generate_synthetic_transactions(
            n_accounts=160,
            n_merchants=45,
            n_devices=180,
            n_normal_txns=1600,
            n_fraud_rings=8,
            n_velocity_accounts=8,
            n_mule_devices=6,
            seed=7,
        )
        cls.store = SQLFeatureStore(":memory:")
        cls.store.load_records(cls.records)
        cls.txn_ids, cls.x_txn, cls.y_all = cls.store.extract_feature_matrix()
        txn_map = {r.txn_id: r for r in cls.records}
        cls.ordered = [txn_map[tid] for tid in cls.txn_ids]
        cls.graph = build_entity_graph(cls.ordered)
        cls.retriever = HybridCaseRetriever(cls.case_docs, cls.graph)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.store.close()

    def test_temporal_split_strictly_chronological(self) -> None:
        tr, va, te = temporal_split_indices(self.ordered)
        self.assertLessEqual(self.ordered[tr[-1]].ts_hour, self.ordered[va[0]].ts_hour)
        self.assertLessEqual(self.ordered[va[-1]].ts_hour, self.ordered[te[0]].ts_hour)
        self.assertEqual(len(tr) + len(va) + len(te), len(self.ordered))

    def test_causal_sql_features_no_nans(self) -> None:
        self.assertFalse(np.isnan(self.x_txn).any())
        self.assertFalse(np.isinf(self.x_txn).any())
        self.assertEqual(self.x_txn.shape[0], len(self.ordered))
        # First transaction ever must have 0 prior 24h txns for its account
        self.assertEqual(float(self.x_txn[0, 3]), 0.0)

    def test_causal_sql_future_insertion_does_not_change_past_features(self) -> None:
        from payguard_graph.data import TransactionRecord

        s1 = SQLFeatureStore(":memory:")
        base = self.ordered[:120]
        s1.load_records(base)
        _, x1, _ = s1.extract_feature_matrix()

        s2 = SQLFeatureStore(":memory:")
        future = TransactionRecord(
            txn_id="txn_999999",
            ts_hour=base[-1].ts_hour + 50,
            account_id=base[0].account_id,
            merchant_id=base[0].merchant_id,
            device_id=base[0].device_id,
            amount=99999.0,
            channel="web",
            merchant_tier="enterprise",
            account_age_days=1,
            is_new_device=1,
            is_fraud=1,
            fraud_pattern="velocity_burst",
        )
        s2.load_records([*base, future])
        _, x2, _ = s2.extract_feature_matrix()
        np.testing.assert_allclose(x1, x2[: len(base)], atol=1e-6)
        s1.close()
        s2.close()

    def test_metrics_exact_sanity(self) -> None:
        y = np.array([0, 0, 1, 1])
        good = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(pr_auc(y, good), 1.0, places=4)
        self.assertAlmostEqual(roc_auc(y, good), 1.0, places=4)
        rec, _ = recall_at_fpr(y, good, target_fpr=0.01)
        self.assertAlmostEqual(rec, 1.0, places=4)
        self.assertLessEqual(expected_calibration_error(y, good), 0.2)

    def test_graphrag_outperforms_dense_tfidf_on_multihop(self) -> None:
        queries = build_multihop_queries(self.case_docs)
        res = benchmark_retrievers(self.retriever, queries)
        self.assertGreaterEqual(res["graphrag_2hop"]["recall_at_5"], res["dense_tfidf"]["recall_at_5"])
        self.assertGreater(res["graphrag_2hop"]["mrr"], 0.5)

    def test_mcp_jsonrpc_contract(self) -> None:
        scores = {r.txn_id: 0.85 for r in self.ordered[:5]}
        mcp = PayGuardMCPServer(self.store, self.graph, self.retriever, scores)
        lst = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tool_names = [t["name"] for t in lst["result"]["tools"]]
        self.assertIn("graph_neighborhood_lookup", tool_names)
        self.assertIn("sql_velocity_check", tool_names)

        call = mcp.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "score_transaction", "arguments": {"txn_id": self.ordered[0].txn_id}},
            }
        )
        self.assertIn("content", call["result"])

        err = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "unknown/method"})
        self.assertIn("error", err)

    def test_grounding_verifier_blocks_hallucinated_ids(self) -> None:
        evidence = {"score": {"txn_id": "txn_000010", "fraud_probability": 0.91}}
        ok, cited, ungrounded = verify_grounding("Flagged txn_000010 and linked txn_999999.", evidence)
        self.assertFalse(ok)
        self.assertIn("txn_999999", ungrounded)
        self.assertIn("txn_000010", cited)

        ok2, _, ungrounded2 = verify_grounding("Flagged txn_000010 only.", evidence)
        self.assertTrue(ok2)
        self.assertEqual(ungrounded2, [])

    def test_2agent_investigator_produces_grounded_report(self) -> None:
        fraud_txn = next(r for r in self.ordered if r.is_fraud == 1 and r.fraud_pattern == "collusion_ring")
        scores = {fraud_txn.txn_id: 0.92}
        mcp = PayGuardMCPServer(self.store, self.graph, self.retriever, scores)
        wf = FraudInvestigatorWorkflow(mcp)
        report = wf.investigate(fraud_txn)
        self.assertTrue(report.grounding_passed)
        self.assertEqual(report.recommended_action, "HOLD_AND_ESCALATE")
        self.assertEqual(report.ungrounded_ids, [])

    def test_k_hop_subgraph_detects_shared_device(self) -> None:
        ring = next(d for d in self.case_docs if d["pattern"] == "collusion_ring")
        sub = k_hop_subgraph_summary(self.graph, [ring["entities"][0]], hops=2)
        self.assertGreaterEqual(sub["node_count"], 3)

    def test_graphsage_and_fairness_pipeline_runs(self) -> None:
        tr, va, te = temporal_split_indices(self.ordered)
        _, tab_te, _ = train_tabular_baseline(
            self.x_txn[tr], self.y_all[tr], self.x_txn[va], self.y_all[va], self.x_txn[te], epochs=25, seed=7
        )
        _, nf, adj, emap = build_sage_tensors(self.ordered, self.x_txn)
        triplets = np.asarray([emap[tid] for tid in self.txn_ids], dtype=np.int64)
        _, sv, st, _ = train_graphsage(
            nf, adj, self.x_txn, self.y_all, triplets, tr, va, te, epochs=35, seed=7
        )
        self.assertEqual(len(tab_te), len(te))
        self.assertGreater(roc_auc(self.y_all[te], st), 0.70)
        fair = fairness_audit_and_calibrate(
            self.y_all[va], sv, [self.ordered[i].merchant_tier for i in va],
            self.y_all[te], st, [self.ordered[i].merchant_tier for i in te],
            target_fpr=0.05,
        )
        self.assertIn("fpr_gap_before", fair)
        self.assertIn("fpr_gap_after", fair)


if __name__ == "__main__":
    unittest.main()
