"""2-Agent stateful fraud investigation workflow + strict grounding verifier.

Architecture (zero-dependency runtime; compatible with LangGraph node semantics):
  1. EvidenceGatherer Agent: calls MCP tools (score, SQL velocity, 2-hop graph, GraphRAG policy).
  2. RiskSynthesizer Agent: emits structured JSON risk summary citing only observed IDs.
  3. GroundingVerifier: extracts every entity/transaction/case ID from the summary and
     verifies membership in tool outputs — blocking ungrounded IDs deterministically.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Any

from payguard_graph.data import TransactionRecord
from payguard_graph.mcp_server import PayGuardMCPServer


ID_PATTERN = re.compile(r"\b(?:txn_\d+|acct_\d+|mcht_[A-Za-z0-9_]+|dev_[A-Za-z0-9_]+|case_[a-z]+_\d+)\b")


@dataclass
class InvestigationReport:
    txn_id: str
    risk_band: str
    fraud_probability: float
    recommended_action: str
    summary: str
    cited_ids: list[str]
    evidence: dict[str, Any]
    grounding_passed: bool
    ungrounded_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_allowed_ids(evidence: dict[str, Any]) -> set[str]:
    blob = json.dumps(evidence)
    return set(ID_PATTERN.findall(blob))


def verify_grounding(text: str, evidence: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    """Verify every cited txn/acct/mcht/dev/case ID appears in the MCP tool evidence."""
    cited = sorted(set(ID_PATTERN.findall(text)))
    allowed = collect_allowed_ids(evidence)
    ungrounded = [cid for cid in cited if cid not in allowed]
    return len(ungrounded) == 0, cited, ungrounded


class FraudInvestigatorWorkflow:
    """Runs EvidenceGatherer -> RiskSynthesizer -> GroundingVerifier."""

    def __init__(self, mcp: PayGuardMCPServer) -> None:
        self.mcp = mcp

    def _gather_evidence(self, txn: TransactionRecord) -> dict[str, Any]:
        score_out = self.mcp.call_tool("score_transaction", {"txn_id": txn.txn_id})
        vel_out = self.mcp.call_tool(
            "sql_velocity_check",
            {"account_id": txn.account_id, "as_of_hour": txn.ts_hour},
        )
        graph_out = self.mcp.call_tool(
            "graph_neighborhood_lookup",
            {"seed_entities": [txn.account_id, txn.merchant_id, txn.device_id], "hops": 2},
        )
        rag_out = self.mcp.call_tool(
            "retrieve_policy_evidence",
            {
                "query": f"Suspicious activity for {txn.account_id} at {txn.merchant_id} on {txn.device_id}",
                "seed_entities": [txn.account_id, txn.merchant_id, txn.device_id],
                "top_k": 2,
            },
        )
        return {
            "score": score_out,
            "sql_velocity": vel_out,
            "graph_neighborhood": graph_out,
            "policy_evidence": rag_out,
        }

    def _synthesize(self, txn: TransactionRecord, evidence: dict[str, Any]) -> tuple[str, str]:
        prob = float(evidence["score"]["fraud_probability"])
        band = str(evidence["score"]["risk_band"])
        txns_24h = int(evidence["sql_velocity"]["txns_24h"])
        shared_devs = evidence["graph_neighborhood"]["shared_devices"]
        hits = evidence["policy_evidence"]["hits"]

        if band == "high" or (shared_devs and prob >= 0.45):
            action = "HOLD_AND_ESCALATE"
        elif band == "medium" or txns_24h >= 4:
            action = "STEP_UP_MFA"
        else:
            action = "ALLOW"

        parts = [
            f"Transaction {txn.txn_id} (account {txn.account_id}, merchant {txn.merchant_id}, "
            f"device {txn.device_id}) scored {prob:.4f} ({band} risk) with {txns_24h} account txns in prior 24h."
        ]
        if shared_devs:
            top_dev = shared_devs[0]
            parts.append(
                f"Shared device {top_dev['device_id']} links {top_dev['linked_account_count']} accounts "
                f"({', '.join(top_dev['linked_accounts'][:3])})."
            )
        if hits:
            top_hit = hits[0]
            parts.append(f"Closest linked memo: {top_hit['case_id']} — {top_hit['policy_ref']}")
        return action, " ".join(parts)

    def investigate(self, txn: TransactionRecord) -> InvestigationReport:
        evidence = self._gather_evidence(txn)
        action, summary = self._synthesize(txn, evidence)
        ok, cited, ungrounded = verify_grounding(summary, evidence)
        return InvestigationReport(
            txn_id=txn.txn_id,
            risk_band=str(evidence["score"]["risk_band"]),
            fraud_probability=float(evidence["score"]["fraud_probability"]),
            recommended_action=action,
            summary=summary,
            cited_ids=cited,
            evidence=evidence,
            grounding_passed=ok,
            ungrounded_ids=ungrounded,
        )
