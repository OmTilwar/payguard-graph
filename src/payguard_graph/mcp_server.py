"""MCP-compatible JSON-RPC 2.0 tool server exposing SQL, graph, scoring & GraphRAG tools."""

from __future__ import annotations

import json
import sys
from typing import Any

import networkx as nx

from payguard_graph.features import SQLFeatureStore
from payguard_graph.graph import k_hop_subgraph_summary
from payguard_graph.graphrag import HybridCaseRetriever


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "sql_velocity_check",
        "description": "Compute causal SQL transaction velocity stats for an account up to as_of_hour.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "account_id": {"type": "string"},
                "as_of_hour": {"type": "integer"},
            },
            "required": ["account_id", "as_of_hour"],
        },
    },
    {
        "name": "graph_neighborhood_lookup",
        "description": "Expand k-hop entity neighborhood across accounts, merchants, and shared devices.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seed_entities": {"type": "array", "items": {"type": "string"}},
                "hops": {"type": "integer", "default": 2},
            },
            "required": ["seed_entities"],
        },
    },
    {
        "name": "score_transaction",
        "description": "Look up calibrated model fraud probability for a transaction ID.",
        "inputSchema": {
            "type": "object",
            "properties": {"txn_id": {"type": "string"}},
            "required": ["txn_id"],
        },
    },
    {
        "name": "retrieve_policy_evidence",
        "description": "Retrieve linked investigation memos & fraud policy snippets via 2-hop GraphRAG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "seed_entities": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer", "default": 3},
            },
            "required": ["query", "seed_entities"],
        },
    },
]


class PayGuardMCPServer:
    """In-process & stdio JSON-RPC 2.0 server compliant with MCP tools/list & tools/call."""

    def __init__(
        self,
        store: SQLFeatureStore,
        graph: nx.Graph,
        retriever: HybridCaseRetriever,
        txn_scores: dict[str, float],
    ) -> None:
        self.store = store
        self.graph = graph
        self.retriever = retriever
        self.txn_scores = txn_scores

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "sql_velocity_check":
            return self.store.account_velocity_summary(
                account_id=str(arguments["account_id"]),
                as_of_hour=int(arguments["as_of_hour"]),
            )
        if name == "graph_neighborhood_lookup":
            return k_hop_subgraph_summary(
                self.graph,
                seed_entities=[str(e) for e in arguments["seed_entities"]],
                hops=int(arguments.get("hops", 2)),
            )
        if name == "score_transaction":
            tid = str(arguments["txn_id"])
            if tid not in self.txn_scores:
                raise KeyError(f"Unknown txn_id: {tid}")
            score = float(self.txn_scores[tid])
            return {
                "txn_id": tid,
                "fraud_probability": round(score, 4),
                "risk_band": "high" if score >= 0.7 else ("medium" if score >= 0.35 else "low"),
            }
        if name == "retrieve_policy_evidence":
            hits, sub = self.retriever.retrieve_graphrag(
                query=str(arguments["query"]),
                seed_entities=[str(e) for e in arguments["seed_entities"]],
                hops=2,
                top_k=int(arguments.get("top_k", 3)),
            )
            return {
                "hits": [
                    {
                        "case_id": h["case_id"],
                        "score": h["score"],
                        "title": h["doc"]["title"],
                        "policy_ref": h["doc"]["policy_ref"],
                        "entities": h["doc"]["entities"],
                        "sample_txn_ids": h["doc"]["sample_txn_ids"],
                    }
                    for h in hits
                ],
                "expanded_entity_count": sub["node_count"],
            }
        raise ValueError(f"Unknown tool: {name}")

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}
        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "payguard-graph-mcp", "version": "0.1.0"},
                    },
                }
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}
            if method == "tools/call":
                tname = params["name"]
                targs = params.get("arguments") or {}
                out = self.call_tool(tname, targs)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(out)}]},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            resp = self.handle_jsonrpc(json.loads(line))
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
