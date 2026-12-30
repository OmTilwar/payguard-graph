"""GraphRAG vs. Dense/TF-IDF Vector-Only RAG retrieval & benchmark harness.

Compares:
  1. ``dense_tfidf``: pure text cosine similarity over case summaries (no graph hops)
  2. ``graphrag_2hop``: seeds text similarity with 2-hop heterogeneous entity expansion
     to recover linked collusion rings and shared-device mule investigations whose
     IDs do not appear literally in the alert query text.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Sequence

import networkx as nx

from payguard_graph.graph import k_hop_subgraph_summary


TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridCaseRetriever:
    """Self-contained TF-IDF cosine baseline + 2-hop GraphRAG retriever."""

    def __init__(self, case_docs: Sequence[dict[str, Any]], entity_graph: nx.Graph) -> None:
        self.docs = list(case_docs)
        self.graph = entity_graph
        self.doc_tokens: list[list[str]] = [
            tokenize(f"{d['title']} {d['summary']} {d['policy_ref']}")
            for d in self.docs
        ]
        self.doc_entities: list[set[str]] = [set(d["entities"]) for d in self.docs]

        # Build inverted index & IDF table
        n = max(1, len(self.docs))
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf: dict[str, float] = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.doc_vecs: list[dict[str, float]] = [self._tfidf(toks) for toks in self.doc_tokens]

    def _tfidf(self, tokens: Sequence[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {t: (1.0 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())

    def retrieve_dense(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        qv = self._tfidf(tokenize(query))
        scored = []
        for idx, dv in enumerate(self.doc_vecs):
            score = self._cosine(qv, dv)
            scored.append((score, idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [
            {"case_id": self.docs[idx]["case_id"], "score": round(score, 4), "doc": self.docs[idx]}
            for score, idx in scored[:top_k]
        ]

    def retrieve_graphrag(
        self,
        query: str,
        seed_entities: Sequence[str],
        hops: int = 2,
        top_k: int = 5,
        graph_weight: float = 0.65,
    ) -> tuple[list[dict[str, Any]], dict[str, object]]:
        qv = self._tfidf(tokenize(query))
        sub = k_hop_subgraph_summary(self.graph, seed_entities, hops=hops, max_nodes=35)
        expanded = set(sub["discovered_entities"])  # type: ignore[arg-type]
        direct = set(seed_entities)

        scored = []
        for idx, dv in enumerate(self.doc_vecs):
            text_sim = self._cosine(qv, dv)
            ent_set = self.doc_entities[idx]
            direct_overlap = len(ent_set & direct)
            hop_overlap = len(ent_set & (expanded - direct))
            graph_score = min(1.0, 0.5 * direct_overlap + 0.35 * hop_overlap)
            combined = (1.0 - graph_weight) * text_sim + graph_weight * graph_score
            scored.append((combined, text_sim, graph_score, idx))
        scored.sort(key=lambda x: (-x[0], x[3]))
        hits = [
            {
                "case_id": self.docs[idx]["case_id"],
                "score": round(comb, 4),
                "text_score": round(ts, 4),
                "graph_score": round(gs, 4),
                "doc": self.docs[idx],
            }
            for comb, ts, gs, idx in scored[:top_k]
        ]
        return hits, sub


def build_multihop_queries(case_docs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create multi-hop analyst queries omitting direct case IDs and co-conspirator IDs."""
    queries: list[dict[str, Any]] = []
    for doc in case_docs:
        entities = list(doc["entities"])
        if len(entities) < 2:
            continue
        # Query only names a single anchor entity + generic risk description so
        # pure text similarity struggles while 2-hop graph expansion recovers the case.
        anchor = entities[0]
        queries.append(
            {
                "query_id": f"q_{doc['case_id']}",
                "query": f"Suspicious burst activity involving {anchor}; identify linked prior investigations and policy.",
                "seed_entities": [anchor],
                "target_case_id": doc["case_id"],
            }
        )
    return queries


def benchmark_retrievers(
    retriever: HybridCaseRetriever,
    queries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate Dense-Only vs. 2-Hop GraphRAG on Recall@1, Recall@3, Recall@5, and MRR."""
    def _eval(mode: str) -> dict[str, float]:
        r1 = r3 = r5 = 0
        rr_sum = 0.0
        for q in queries:
            if mode == "dense":
                hits = retriever.retrieve_dense(q["query"], top_k=5)
            else:
                hits, _ = retriever.retrieve_graphrag(q["query"], q["seed_entities"], hops=2, top_k=5)
            ids = [h["case_id"] for h in hits]
            target = q["target_case_id"]
            if target in ids:
                rank = ids.index(target) + 1
                rr_sum += 1.0 / rank
                if rank <= 1:
                    r1 += 1
                if rank <= 3:
                    r3 += 1
                if rank <= 5:
                    r5 += 1
        n = max(1, len(queries))
        return {
            "n_queries": n,
            "recall_at_1": round(r1 / n, 4),
            "recall_at_3": round(r3 / n, 4),
            "recall_at_5": round(r5 / n, 4),
            "mrr": round(rr_sum / n, 4),
        }

    dense = _eval("dense")
    graph = _eval("graphrag_2hop")
    return {
        "dense_tfidf": dense,
        "graphrag_2hop": graph,
        "delta_recall_at_5_pts": round((graph["recall_at_5"] - dense["recall_at_5"]) * 100, 2),
        "delta_mrr": round(graph["mrr"] - dense["mrr"], 4),
    }
