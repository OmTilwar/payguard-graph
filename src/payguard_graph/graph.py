"""Heterogeneous merchant-account-device graph construction & neighborhood tools."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Sequence

import networkx as nx
import numpy as np
import torch

from payguard_graph.data import TransactionRecord


def build_entity_graph(records: Sequence[TransactionRecord], max_hour: int | None = None) -> nx.Graph:
    """Build an undirected heterogeneous entity graph linking accounts, merchants, and devices.

    When ``max_hour`` is provided, only edges observed at or before ``max_hour``
    are included so graph topology never leaks future transactions.
    """
    g = nx.Graph()
    for r in records:
        if max_hour is not None and r.ts_hour > max_hour:
            continue
        g.add_node(r.account_id, node_type="account")
        g.add_node(r.merchant_id, node_type="merchant", tier=r.merchant_tier)
        g.add_node(r.device_id, node_type="device")

        for u, v, rel in (
            (r.account_id, r.device_id, "used_device"),
            (r.account_id, r.merchant_id, "transacted_at"),
            (r.device_id, r.merchant_id, "device_seen_at"),
        ):
            if g.has_edge(u, v):
                g[u][v]["weight"] += 1
                if len(g[u][v]["txn_ids"]) < 5:
                    g[u][v]["txn_ids"].append(r.txn_id)
            else:
                g.add_edge(u, v, weight=1, relation=rel, txn_ids=[r.txn_id])
    return g


def build_sage_tensors(
    records: Sequence[TransactionRecord],
    txn_features: np.ndarray,
    node_index: dict[str, int] | None = None,
    feature_end_idx: int | None = None,
    eval_records: Sequence[TransactionRecord] | None = None,
) -> tuple[dict[str, int], np.ndarray, torch.Tensor, dict[str, tuple[int, int, int]]]:
    """Build normalized node feature matrix and **sparse** row-normalized adjacency.

    Using ``torch.sparse_coo_tensor`` keeps memory ``O(E)`` instead of ``O(N^2)``,
    scaling smoothly from synthetic graphs to 590k IEEE-CIS transactions on CPU.

    When ``feature_end_idx`` is set, ONLY ``records[:feature_end_idx]`` contribute
    edges, degrees, and mean transaction statistics — enabling **strict inductive
    evaluation** where future val/test edges never leak into training topology.
    ``eval_records`` (optional) ensures unseen entity IDs receive valid zero-degree
    slots so they can be indexed safely at inference time.
    """
    nodes: dict[str, int] = dict(node_index) if node_index is not None else {}
    node_types: list[str] = ["account"] * len(nodes)

    def ensure(nid: str, ntype: str) -> int:
        if nid not in nodes:
            nodes[nid] = len(nodes)
            node_types.append(ntype)
        return nodes[nid]

    limit = len(records) if feature_end_idx is None else min(len(records), feature_end_idx)
    active_records = records[:limit]

    for r in active_records:
        ensure(r.account_id, "account")
        ensure(r.merchant_id, "merchant")
        ensure(r.device_id, "device")

    if eval_records is not None:
        for r in eval_records:
            ensure(r.account_id, "account")
            ensure(r.merchant_id, "merchant")
            ensure(r.device_id, "device")

    n_nodes = len(nodes)
    feat_dim = txn_features.shape[1]
    type_dim = 3
    x_sum = np.zeros((n_nodes, feat_dim), dtype=np.float32)
    x_cnt = np.zeros((n_nodes, 1), dtype=np.float32)
    edge_counts: defaultdict[tuple[int, int], float] = defaultdict(float)

    txn_entity_idx: dict[str, tuple[int, int, int]] = {}
    for r, row in zip(active_records, txn_features[:limit]):
        ia = nodes[r.account_id]
        im = nodes[r.merchant_id]
        idv = nodes[r.device_id]
        txn_entity_idx[r.txn_id] = (ia, im, idv)
        for i in (ia, im, idv):
            x_sum[i] += row
            x_cnt[i, 0] += 1.0
        for u, v in ((ia, idv), (idv, ia), (ia, im), (im, ia), (idv, im), (im, idv)):
            edge_counts[(u, v)] += 1.0

    if eval_records is not None:
        for r in eval_records:
            if r.txn_id not in txn_entity_idx:
                txn_entity_idx[r.txn_id] = (nodes[r.account_id], nodes[r.merchant_id], nodes[r.device_id])

    # Log-scale weights and row-normalize into sparse COO adjacency
    deg = np.zeros(n_nodes, dtype=np.float32)
    distinct_nbr = np.zeros((n_nodes, 1), dtype=np.float32)
    rows_list: list[int] = []
    cols_list: list[int] = []
    vals_list: list[float] = []
    for (u, v), cnt in edge_counts.items():
        w = float(np.log1p(cnt))
        deg[u] += w
        distinct_nbr[u, 0] += 1.0
        rows_list.append(u)
        cols_list.append(v)
        vals_list.append(w)

    norm_vals = [w / deg[u] if deg[u] > 0 else 0.0 for u, w in zip(rows_list, vals_list)]
    indices = torch.tensor([rows_list, cols_list], dtype=torch.long)
    values = torch.tensor(norm_vals, dtype=torch.float32)
    adj_norm = torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes)).coalesce()

    type_oh = np.zeros((n_nodes, type_dim), dtype=np.float32)
    for i, nt in enumerate(node_types):
        type_oh[i, {"account": 0, "merchant": 1, "device": 2}[nt]] = 1.0
    log_deg = np.log1p(x_cnt)
    distinct_nbr_log = np.log1p(distinct_nbr)

    x_mean = x_sum / np.where(x_cnt > 0, x_cnt, 1.0)
    node_features = np.concatenate([type_oh, log_deg, distinct_nbr_log, x_mean], axis=1).astype(np.float32)
    return nodes, node_features, adj_norm, txn_entity_idx


def k_hop_subgraph_summary(
    g: nx.Graph,
    seed_entities: Sequence[str],
    hops: int = 2,
    max_nodes: int = 25,
) -> dict[str, object]:
    """Extract a bounded k-hop entity neighborhood for GraphRAG & MCP tooling."""
    visited: set[str] = set()
    q: deque[tuple[str, int]] = deque()
    for s in seed_entities:
        if s in g and s not in visited:
            visited.add(s)
            q.append((s, 0))

    edges_out: list[dict[str, object]] = []
    seen_edges: set[tuple[str, str]] = set()
    shared_devices: list[dict[str, object]] = []

    while q and len(visited) < max_nodes:
        node, dist = q.popleft()
        if dist >= hops:
            continue
        for nbr in sorted(g.neighbors(node)):
            edge_key = (min(node, nbr), max(node, nbr))
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                edata = g[node][nbr]
                edges_out.append(
                    {
                        "source": node,
                        "target": nbr,
                        "relation": edata.get("relation", "linked"),
                        "weight": int(edata.get("weight", 1)),
                        "sample_txn_ids": list(edata.get("txn_ids", []))[:3],
                    }
                )
            if nbr not in visited and len(visited) < max_nodes:
                visited.add(nbr)
                q.append((nbr, dist + 1))

    for node in sorted(visited):
        if g.nodes[node].get("node_type") == "device":
            accts = [n for n in g.neighbors(node) if g.nodes[n].get("node_type") == "account"]
            if len(accts) >= 2:
                shared_devices.append(
                    {
                        "device_id": node,
                        "linked_account_count": len(accts),
                        "linked_accounts": sorted(accts)[:8],
                    }
                )

    return {
        "seed_entities": [s for s in seed_entities if s in g],
        "discovered_entities": sorted(visited),
        "node_count": len(visited),
        "edge_count": len(edges_out),
        "shared_devices": shared_devices,
        "edges": edges_out[:20],
    }
