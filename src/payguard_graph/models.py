"""Models: Tabular Baseline MLP/LogReg, Pure-PyTorch GraphSAGE, and Temperature Scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Standardizer:
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = np.where(x.std(axis=0, keepdims=True) > 1e-6, x.std(axis=0, keepdims=True), 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        return ((x - self.mean) / self.std).astype(np.float32)


class TabularMLP(nn.Module):
    """Tabular-only baseline (zero graph message passing)."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SAGEConv(nn.Module):
    """Mean-aggregating GraphSAGE layer (Hamilton et al., 2017) in pure PyTorch."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_nbr = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        if adj_norm.is_sparse:
            nbr = torch.sparse.mm(adj_norm, x)
        else:
            nbr = torch.matmul(adj_norm, x)
        return self.lin_self(x) + self.lin_nbr(nbr)


class FraudGraphSAGE(nn.Module):
    """2-layer GraphSAGE encoder + transaction edge-risk head combining causal SQL features."""

    def __init__(
        self,
        node_in_dim: int,
        txn_in_dim: int,
        emb_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv1 = SAGEConv(node_in_dim, emb_dim)
        self.conv2 = SAGEConv(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        # Head receives: txn causal SQL features + (account, merchant, device) embeddings
        self.head = nn.Sequential(
            nn.Linear(txn_in_dim + 3 * emb_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def encode_nodes(self, x_nodes: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x_nodes, adj_norm))
        h = self.dropout(h)
        h = F.relu(self.conv2(h, adj_norm))
        return h

    def forward(
        self,
        x_nodes: torch.Tensor,
        adj_norm: torch.Tensor,
        x_txn: torch.Tensor,
        acct_idx: torch.Tensor,
        mcht_idx: torch.Tensor,
        dev_idx: torch.Tensor,
    ) -> torch.Tensor:
        h = self.encode_nodes(x_nodes, adj_norm)
        z = torch.cat([x_txn, h[acct_idx], h[mcht_idx], h[dev_idx]], dim=-1)
        return self.head(z).squeeze(-1)


@dataclass
class CalibratedTemperature:
    temperature: float = 1.0

    def apply(self, logits: np.ndarray) -> np.ndarray:
        z = np.clip(logits / max(0.05, self.temperature), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> CalibratedTemperature:
    """Grid-search temperature scaling minimizing validation NLL."""
    y = val_labels.astype(np.float64)
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.3, 4.0, 75):
        z = np.clip(val_logits / t, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return CalibratedTemperature(temperature=round(best_t, 4))


def train_tabular_baseline(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    epochs: int = 80,
    lr: float = 1e-2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, CalibratedTemperature]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = Standardizer().fit(x_train)
    xt = torch.from_numpy(scaler.transform(x_train))
    yt = torch.from_numpy(y_train.astype(np.float32))
    xv = torch.from_numpy(scaler.transform(x_val))
    xte = torch.from_numpy(scaler.transform(x_test))

    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    pos_weight = torch.tensor([min(12.0, max(1.0, neg / max(1.0, pos)))])

    model = TabularMLP(in_dim=x_train.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_loss = float("inf")
    best_state = None
    yv = torch.from_numpy(y_val.astype(np.float32))

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(model(xv), yv).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(xv).numpy()
        test_logits = model(xte).numpy()

    temp = fit_temperature(val_logits, y_val)
    return temp.apply(val_logits), temp.apply(test_logits), temp


def train_graphsage(
    node_features: np.ndarray,
    adj_norm: torch.Tensor | np.ndarray,
    x_txn: np.ndarray,
    y_all: np.ndarray,
    entity_triplets: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    epochs: int = 110,
    lr: float = 8e-3,
    seed: int = 42,
) -> tuple[FraudGraphSAGE, np.ndarray, np.ndarray, CalibratedTemperature]:
    """Train GraphSAGE strictly supervising on ``train_idx`` labels."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    node_scaler = Standardizer().fit(node_features)
    txn_scaler = Standardizer().fit(x_txn[train_idx])

    xn = torch.from_numpy(node_scaler.transform(node_features))
    adj = adj_norm if isinstance(adj_norm, torch.Tensor) else torch.from_numpy(adj_norm.astype(np.float32))
    xt_all = torch.from_numpy(txn_scaler.transform(x_txn))
    y_t = torch.from_numpy(y_all.astype(np.float32))
    ent = torch.from_numpy(entity_triplets.astype(np.int64))

    tr = torch.from_numpy(train_idx)
    va = torch.from_numpy(val_idx)
    te = torch.from_numpy(test_idx)

    pos = float(y_all[train_idx].sum())
    neg = float(len(train_idx) - pos)
    pos_weight = torch.tensor([min(12.0, max(1.0, neg / max(1.0, pos)))])

    model = FraudGraphSAGE(node_in_dim=node_features.shape[1], txn_in_dim=x_txn.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits_tr = model(xn, adj, xt_all[tr], ent[tr, 0], ent[tr, 1], ent[tr, 2])
        loss = loss_fn(logits_tr, y_t[tr])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits_va = model(xn, adj, xt_all[va], ent[va, 0], ent[va, 1], ent[va, 2])
            v_loss = float(loss_fn(logits_va, y_t[va]).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(xn, adj, xt_all[va], ent[va, 0], ent[va, 1], ent[va, 2]).numpy()
        test_logits = model(xn, adj, xt_all[te], ent[te, 0], ent[te, 1], ent[te, 2]).numpy()

    temp = fit_temperature(val_logits, y_all[val_idx])
    return model, temp.apply(val_logits), temp.apply(test_logits), temp


def train_graphsage_inductive(
    train_node_features: np.ndarray,
    train_adj: torch.Tensor,
    train_triplets: np.ndarray,
    val_node_features: np.ndarray,
    val_adj: torch.Tensor,
    val_triplets: np.ndarray,
    test_node_features: np.ndarray,
    test_adj: torch.Tensor,
    test_triplets: np.ndarray,
    x_txn: np.ndarray,
    y_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    epochs: int = 80,
    lr: float = 8e-3,
    seed: int = 42,
) -> tuple[FraudGraphSAGE, np.ndarray, np.ndarray, CalibratedTemperature]:
    """Strict inductive temporal GraphSAGE:

    - Scalers fit STRICTLY on train-window node features and train transactions.
    - Training message passing runs STRICTLY on ``G_train`` (zero val/test edges).
    - Validation runs on ``G_val`` (``<= val_end``; zero test edges).
    - Test runs on ``G_test`` (``<= test_end``; unlabeled historical graph).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    node_scaler = Standardizer().fit(train_node_features)
    txn_scaler = Standardizer().fit(x_txn[train_idx])

    xn_tr = torch.from_numpy(node_scaler.transform(train_node_features))
    xn_va = torch.from_numpy(node_scaler.transform(val_node_features))
    xn_te = torch.from_numpy(node_scaler.transform(test_node_features))

    xt_tr = torch.from_numpy(txn_scaler.transform(x_txn[train_idx]))
    xt_va = torch.from_numpy(txn_scaler.transform(x_txn[val_idx]))
    xt_te = torch.from_numpy(txn_scaler.transform(x_txn[test_idx]))

    yt_tr = torch.from_numpy(y_all[train_idx].astype(np.float32))
    yt_va = torch.from_numpy(y_all[val_idx].astype(np.float32))

    ent_tr = torch.from_numpy(train_triplets.astype(np.int64))
    ent_va = torch.from_numpy(val_triplets.astype(np.int64))
    ent_te = torch.from_numpy(test_triplets.astype(np.int64))

    pos = float(y_all[train_idx].sum())
    neg = float(len(train_idx) - pos)
    pos_weight = torch.tensor([min(12.0, max(1.0, neg / max(1.0, pos)))])

    model = FraudGraphSAGE(node_in_dim=train_node_features.shape[1], txn_in_dim=x_txn.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits_tr = model(xn_tr, train_adj, xt_tr, ent_tr[:, 0], ent_tr[:, 1], ent_tr[:, 2])
        loss = loss_fn(logits_tr, yt_tr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits_va = model(xn_va, val_adj, xt_va, ent_va[:, 0], ent_va[:, 1], ent_va[:, 2])
            v_loss = float(loss_fn(logits_va, yt_va).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(xn_va, val_adj, xt_va, ent_va[:, 0], ent_va[:, 1], ent_va[:, 2]).numpy()
        test_logits = model(xn_te, test_adj, xt_te, ent_te[:, 0], ent_te[:, 1], ent_te[:, 2]).numpy()

    temp = fit_temperature(val_logits, y_all[val_idx])
    return model, temp.apply(val_logits), temp.apply(test_logits), temp
