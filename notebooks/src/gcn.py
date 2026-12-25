"""Graph convolutional network (Kipf and Welling, 2017) for the choice of the control level.

PyTorch is imported only inside the training function, which runs in a separate process. The fitted
weights are stored as NumPy arrays, so prediction needs no PyTorch. This also keeps the OpenMP
libraries of PyTorch and LightGBM apart; on macOS they cannot share one process.
"""
from __future__ import annotations

import time

import numpy as np

from . import control as ct


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


class GraphClassifier:
    """Three-layer GCN over the buses with mean and max pooling, trained with Adam."""

    def __init__(self, seed: int, hidden: int, learning_rate: float, dropout: float, epochs: int = 60, batch: int = 128):
        self.seed, self.hidden, self.learning_rate, self.dropout = seed, hidden, learning_rate, dropout
        self.epochs, self.batch = epochs, batch

    def fit(self, graph: tuple[np.ndarray, np.ndarray], y: np.ndarray) -> "GraphClassifier":
        import torch
        from torch import nn

        class Network(nn.Module):
            def __init__(self, n_in: int, hidden: int, dropout: float):
                super().__init__()
                self.inp = nn.Linear(n_in, hidden)
                self.layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(3))
                self.drop = nn.Dropout(dropout)
                self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

            def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
                h = torch.relu(self.inp(x))
                for layer in self.layers:
                    h = h + self.drop(torch.relu(layer(adj @ h)))
                return self.out(torch.cat([h.mean(1), h.amax(1)], dim=1))

        torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        self.mean_, self.std_ = graph[0].mean((0, 1)), graph[0].std((0, 1)) + 1e-12
        x_t, a_t = (torch.tensor(values) for values in self._scaled(graph))
        y_t = torch.as_tensor(y, dtype=torch.long)
        net = Network(x_t.shape[2], self.hidden, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        order = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            net.train()
            for part in torch.randperm(len(y_t), generator=order).split(self.batch):
                opt.zero_grad()
                nn.functional.cross_entropy(net(x_t[part], a_t[part]), y_t[part]).backward()
                opt.step()
            plan.step()
        self.weights_ = {name: value.detach().numpy().copy() for name, value in net.state_dict().items()}
        return self

    def _scaled(self, graph) -> tuple[np.ndarray, np.ndarray]:
        x, adj = graph
        return ((x - self.mean_) / self.std_).astype(np.float32), np.array(adj, dtype=np.float32)

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.weights_[f"{name}.weight"].T + self.weights_[f"{name}.bias"]

    def predict(self, graph) -> np.ndarray:
        x, adj = self._scaled(graph)
        h = _relu(self._linear("inp", x))
        for i in range(3):
            h = h + _relu(self._linear(f"layers.{i}", adj @ h))
        pooled = np.concatenate([h.mean(1), h.max(1)], axis=1)
        return self._linear("out.2", _relu(self._linear("out.0", pooled))).argmax(1)


def fit_graph_model(params: dict, seed: int, graph, y: np.ndarray) -> tuple[GraphClassifier, float]:
    """Train one network and return it with the training time in seconds."""
    start = time.perf_counter()
    model = GraphClassifier(seed=seed, **params).fit(graph, y)
    return model, time.perf_counter() - start


def graph_inputs(study: ct.Study, idx: np.ndarray, p: np.ndarray, q: np.ndarray, outage_h: np.ndarray):
    """Bus attributes (n, 33, 9) and normalised adjacency (n, 33, 33) for the selected states."""
    top = study.v_source[idx] + ct.oltc_steps_to_top(study.v_source[idx]) * ct.OLTC_STEP
    n_bus = p.shape[1]
    x = np.zeros((len(idx), n_bus, 9))
    adj = np.zeros((len(idx), n_bus, n_bus), dtype=np.float32)
    x[:, :, 0], x[:, :, 1] = p, q
    for tid in np.unique(study.topology_id[idx]):
        k, feeder = np.where(study.topology_id[idx] == tid)[0], study.feeders[tid]
        x[k, :, 2] = ct.linear_flow(feeder, p[k], q[k], study.v_source[idx[k]])[0]
        x[k, :, 3] = ct.linear_flow(feeder, p[k], q[k], top[k])[0]
        distance, a = np.zeros(n_bus), np.eye(n_bus)
        for bus in feeder.order[1:]:
            distance[bus] = distance[feeder.parent[bus]] + abs(feeder.z[bus])
            a[bus, feeder.parent[bus]] = a[feeder.parent[bus], bus] = 1.0
        x[k, :, 4] = distance
        d = 1 / np.sqrt(a.sum(1))
        adj[k] = a * d[:, None] * d[None, :]
    hour = study.hour[idx]
    for j, values in enumerate((np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), outage_h,
                                study.meta["missing_rate"].to_numpy()[idx]), start=5):
        x[:, :, j] = np.asarray(values)[:, None]
    return x, adj
