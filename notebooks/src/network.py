"""33-bus feeder (MATPOWER case33bw): electrical data and radial topologies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

_bus = pd.read_csv(DATA / "raw" / "case33bw_bus.csv")
_branch = pd.read_csv(DATA / "raw" / "case33bw_branch.csv")

BASE_KV, BASE_MVA = 12.66, 10.0
N_BUS = len(_bus)
P_NOMINAL_KW = _bus["p_kw"].to_numpy(float)
Q_NOMINAL_KVAR = _bus["q_kvar"].to_numpy(float)
# Columns: from bus, to bus, resistance (ohm), reactance (ohm), status (1 = closed, 0 = tie line).
BRANCHES = _branch[["from_bus", "to_bus", "r_ohm", "x_ohm", "status"]].to_numpy(float)


@dataclass(frozen=True)
class Topology:
    topology_id: int
    edge_indices: tuple[int, ...]
    label: str


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _graph(edges) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(N_BUS))
    graph.add_edges_from([tuple(map(int, e)) for e in edges])
    return graph


def enumerate_topologies() -> list[Topology]:
    """Base network and all radial variants with one tie line closed and one line of the formed loop opened."""
    edges = BRANCHES[:, :2].astype(int) - 1
    closed = tuple(np.where(BRANCHES[:, 4] == 1)[0].tolist())
    seen: dict[frozenset[int], str] = {frozenset(closed): "base"}
    base = _graph(edges[list(closed)])
    index_of = {_edge_key(*edges[i]): i for i in closed}
    for tie in np.where(BRANCHES[:, 4] == 0)[0]:
        path = nx.shortest_path(base, source=int(edges[tie][0]), target=int(edges[tie][1]))
        for a, b in zip(path[:-1], path[1:]):
            opened = index_of[_edge_key(a, b)]
            candidate = (set(closed) - {opened}) | {int(tie)}
            if nx.is_tree(_graph(edges[sorted(candidate)])):
                seen.setdefault(frozenset(candidate),
                                f"close_{edges[tie, 0] + 1}-{edges[tie, 1] + 1}_open_{edges[opened, 0] + 1}-{edges[opened, 1] + 1}")
    ordered = sorted(seen.items(), key=lambda item: (item[1] != "base", item[1]))
    return [Topology(i, tuple(sorted(chosen)), label) for i, (chosen, label) in enumerate(ordered)]


def topology_edges(topology: Topology) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-based bus pairs, resistance and reactance (ohm) of the closed lines."""
    data = BRANCHES[np.array(topology.edge_indices)]
    return data[:, :2].astype(int) - 1, data[:, 2], data[:, 3]


def orient_tree(edges: np.ndarray, root: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parent bus, index of the feeding line and breadth-first order from the substation."""
    parent, parent_edge = np.full(N_BUS, -1, dtype=int), np.full(N_BUS, -1, dtype=int)
    edge_map = {_edge_key(int(u), int(v)): i for i, (u, v) in enumerate(edges)}
    order = [root]
    for p, c in nx.bfs_edges(_graph(edges), root):
        parent[c], parent_edge[c] = p, edge_map[_edge_key(p, c)]
        order.append(c)
    return parent, parent_edge, np.asarray(order, dtype=int)


def topology_descriptor(topology: Topology) -> dict[str, float]:
    """Depth of the tree (lines) and line parameters (ohm) used as attributes."""
    edges, r_ohm, x_ohm = topology_edges(topology)
    depths = list(nx.single_source_shortest_path_length(_graph(edges), 0).values())
    return {"depth_max": float(max(depths)), "depth_mean": float(np.mean(depths)), "r_sum": float(np.sum(r_ohm)),
            "x_sum": float(np.sum(x_ohm)), "z_max": float(np.max(np.hypot(r_ohm, x_ohm)))}
