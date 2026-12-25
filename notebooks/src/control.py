"""Power flow with voltage regulation, telemetry outages and attributes of the operating states.

The module contains a batched backward/forward sweep with an on-load tap changer (OLTC) at the
substation and step voltage regulators (LVR) on selected lines, the telemetry-outage model and
the attribute table used by the classifiers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .generator import common_scale, daily_factor
from .network import (BASE_KV, BASE_MVA, DATA, N_BUS, P_NOMINAL_KW, Topology, enumerate_topologies, orient_tree,
                      topology_descriptor, topology_edges)

V_MIN, V_MAX = 0.95, 1.05          # admissible voltage range, p.u.
OLTC_STEP = 0.0125                 # one OLTC position, p.u.
LVR_STEP, LVR_MAX = 0.00625, 0.10  # one LVR position and full boost, p.u.


@dataclass(frozen=True)
class Feeder:
    """Oriented radial network with per-unit branch impedances indexed by the child bus."""

    n_bus: int
    parent: np.ndarray
    order: np.ndarray
    z: np.ndarray
    s_base_kw: float

    @classmethod
    def build(cls, topology: Topology) -> "Feeder":
        edges, r_ohm, x_ohm = topology_edges(topology)
        parent, parent_edge, order = orient_tree(edges)
        z_base = (BASE_KV * 1e3) ** 2 / (BASE_MVA * 1e6)
        z = np.zeros(N_BUS, dtype=complex)
        for bus in order[1:]:
            z[bus] = (r_ohm[parent_edge[bus]] + 1j * x_ohm[parent_edge[bus]]) / z_base
        return cls(N_BUS, parent, order, z, BASE_MVA * 1e3)

    def regulated_buses(self, sites: list[tuple[int, int]]) -> list[int]:
        """Downstream buses of the lines that carry a regulator and are closed in this topology."""
        wanted = {frozenset(site) for site in sites}
        return [int(b) for b in self.order[1:] if frozenset((int(b), int(self.parent[b]))) in wanted]


def solve(feeder: Feeder, p_kw: np.ndarray, q_kvar: np.ndarray, v_source: np.ndarray,
          ratio: np.ndarray | None = None, max_iter: int = 200, tol: float = 1e-9):
    """Backward/forward sweep for many load states of one topology.

    ``ratio[:, b]`` is the regulator ratio on the line that feeds bus ``b``.
    Returns voltage magnitudes, a convergence flag and active losses in kW.
    """
    p_kw, q_kvar = np.atleast_2d(p_kw), np.atleast_2d(q_kvar)
    n = len(p_kw)
    ratio = np.ones((n, feeder.n_bus)) if ratio is None else ratio
    s = (p_kw + 1j * q_kvar) / feeder.s_base_kw
    v = np.repeat(np.asarray(v_source, dtype=complex)[:, None], feeder.n_bus, axis=1)
    converged = np.zeros(n, dtype=bool)
    line = np.zeros((n, feeder.n_bus), dtype=complex)
    for _ in range(max_iter):
        demand = np.conj(s / np.where(np.abs(v) < 0.05, 0.05, v))
        for bus in feeder.order[:0:-1]:
            line[:, bus] = demand[:, bus] * ratio[:, bus]
            demand[:, feeder.parent[bus]] += line[:, bus]
        new = np.empty_like(v)
        new[:, 0] = v_source
        for bus in feeder.order[1:]:
            new[:, bus] = (new[:, feeder.parent[bus]] - feeder.z[bus] * line[:, bus]) * ratio[:, bus]
        change = np.abs(new - v).max(axis=1)
        v = new
        converged = change < tol
        if converged.all():
            break
    loss = (np.abs(line) ** 2 * feeder.z.real[None, :]).sum(axis=1) * feeder.s_base_kw
    return np.abs(v), converged, loss


def linear_flow(feeder: Feeder, p_kw: np.ndarray, q_kvar: np.ndarray, v_source: np.ndarray):
    """Linear DistFlow voltages and loss estimate for many load states."""
    p, q = np.atleast_2d(p_kw) / feeder.s_base_kw, np.atleast_2d(q_kvar) / feeder.s_base_kw
    p, q = p.copy(), q.copy()
    for bus in feeder.order[:0:-1]:
        p[:, feeder.parent[bus]] += p[:, bus]
        q[:, feeder.parent[bus]] += q[:, bus]
    v2 = np.repeat(np.asarray(v_source, dtype=float)[:, None] ** 2, feeder.n_bus, axis=1)
    loss = np.zeros(len(p))
    for bus in feeder.order[1:]:
        up, z = feeder.parent[bus], feeder.z[bus]
        v2[:, bus] = np.maximum(v2[:, up] - 2 * (z.real * p[:, bus] + z.imag * q[:, bus]), 1e-6)
        loss += z.real * (p[:, bus] ** 2 + q[:, bus] ** 2) / np.maximum(v2[:, up], 1e-6)
    return np.sqrt(v2), loss * feeder.s_base_kw


def oltc_steps_to_top(v_source: np.ndarray) -> np.ndarray:
    """Number of OLTC positions left before the source voltage would exceed ``V_MAX``."""
    return np.floor((V_MAX - np.asarray(v_source)) / OLTC_STEP + 1e-9).astype(int)


def admissible(v: np.ndarray, converged: np.ndarray) -> np.ndarray:
    """All bus voltages are inside [V_MIN, V_MAX] and the power flow has a solution."""
    return converged & (v.min(axis=1) >= V_MIN) & (v.max(axis=1) <= V_MAX + 1e-6)


def level_from_voltage(v_now: np.ndarray, v_top: np.ndarray) -> np.ndarray:
    """0: no action; 1: the OLTC restores the lower limit; 2: the OLTC alone is not enough."""
    return np.where(v_now >= V_MIN, 0, np.where(v_top >= V_MIN, 1, 2))


def regulate(feeder: Feeder, p_kw: np.ndarray, q_kvar: np.ndarray, v_source: np.ndarray,
             level: np.ndarray, sites: list[tuple[int, int]]) -> dict[str, np.ndarray]:
    """Apply the chosen control level to the true loads and solve the resulting state.

    Level 1 moves the OLTC to its upper admissible position. Level 2 does the same and
    puts the regulators into operation; each regulator takes the highest position that
    keeps its own output at or below ``V_MAX``.
    """
    level = np.asarray(level)
    steps = np.where(level >= 1, oltc_steps_to_top(v_source), 0)
    source = np.asarray(v_source) + steps * OLTC_STEP
    ratio = np.ones((len(level), feeder.n_bus))
    buses = feeder.regulated_buses(sites)
    active = level == 2
    v, ok, loss = solve(feeder, p_kw, q_kvar, source, ratio)
    if buses and active.any():
        for _ in range(12):
            before = ratio.copy()
            for bus in buses:  # from the substation towards the feeder end
                inlet = np.maximum(v[:, bus] / ratio[:, bus], 0.3)
                pos = np.clip(np.floor((V_MAX / inlet - 1) / LVR_STEP + 1e-9), 0, round(LVR_MAX / LVR_STEP))
                ratio[:, bus] = np.where(active, 1 + pos * LVR_STEP, 1.0)
            v, ok, loss = solve(feeder, p_kw, q_kvar, source, ratio)
            if np.allclose(before, ratio):
                break
        # Discrete positions may alternate between two neighbours: step down where the limit is exceeded.
        for _ in range(12):
            high = np.zeros_like(ratio, dtype=bool)
            for bus in buses:
                high[:, bus] = active & (v[:, bus] > V_MAX + 1e-6) & (ratio[:, bus] > 1)
            if not high.any():
                break
            ratio = np.where(high, ratio - LVR_STEP, ratio)
            v, ok, loss = solve(feeder, p_kw, q_kvar, source, ratio)
    lvr_steps = np.rint((ratio - 1) / LVR_STEP).sum(axis=1).astype(int)
    unmet = (np.asarray(p_kw) * ((v < V_MIN) | (v > V_MAX + 1e-6))).sum(axis=1) / np.asarray(p_kw).sum(axis=1)
    return {"v": v, "ok": admissible(v, ok), "converged": ok, "loss_kw": loss, "oltc_steps": steps,
            "lvr_steps": lvr_steps, "unmet": np.where(ok, unmet, 1.0)}


def held_loads(p_scada: np.ndarray, q_scada: np.ndarray, p_true: np.ndarray, p_nominal: np.ndarray,
               scale: np.ndarray, hour: np.ndarray, outage_h: np.ndarray,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Loads still displayed by SCADA when the channel has been silent for ``outage_h`` hours.

    The displayed values belong to the hour ``hour - outage_h``. The feeder-wide factor follows
    the daily curve, and the bus-level deviation at that earlier hour is an independent draw
    from the load generator's distribution (log-normal, sigma = 0.10). With ``outage_h = 0``
    the current SCADA values are returned unchanged.
    """
    outage_h, hour = np.asarray(outage_h), np.asarray(hour)
    factor = daily_factor((hour - outage_h) % 24) / daily_factor(hour)
    now = np.divide(p_true, p_nominal * scale[:, None], out=np.ones_like(p_true), where=p_nominal > 0)
    earlier = rng.lognormal(mean=-0.005, sigma=0.10, size=p_true.shape)
    change = np.where(outage_h[:, None] > 0, factor[:, None] * earlier / now, 1.0)
    return p_scada * change, q_scada * change


FEATURES = [
    "total_p_kw", "total_q_kvar", "std_p_kw", "max_p_kw", "std_q_kvar",
    "slack_vm", "top_vm", "lin_vmin", "lin_vmin_top", "lin_loss_kw",
    "depth_max", "depth_mean", "r_sum", "x_sum", "z_max",
    "hour_sin", "hour_cos", "outage_h", "missing_rate", "mean_age",
]


def feature_table(feeders: dict[int, Feeder], descriptors: dict[int, dict[str, float]],
                  topology_id: np.ndarray, p: np.ndarray, q: np.ndarray, v_source: np.ndarray,
                  hour: np.ndarray, outage_h: np.ndarray, missing_rate: np.ndarray,
                  mean_age: np.ndarray) -> np.ndarray:
    """Feature matrix in the order of ``FEATURES``; everything is known when the decision is made."""
    top = v_source + oltc_steps_to_top(v_source) * OLTC_STEP
    now, up, loss = (np.zeros(len(p)) for _ in range(3))
    for tid in np.unique(topology_id):
        k = np.where(topology_id == tid)[0]
        v, loss[k] = linear_flow(feeders[tid], p[k], q[k], v_source[k])
        now[k] = v.min(axis=1)
        up[k] = linear_flow(feeders[tid], p[k], q[k], top[k])[0].min(axis=1)
    d = {key: np.array([descriptors[t][key] for t in topology_id])
         for key in ("depth_max", "depth_mean", "r_sum", "x_sum", "z_max")}
    columns = {
        "total_p_kw": p.sum(1), "total_q_kvar": q.sum(1), "std_p_kw": p[:, 1:].std(1),
        "max_p_kw": p.max(1), "std_q_kvar": q[:, 1:].std(1), "slack_vm": v_source, "top_vm": top,
        "lin_vmin": now, "lin_vmin_top": up, "lin_loss_kw": loss, **d,
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "outage_h": outage_h, "missing_rate": missing_rate, "mean_age": mean_age,
    }
    return np.column_stack([columns[name] for name in FEATURES]).astype(np.float64)


def rule_level(feeders: dict[int, Feeder], topology_id: np.ndarray, p: np.ndarray, q: np.ndarray,
               v_source: np.ndarray, method: str) -> np.ndarray:
    """Control level from a network calculation on the displayed loads ('linear' or 'ac')."""
    top = v_source + oltc_steps_to_top(v_source) * OLTC_STEP
    now, up = np.zeros(len(p)), np.zeros(len(p))
    for tid in np.unique(topology_id):
        k = np.where(topology_id == tid)[0]
        for target, source in ((now, v_source), (up, top)):
            if method == "linear":
                target[k] = linear_flow(feeders[tid], p[k], q[k], source[k])[0].min(axis=1)
            else:
                v, ok, _ = solve(feeders[tid], p[k], q[k], source[k])
                target[k] = np.where(ok, v.min(axis=1), 0.0)
    return level_from_voltage(now, up)


OUTAGES_H = (0, 1, 2, 3, 4, 6, 8)  # outage durations used for evaluation, hours


@dataclass
class Study:
    """States of the 33-bus feeder with everything needed by the notebooks."""

    meta: pd.DataFrame
    p_true: np.ndarray
    q_true: np.ndarray
    p_scada: np.ndarray
    q_scada: np.ndarray
    v_source: np.ndarray
    topology_id: np.ndarray
    hour: np.ndarray
    scale: np.ndarray
    level: np.ndarray
    role: np.ndarray
    feeders: dict[int, Feeder]
    descriptors: dict[int, dict[str, float]]
    seed: int

    def displayed(self, outage_h: int | np.ndarray, stream: int) -> tuple[np.ndarray, np.ndarray]:
        """Loads shown to the operator for all states; ``stream`` fixes the random draw."""
        outage = np.broadcast_to(np.asarray(outage_h), (len(self.meta),))
        return held_loads(self.p_scada, self.q_scada, self.p_true, P_NOMINAL_KW, self.scale,
                          self.hour, outage, np.random.default_rng([self.seed, stream]))

    def features(self, idx: np.ndarray, p: np.ndarray, q: np.ndarray, outage_h) -> np.ndarray:
        outage = np.broadcast_to(np.asarray(outage_h), (len(self.meta),))[idx]
        return feature_table(self.feeders, self.descriptors, self.topology_id[idx], p[idx], q[idx],
                             self.v_source[idx], self.hour[idx], outage,
                             self.meta["missing_rate"].to_numpy()[idx], self.meta["mean_age"].to_numpy()[idx])

    def rule(self, idx: np.ndarray, p: np.ndarray, q: np.ndarray, method: str) -> np.ndarray:
        return rule_level(self.feeders, self.topology_id[idx], p[idx], q[idx], self.v_source[idx], method)

    def apply(self, idx: np.ndarray, level: np.ndarray, sites: list[tuple[int, int]]) -> pd.DataFrame:
        """Outcome of the chosen levels for the true loads, one row per state."""
        out = pd.DataFrame(index=np.arange(len(idx)),
                           columns=["ok", "unmet", "oltc_steps", "lvr_steps"], dtype=float)
        for tid in np.unique(self.topology_id[idx]):
            k = np.where(self.topology_id[idx] == tid)[0]
            r = regulate(self.feeders[tid], self.p_true[idx[k]], self.q_true[idx[k]],
                         self.v_source[idx[k]], np.asarray(level)[k], sites)
            for name in out.columns:
                out.loc[k, name] = r[name].astype(float)
        return out


def load_states() -> pd.DataFrame:
    """Stored states with the role of their topology: train, tuning or test."""
    states = pd.read_csv(DATA / "processed" / "states.csv")
    topologies = pd.read_csv(DATA / "processed" / "topologies.csv").set_index("topology_id")
    return states.assign(role=states["topology_id"].map(topologies["role"]))


def load_study(seed: int) -> Study:
    """Read the states, the telemetry and the control levels derived in notebook 01."""
    meta = load_states()
    scada = np.load(DATA / "processed" / "telemetry.npz")
    levels = np.load(DATA / "processed" / "control_levels.npz")
    topologies = {t.topology_id: t for t in enumerate_topologies()}
    return Study(
        meta=meta, p_true=levels["p_true"], q_true=levels["q_true"], p_scada=scada["p_scada_kw"], q_scada=scada["q_scada_kvar"],
        v_source=meta["slack_vm"].to_numpy(), topology_id=meta["topology_id"].to_numpy(),
        hour=meta["hour"].to_numpy(), scale=common_scale(meta), level=levels["level"], role=meta["role"].to_numpy(),
        feeders={k: Feeder.build(t) for k, t in topologies.items()},
        descriptors={k: topology_descriptor(t) for k, t in topologies.items()}, seed=seed)
