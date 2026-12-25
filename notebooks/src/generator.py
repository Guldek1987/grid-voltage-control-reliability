"""Load generator that produced the 4,000 operating states of the data set."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .network import N_BUS, P_NOMINAL_KW, Q_NOMINAL_KVAR, enumerate_topologies

GENERATOR_SEED = 20260922


def daily_factor(hour: np.ndarray) -> np.ndarray:
    """Daily load factor with two harmonics."""
    hour = np.asarray(hour)
    return (0.80 + 0.18 * np.sin(2 * np.pi * (hour - 8) / 24)
            + 0.08 * np.sin(4 * np.pi * (hour - 7) / 24))


def common_scale(states: pd.DataFrame) -> np.ndarray:
    """Feeder-wide load factor of each state (day, season, weekend and global scale)."""
    seasonal = 0.96 + 0.12 * np.cos(2 * np.pi * (states["day"].to_numpy() - 20) / 365)
    weekend = np.where(states["weekday"].to_numpy() >= 5, 0.93, 1.0)
    return daily_factor(states["hour"].to_numpy()) * seasonal * weekend * states["global_scale"].to_numpy()


def _load_state(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """True bus loads (kW, kvar) of one state."""
    hour, day, weekday = int(rng.integers(0, 24)), int(rng.integers(1, 366)), int(rng.integers(0, 7))
    daily = 0.80 + 0.18 * np.sin(2 * np.pi * (hour - 8) / 24) + 0.08 * np.sin(4 * np.pi * (hour - 7) / 24)
    seasonal = 0.96 + 0.12 * np.cos(2 * np.pi * (day - 20) / 365)
    weekend = 0.93 if weekday >= 5 else 1.0
    global_scale = float(rng.uniform(0.72, 1.30))
    nodal = rng.lognormal(mean=-0.5 * 0.10**2, sigma=0.10, size=N_BUS)
    scale = np.clip(daily * seasonal * weekend * global_scale * nodal, 0.35, 1.65)
    p = P_NOMINAL_KW * scale
    q = Q_NOMINAL_KVAR * scale * rng.normal(1.0, 0.025, size=N_BUS)
    q[0] = 0.0
    return p, q


def _telemetry(p: np.ndarray, q: np.ndarray, rng: np.random.Generator, max_missing: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    """Noisy readings; a missing bus is NaN. The noise grows with the age of the reading (minutes)."""
    observed = rng.random(N_BUS) >= float(rng.uniform(0.0, max_missing))
    observed[0] = True
    age = np.clip(rng.exponential(scale=float(rng.uniform(0.1, 1.0)), size=N_BUS), 0.0, 4.0)
    noise = 0.005 + 0.012 * age
    p_read, q_read = p * (1.0 + rng.normal(0.0, noise)), q * (1.0 + rng.normal(0.0, noise))
    p_read[~observed], q_read[~observed] = np.nan, np.nan
    return p_read, q_read


def true_loads(states: pd.DataFrame) -> dict[str, np.ndarray]:
    """Replay the generator to obtain the true bus loads of the stored states."""
    rng, topologies = np.random.default_rng(GENERATOR_SEED), enumerate_topologies()
    rng.shuffle(np.arange(len(topologies)))  # the generator assigned the topology roles at this point
    p, q, v, topology = [], [], [], []
    for _ in range(len(states)):
        topology.append(topologies[int(rng.integers(0, len(topologies)))].topology_id)
        p_true, q_true = _load_state(rng)
        v.append(float(rng.uniform(0.975, 1.045)))
        _telemetry(p_true, q_true, rng)
        p.append(p_true), q.append(q_true)
    if not np.array_equal(topology, states["topology_id"]):
        raise ValueError("the generator does not reproduce the stored states; install the NumPy version of requirements.txt")
    return {"p": np.array(p), "q": np.array(q), "v_source": np.array(v), "topology_id": np.array(topology)}
