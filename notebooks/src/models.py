"""Classifiers, daily load profile, evaluation protocol and metrics."""
from __future__ import annotations

import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import control as ct
from .gcn import fit_graph_model, graph_inputs

# The MLP is trained for a fixed budget of 120 epochs, so the optimiser's "not converged" notice is expected.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

OUTAGE_RANGE = (1, 2, 3, 4, 6, 8)  # durations over which the primary metric is averaged


def score(y: np.ndarray, u: np.ndarray) -> dict[str, float]:
    """Quality of the chosen level: macro-F1, accuracy, weighted kappa and direction of errors."""
    return {"macro_f1": f1_score(y, u, labels=[0, 1, 2], average="macro", zero_division=0),
            "accuracy": accuracy_score(y, u), "kappa_w": cohen_kappa_score(y, u, weights="quadratic", labels=[0, 1, 2]),
            "under": float(np.mean(u < y)), "over": float(np.mean(u > y))}


# ---- Typical daily profile -------------------------------------------------------------------
def _harmonics(hour: np.ndarray) -> np.ndarray:
    w = 2 * np.pi * np.asarray(hour, dtype=float) / 24
    return np.column_stack([np.ones_like(w), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])


def fit_daily_profile(study: ct.Study) -> np.ndarray:
    """Two-harmonic daily curve of the total SCADA load, least squares on training states only."""
    k = study.role == "train"
    coef, *_ = np.linalg.lstsq(_harmonics(study.hour[k]), study.p_scada[k].sum(1), rcond=None)
    return coef


def profile_ratio(coef: np.ndarray, hour: np.ndarray, outage_h) -> np.ndarray:
    """Expected ratio of the present load to the load ``outage_h`` hours ago."""
    return (_harmonics(hour) @ coef) / (_harmonics((np.asarray(hour) - outage_h) % 24) @ coef)


# ---- Tabular models --------------------------------------------------------------------------
def make_model(name: str, params: dict, seed: int):
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **params))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=4, **params)
    if name == "LightGBM":
        return LGBMClassifier(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=seed, n_jobs=4, verbose=-1, **params)
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPClassifier(early_stopping=False, max_iter=120, batch_size=128,
                                                             random_state=seed, **params))
    raise KeyError(name)


# ---- Common protocol -------------------------------------------------------------------------
class Evaluation:
    """Inputs of one role for every outage duration; all methods receive the same displayed loads."""

    def __init__(self, study: ct.Study, role: str, outages=ct.OUTAGES_H):
        self.study, self.idx, self.outages = study, np.where(study.role == role)[0], outages
        self.y = study.level[self.idx]
        self.topology = study.topology_id[self.idx]
        self.loads = {r: study.displayed(int(r), stream=int(r)) for r in outages}
        self.x = {r: study.features(self.idx, *self.loads[r], r) for r in outages}
        self._graph: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def inputs(self, name: str, r: int):
        if name != "GCN":
            return self.x[r]
        if r not in self._graph:
            p, q = self.loads[r]
            self._graph[r] = graph_inputs(self.study, self.idx, p[self.idx], q[self.idx], np.full(len(self.idx), r))
        return self._graph[r]

    def predict(self, name: str, model) -> dict[int, np.ndarray]:
        return {r: np.asarray(model.predict(self.inputs(name, r))) for r in self.outages}

    def rule(self, method: str, profile: np.ndarray | None = None) -> dict[int, np.ndarray]:
        out = {}
        for r in self.outages:
            p, q = self.loads[r]
            k = 1.0 if profile is None else profile_ratio(profile, self.study.hour, r)[:, None]
            out[r] = self.study.rule(self.idx, p * k, q * k, method)
        return out

    def mean_f1(self, prediction: dict[int, np.ndarray]) -> float:
        return float(np.mean([score(self.y, prediction[r])["macro_f1"] for r in OUTAGE_RANGE]))


def _fit(name: str, params: dict, seed: int, train_x, train_y):
    start = time.perf_counter()
    model = make_model(name, params, seed).fit(train_x, train_y)
    return model, time.perf_counter() - start


def _fit_all(jobs: list[tuple], name: str) -> list[tuple]:
    """GCN fits run four at a time in separate processes; the other models use their own threads."""
    if name == "GCN":
        return Parallel(n_jobs=4)(delayed(fit_graph_model)(*job[1:]) for job in jobs)
    return [_fit(*job) for job in jobs]


def tune(name: str, grid: list[dict], train_x, train_y, evaluation: Evaluation, seed: int) -> list[dict]:
    """Fit every configuration once and return its tuning score and training time."""
    fitted = _fit_all([(name, params, seed, train_x, train_y) for params in grid], name)
    return [{"model": name, "params": params, "mean_f1": evaluation.mean_f1(evaluation.predict(name, model)), "fit_s": seconds}
            for params, (model, seconds) in zip(grid, fitted)]


def fit_seeds(name: str, params: dict, train_x, train_y, evaluation: Evaluation, seeds) -> tuple[list, np.ndarray, float]:
    """Refit the chosen configuration with several seeds; predictions have shape (seed, outage, state)."""
    pairs = _fit_all([(name, params, seed, train_x, train_y) for seed in seeds], name)
    out = []
    for model, _ in pairs:
        prediction = evaluation.predict(name, model)
        out.append([prediction[r] for r in evaluation.outages])
    return [model for model, _ in pairs], np.array(out, dtype=np.int8), float(np.mean([seconds for _, seconds in pairs]))


def as_array(prediction: dict[int, np.ndarray], outages=ct.OUTAGES_H) -> np.ndarray:
    """Deterministic rule in the same (seed, outage, state) layout."""
    return np.array([[prediction[r] for r in outages]], dtype=np.int8)


def by_outage(y: np.ndarray, u: np.ndarray, metric: str) -> np.ndarray:
    """Metric for every outage duration, averaged over seeds."""
    return np.array([[score(y, u[s, i])[metric] for i in range(u.shape[1])] for s in range(len(u))]).mean(0)


def interval(values: np.ndarray, outages=ct.OUTAGES_H) -> np.ndarray:
    """Mean over the outage durations of the primary metric (1-8 h) along the last axis."""
    return np.asarray(values)[..., [outages.index(r) for r in OUTAGE_RANGE]].mean(-1)


# ---- Topology-level resampling ---------------------------------------------------------------
def confusion_by_topology(y: np.ndarray, u: np.ndarray, topology: np.ndarray) -> np.ndarray:
    """Counts with shape (topology, seed, outage, true level, chosen level)."""
    ids = np.unique(topology)
    out = np.zeros((len(ids), *u.shape[:2], 3, 3))
    for a, tid in enumerate(ids):
        for i in range(3):
            for j in range(3):
                out[a, :, :, i, j] = ((topology == tid) & (y == i) & (u == j)).sum(-1)
    return out


def macro_f1(counts: np.ndarray) -> np.ndarray:
    """Macro-F1 from count matrices in the last two axes."""
    hit = np.einsum("...ii->...i", counts)
    return (2 * hit / np.maximum(counts.sum(-1) + counts.sum(-2), 1)).mean(-1)


def resample_weights(n_groups: int, draws: int, seed: int) -> np.ndarray:
    """How many times each topology is drawn in every bootstrap sample."""
    return np.random.default_rng([seed, 555]).multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=draws).astype(float)
