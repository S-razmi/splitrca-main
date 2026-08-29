#!/usr/bin/env python3
"""
Coordinator Scaling Experiment for splitrca.

Empirically validates the computational complexity table across four methods:

  splitrca      — N per-node xLSTM forward passes per timestep   O(N·K)      streaming
  baro        — BOCPD + robust z-score on [T×N] raw data       O(T·N²)     batch
  pagerank    — per-timestep corrcoef[N×(W·F)] + PageRank      O(N²·W)     streaming
  pc_pagerank — PC causal discovery + PageRank on [T×N] data   O(N²·T·2ᵏ) batch

Data is synthesised by replicating the 68 RE2 service signatures with additive
Gaussian noise and resampled at 15-second intervals (T=60 by default).

Usage — single task (SLURM array leaf):
    python coordinator_scaling_experiment.py --algorithm baro --N 272 --repeat 3

Aggregation after all tasks finish:
    python coordinator_scaling_experiment.py --aggregate --out_dir outputs/coordinator_scaling
"""

import os
import sys
import json
import time
import signal
import warnings
import argparse
import resource
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as _F

# ---------------------------------------------------------------------------
# Project root on path (for model.models)
# ---------------------------------------------------------------------------
_REPO = Path(__file__).parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "RCAEval"))

from model.models import NodeXLSTMModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_N = 68
N_FEATURES = 30  # synthetic features per node
HIDDEN_DIM = 64
WINDOW_SIZE = 10
INPUT_FREQ_S = 15  # seconds per timestep  (15s resampling)
TIMESTEPS = 60  # 15-minute scenario at 15s → 60 steps
N_FAULT_SCENARIOS = 5
NOISE_STD = 0.05
PAGERANK_ALPHA = 0.85
CORR_THRESHOLD = 0.5
WARMUP_STEPS = 5
SCENARIO_TIMEOUT_S = 3600  # 1 h hard ceiling per scenario

N_VALUES = [68, 136, 272, 544, 1088, 2176]
ALGORITHMS = ["splitrca", "baro", "pagerank", "pc_pagerank"]


# ===========================================================================
# 1.  Timeout helper (POSIX SIGALRM)
# ===========================================================================


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _Timeout()


class _TimeLimit:
    """Context manager: raises _Timeout after `seconds` wall-clock seconds."""

    def __init__(self, seconds: int):
        self._s = int(max(1, seconds))

    def __enter__(self):
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(self._s)
        return self

    def __exit__(self, exc_type, *_):
        signal.alarm(0)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        return False  # do not suppress exceptions


# ===========================================================================
# 2.  Data synthesis
# ===========================================================================


def _load_base_signatures(data_group: str, processed_dir: str) -> Optional[np.ndarray]:
    """Try to load one real fault-scenario sequence as a float32 [N, T, F] array."""
    from utils.h5_io import load_sequence_h5

    root = Path(processed_dir)
    candidates = list(root.glob(f"**/{data_group}/**/*.h5"))
    if not candidates:
        return None
    try:
        seq = load_sequence_h5(candidates[0])
        frames = [
            s["x"].numpy() if isinstance(s["x"], torch.Tensor) else np.array(s["x"])
            for s in seq
        ]
        arr = np.stack(frames, axis=1).astype(np.float32)  # [N, T, F]
        return arr
    except Exception:
        return None


def synthesize_population(
    base_N: int,
    target_N: int,
    T: int,
    F: int,
    base_data: Optional[np.ndarray] = None,
    seed: int = 42,
    noise_std: float = NOISE_STD,
) -> np.ndarray:
    """Return float32 [target_N, T, F].

    Nodes beyond base_N are replicated from a random template node with additive
    Gaussian noise.  Node 0 gets a 3σ fault signature in the second half.
    """
    rng = np.random.default_rng(seed)

    if base_data is not None:
        N0, T0, F0 = base_data.shape
        T_use, F_use = min(T, T0), min(F, F0)
        template = base_data[:N0, :T_use, :F_use].copy()
        if T_use < T:
            pad = rng.standard_normal((N0, T - T_use, F_use)).astype(np.float32) * 0.01
            template = np.concatenate([template, pad], axis=1)
        if F_use < F:
            pad = rng.standard_normal((N0, T, F - F_use)).astype(np.float32) * 0.01
            template = np.concatenate([template, pad], axis=2)
    else:
        inc = rng.standard_normal((base_N, T, F)).astype(np.float32) * 0.1
        template = np.cumsum(inc, axis=1)
        mu = template.mean(axis=1, keepdims=True)
        std = template.std(axis=1, keepdims=True) + 1e-8
        template = (template - mu) / std

    data = np.zeros((target_N, T, F), dtype=np.float32)
    data[:base_N] = template[:base_N]
    for i in range(base_N, target_N):
        src = i % base_N
        data[i] = (
            template[src] + rng.standard_normal((T, F)).astype(np.float32) * noise_std
        )

    # Inject fault: node 0, second half
    data[0, T // 2 :, :3] += 3.0
    return data


def _make_scenario_df(
    data: np.ndarray, input_freq_s: int = INPUT_FREQ_S
) -> pd.DataFrame:
    """Convert [N, T, F] → pandas DataFrame [T, N+1] with 'time' column.

    Each column is the mean feature value for one node (one representative time
    series per node, matching what BARO / pc_pagerank expect).
    """
    N, T, _ = data.shape
    node_means = data.mean(axis=2).T  # [T, N]
    col_names = [f"svc_{i:04d}" for i in range(N)]
    df = pd.DataFrame(node_means.astype(np.float64), columns=col_names)
    df.insert(0, "time", np.arange(T, dtype=np.float64) * input_freq_s)
    return df


# ===========================================================================
# 3.  Timing / memory helpers
# ===========================================================================


class _Timer:
    def __enter__(self):
        self._w0 = time.perf_counter()
        self._c0 = time.process_time()
        return self

    def __exit__(self, *_):
        self.wall = time.perf_counter() - self._w0
        self.cpu = time.process_time() - self._c0


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _model_bytes(m: torch.nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in m.parameters())


# ===========================================================================
# 4.  splitrca: coordinator timing (per-timestep, streaming)
# ===========================================================================


def _build_models(N: int, F: int, hidden_dim: int, device: str) -> List[NodeXLSTMModel]:
    return [
        NodeXLSTMModel(num_features=F, hidden_dim=hidden_dim).to(device).eval()
        for _ in range(N)
    ]


def _seq_to_tensors(window: np.ndarray, device: str) -> List[torch.Tensor]:
    """window [W, F] → list of W tensors each [F]."""
    return [
        torch.tensor(window[t], dtype=torch.float32, device=device)
        for t in range(window.shape[0])
    ]


def measure_splitrca_training(
    N: int,
    data: np.ndarray,
    hidden_dim: int,
    device: str,
    n_windows: int = 10,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    """Train N independent xLSTM models for 1 epoch. Returns per-node timing."""
    torch.manual_seed(seed)
    T, n_feat = data.shape[1], data.shape[2]
    W = WINDOW_SIZE
    max_start = T - W - 1

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(1, max_start), size=n_windows).tolist()

    rss_before = _rss_mb()
    node_times, node_losses = [], []

    # Warm up GPU with one throwaway forward+backward before timing
    _warmup = (
        NodeXLSTMModel(num_features=n_feat, hidden_dim=hidden_dim).to(device).train()
    )
    _wopt = torch.optim.Adam(_warmup.parameters(), lr=lr)
    _win = _seq_to_tensors(data[0, :W], device)
    _tgt = torch.tensor(data[0, W], dtype=torch.float32, device=device)
    _F.mse_loss(_warmup(_win), _tgt).backward()
    _wopt.step()
    del _warmup, _wopt, _win, _tgt

    for idx in range(N):
        # One model + optimizer per node — realistic memory footprint
        m = (
            NodeXLSTMModel(num_features=n_feat, hidden_dim=hidden_dim)
            .to(device)
            .train()
        )
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        node_data = data[idx]  # [T, F]
        with _Timer() as t:
            bl = 0.0
            for s in starts:
                win = _seq_to_tensors(node_data[s : s + W], device)
                tgt = torch.tensor(node_data[s + W], dtype=torch.float32, device=device)
                opt.zero_grad()
                loss = _F.mse_loss(m(win), tgt)
                loss.backward()
                opt.step()
                bl += loss.item()
        node_times.append(t.wall)
        node_losses.append(bl / len(starts))
        del m, opt

    return {
        "total_training_time_s": float(np.sum(node_times)),
        "training_time_per_node_mean_s": float(np.mean(node_times)),
        "training_time_per_node_std_s": float(np.std(node_times)),
        "training_time_per_node_min_s": float(np.min(node_times)),
        "training_time_per_node_max_s": float(np.max(node_times)),
        "training_time_per_window_mean_s": float(np.mean(node_times) / n_windows),
        "training_loss_mean": float(np.mean(node_losses)),
        "n_windows": n_windows,
        "memory_rss_delta_mb": float(_rss_mb() - rss_before),
    }


def measure_splitrca_coordinator(
    N: int,
    data: np.ndarray,
    hidden_dim: int,
    device: str,
    seed: int = 42,
) -> Dict:
    """Per-timestep coordinator: run all N models, collect [N, F] losses."""
    torch.manual_seed(seed)
    T, n_feat = data.shape[1], data.shape[2]
    W = WINDOW_SIZE

    models = _build_models(N, n_feat, hidden_dim, device)

    step_wall, step_cpu, per_node = [], [], []
    rss_before = _rss_mb()
    tracemalloc.start()

    with torch.no_grad():
        for s in range(T - W):
            w_np = data[:, s : s + W, :]
            t_np = data[:, s + W, :]
            node_t = []
            t0w, t0c = time.perf_counter(), time.process_time()
            for ni in range(N):
                nt0 = time.perf_counter()
                win = _seq_to_tensors(w_np[ni], device)
                tgt = torch.tensor(t_np[ni], dtype=torch.float32, device=device)
                _ = _F.mse_loss(models[ni](win), tgt, reduction="none")
                node_t.append(time.perf_counter() - nt0)
            t1w, t1c = time.perf_counter(), time.process_time()
            if s >= WARMUP_STEPS:
                step_wall.append(t1w - t0w)
                step_cpu.append(t1c - t0c)
                per_node.append(node_t)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    flat_node = [t for step in per_node for t in step]
    pbytes = _model_bytes(models[0])
    n_rounds = 5

    return {
        "timed_as": "per_timestep",
        "coordinator_wall_time_per_step_s_mean": float(np.mean(step_wall)),
        "coordinator_wall_time_per_step_s_std": float(np.std(step_wall)),
        "coordinator_wall_time_per_step_s_median": float(np.median(step_wall)),
        "coordinator_wall_time_per_step_s_p95": float(np.percentile(step_wall, 95)),
        "coordinator_cpu_time_per_step_s_mean": float(np.mean(step_cpu)),
        "coordinator_total_wall_time_s": float(np.sum(step_wall)),
        "coordinator_throughput_steps_per_s": 1.0 / max(np.mean(step_wall), 1e-9),
        "per_node_inference_time_mean_s": float(np.mean(flat_node)),
        "per_node_inference_time_std_s": float(np.std(flat_node)),
        "per_node_inference_time_min_s": float(np.min(flat_node)),
        "per_node_inference_time_max_s": float(np.max(flat_node)),
        "model_params_per_node": int(_count_params(models[0])),
        "model_bytes_per_node": int(pbytes),
        "model_bytes_all_nodes": int(pbytes * N),
        "communication_bytes_per_node_per_round": int(pbytes * 2),
        "communication_bytes_total_per_round": int(pbytes * N * 2),
        "communication_bytes_total_5_rounds": int(pbytes * N * 2 * n_rounds),
        "memory_peak_tracemalloc_mb": float(peak_bytes / 1048576),
        "memory_rss_delta_mb": float(_rss_mb() - rss_before),
        "memory_rss_after_mb": float(_rss_mb()),
        "n_steps_timed": len(step_wall),
        "timed_out": False,
    }


# ===========================================================================
# 5.  BARO: real BOCPD + RobustScaler on raw [T×N] data (batch per scenario)
# ===========================================================================


def measure_baro_coordinator(
    N: int,
    data: np.ndarray,
    seed: int = 42,
    input_freq_s: int = INPUT_FREQ_S,
    timeout_s: int = SCENARIO_TIMEOUT_S,
) -> Dict:
    """Run the BARO algorithm (BOCPD + robust z-score ranking) on raw [T×N] data.

    Implements the core BARO computation directly to avoid pipeline fragility:
      1. BOCPD: Bayesian online changepoint detection on [T, N] series  O(T·N²)
      2. Normal/anomalous split at detected changepoint
      3. RobustScaler z-scores per node column                          O(T·N)

    BOCPD's MultivariateT precision matrix is N×N updated each timestep → O(T·N²).
    """
    from sklearn.preprocessing import RobustScaler
    from rca_eval.e2e.baro import bocpd as _bocpd

    warnings.filterwarnings("ignore")

    T = data.shape[1]

    scenario_wall, scenario_cpu = [], []
    rss_before = _rss_mb()
    timed_out = False

    try:
        with _TimeLimit(timeout_s):
            tracemalloc.start()
            for scenario in range(N_FAULT_SCENARIOS):
                sc_seed = seed + scenario * 1000
                sc_data = synthesize_population(
                    BASE_N, N, T, N_FEATURES, seed=sc_seed, noise_std=NOISE_STD
                )
                df = _make_scenario_df(sc_data, input_freq_s)  # [T, N+1] with 'time'
                data_cols = [c for c in df.columns if c != "time"]

                t0w, t0c = time.perf_counter(), time.process_time()

                # --- Step 1: BOCPD (the O(T·N²) bottleneck) ---
                try:
                    detected = _bocpd(df)
                except Exception:
                    detected = []
                # Clamp changepoint to a valid split (1 .. T-1)
                split = detected[0] if detected and 0 < detected[0] < T else T // 2

                # --- Step 2: normal / anomalous split ---
                normal = df[data_cols].iloc[:split]
                anomal = df[data_cols].iloc[split:]

                # --- Step 3: RobustScaler z-scores per node (O(T·N)) ---
                ranks = []
                for col in data_cols:
                    a = normal[col].values
                    b = anomal[col].values
                    if len(a) == 0 or len(b) == 0 or a.std() == 0:
                        ranks.append((col, 0.0))
                        continue
                    scaler = RobustScaler().fit(a.reshape(-1, 1))
                    zs = scaler.transform(b.reshape(-1, 1))[:, 0]
                    ranks.append((col, float(zs.max()) if len(zs) else 0.0))
                _ = sorted(ranks, key=lambda x: x[1], reverse=True)

                t1w, t1c = time.perf_counter(), time.process_time()
                scenario_wall.append(t1w - t0w)
                scenario_cpu.append(t1c - t0c)

            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

    except _Timeout:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        timed_out = True
        peak_bytes = 0

    if not scenario_wall:
        scenario_wall = [float("nan")]
        scenario_cpu = [float("nan")]

    mean_wall = float(np.nanmean(scenario_wall))
    mean_cpu = float(np.nanmean(scenario_cpu))

    return {
        "timed_as": "per_scenario",
        "coordinator_wall_time_per_scenario_s_mean": mean_wall,
        "coordinator_wall_time_per_scenario_s_std": float(np.nanstd(scenario_wall)),
        "coordinator_wall_time_per_step_s_mean": mean_wall / T,
        "coordinator_wall_time_per_step_s_std": float(np.nanstd(scenario_wall)) / T,
        "coordinator_wall_time_per_step_s_median": float(np.nanmedian(scenario_wall))
        / T,
        "coordinator_wall_time_per_step_s_p95": float(
            np.nanpercentile(scenario_wall, 95)
        )
        / T,
        "coordinator_cpu_time_per_step_s_mean": mean_cpu / T,
        "coordinator_total_wall_time_s": float(np.nansum(scenario_wall)),
        "coordinator_throughput_steps_per_s": T / max(mean_wall, 1e-9),
        "memory_peak_tracemalloc_mb": float(peak_bytes / 1048576),
        "memory_rss_delta_mb": float(_rss_mb() - rss_before),
        "memory_rss_after_mb": float(_rss_mb()),
        "n_scenarios_timed": len(scenario_wall),
        "timed_out": timed_out,
    }


# ===========================================================================
# 6.  PageRank coordinator: per-timestep corrcoef[N×(W·F)] + PageRank
# ===========================================================================


def _numpy_pagerank(
    adj: np.ndarray,
    personalization: np.ndarray,
    alpha: float = PAGERANK_ALPHA,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    N = adj.shape[0]
    row = adj.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    P = adj / row
    p = personalization / (personalization.sum() + 1e-12)
    r = p.copy()
    for _ in range(max_iter):
        r_new = alpha * (P.T @ r) + (1.0 - alpha) * p
        if np.abs(r_new - r).max() < tol:
            break
        r = r_new
    return r


def measure_pagerank_coordinator(
    N: int,
    data: np.ndarray,
    seed: int = 42,
) -> Dict:
    """Per-timestep coordinator:
    1. Pearson corrcoef on [N, W·F] window  (O(N²·W·F))
    2. Threshold → adjacency
    3. Personalised PageRank                (O(N²·iter))
    """
    T, _nf = data.shape[1], data.shape[2]
    W = WINDOW_SIZE

    step_wall, step_cpu, edge_counts = [], [], []
    rss_before = _rss_mb()
    tracemalloc.start()

    for s in range(T - W):
        win = data[:, s : s + W, :]
        X = win.reshape(N, -1).astype(np.float64)
        node_loss = np.mean((win[:, -1, :] - win[:, -2, :]) ** 2, axis=1)

        t0w, t0c = time.perf_counter(), time.process_time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr = np.corrcoef(X)
        adj = (np.abs(corr) > CORR_THRESHOLD).astype(np.float64)
        np.fill_diagonal(adj, 0)
        n_edges = int(adj.sum())
        _pr = _numpy_pagerank(adj, node_loss)
        _ = np.argsort(_pr)[::-1]
        t1w, t1c = time.perf_counter(), time.process_time()

        if s >= WARMUP_STEPS:
            step_wall.append(t1w - t0w)
            step_cpu.append(t1c - t0c)
            edge_counts.append(n_edges)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "timed_as": "per_timestep",
        "coordinator_wall_time_per_step_s_mean": float(np.mean(step_wall)),
        "coordinator_wall_time_per_step_s_std": float(np.std(step_wall)),
        "coordinator_wall_time_per_step_s_median": float(np.median(step_wall)),
        "coordinator_wall_time_per_step_s_p95": float(np.percentile(step_wall, 95)),
        "coordinator_cpu_time_per_step_s_mean": float(np.mean(step_cpu)),
        "coordinator_total_wall_time_s": float(np.sum(step_wall)),
        "coordinator_throughput_steps_per_s": 1.0 / max(np.mean(step_wall), 1e-9),
        "graph_edges_mean": float(np.mean(edge_counts)),
        "graph_edges_std": float(np.std(edge_counts)),
        "graph_density": float(np.mean(edge_counts) / max(1, N * (N - 1))),
        "memory_peak_tracemalloc_mb": float(peak_bytes / 1048576),
        "memory_rss_delta_mb": float(_rss_mb() - rss_before),
        "memory_rss_after_mb": float(_rss_mb()),
        "n_steps_timed": len(step_wall),
        "timed_out": False,
    }


# ===========================================================================
# 7.  pc_pagerank: PC causal discovery + PageRank (batch per scenario)
# ===========================================================================


def measure_pc_pagerank_coordinator(
    N: int,
    data: np.ndarray,
    seed: int = 42,
    input_freq_s: int = INPUT_FREQ_S,
    timeout_s: int = SCENARIO_TIMEOUT_S,
) -> Dict:
    """Run pc_pagerank (PC algorithm + sknetwork PageRank) on raw [T×N] data.

    PC constraint-based causal discovery: O(N² · T · 2^k) where k is the max
    conditioning set used.  Measured per complete scenario.
    """
    from causallearn.search.ConstraintBased.PC import pc as _pc
    from sknetwork.ranking import PageRank as _SkPR
    import networkx as nx

    warnings.filterwarnings("ignore")

    T = data.shape[1]
    scenario_wall, scenario_cpu = [], []
    rss_before = _rss_mb()
    timed_out = False

    try:
        with _TimeLimit(timeout_s):
            tracemalloc.start()
            for scenario in range(N_FAULT_SCENARIOS):
                sc_seed = seed + scenario * 1000
                sc_data = synthesize_population(
                    BASE_N, N, T, N_FEATURES, seed=sc_seed, noise_std=NOISE_STD
                )
                # [T, N] float64 matrix (drop 'time', no preprocessing needed)
                X = sc_data.mean(axis=2).T.astype(np.float64)  # [T, N]

                t0w, t0c = time.perf_counter(), time.process_time()

                # --- PC skeleton ---
                cg = _pc(X, show_progress=False)
                adj_raw = cg.G.graph  # [N, N] int with -1/0/1 edge codes

                # Build directed graph
                G = nx.DiGraph()
                for i in range(N):
                    for j in range(N):
                        if adj_raw[i, j] == -1:
                            G.add_edge(i, j)
                        elif adj_raw[i, j] == 1:
                            G.add_edge(j, i)
                nodes = sorted(G.nodes()) if G.nodes() else list(range(N))
                adj_np = nx.to_numpy_array(G, nodelist=nodes)

                # --- PageRank ---
                from scipy.sparse import csr_matrix

                pr = _SkPR()
                pr.fit(csr_matrix(adj_np.T))
                _ = pr.scores_

                t1w, t1c = time.perf_counter(), time.process_time()

                scenario_wall.append(t1w - t0w)
                scenario_cpu.append(t1c - t0c)

            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

    except _Timeout:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        timed_out = True
        peak_bytes = 0

    if not scenario_wall:
        scenario_wall = [float("nan")]
        scenario_cpu = [float("nan")]

    mean_wall = float(np.nanmean(scenario_wall))
    mean_cpu = float(np.nanmean(scenario_cpu))

    return {
        "timed_as": "per_scenario",
        "coordinator_wall_time_per_scenario_s_mean": mean_wall,
        "coordinator_wall_time_per_scenario_s_std": float(np.nanstd(scenario_wall)),
        "coordinator_wall_time_per_step_s_mean": mean_wall / T,
        "coordinator_wall_time_per_step_s_std": float(np.nanstd(scenario_wall)) / T,
        "coordinator_wall_time_per_step_s_median": float(np.nanmedian(scenario_wall))
        / T,
        "coordinator_wall_time_per_step_s_p95": float(
            np.nanpercentile(scenario_wall, 95)
        )
        / T,
        "coordinator_cpu_time_per_step_s_mean": mean_cpu / T,
        "coordinator_total_wall_time_s": float(np.nansum(scenario_wall)),
        "coordinator_throughput_steps_per_s": T / max(mean_wall, 1e-9),
        "memory_peak_tracemalloc_mb": float(peak_bytes / 1048576),
        "memory_rss_delta_mb": float(_rss_mb() - rss_before),
        "memory_rss_after_mb": float(_rss_mb()),
        "n_scenarios_timed": len(scenario_wall),
        "timed_out": timed_out,
    }


# ===========================================================================
# 8.  Single task runner
# ===========================================================================


def run_single(args) -> Dict:
    print(
        f"[{args.algorithm.upper()}] N={args.N} repeat={args.repeat} seed={args.seed}",
        flush=True,
    )

    base_data = _load_base_signatures(args.data_group, args.processed_dir)
    print(
        f"  Template: {'real ' + str(base_data.shape) if base_data is not None else 'synthetic'}",
        flush=True,
    )

    # Synthesise the scenario data once (same for all scenario repetitions
    # inside each measurement function which re-synthesise with per-scenario seeds)
    data = synthesize_population(
        base_N=BASE_N,
        target_N=args.N,
        T=args.n_timesteps,
        F=N_FEATURES,
        base_data=base_data,
        seed=args.seed,
        noise_std=NOISE_STD,
    )

    # ---- Dispatch ----
    algo = args.algorithm
    all_results = []

    for scenario in range(args.n_scenarios):
        sc_seed = args.seed + scenario * 1000
        sc_data = synthesize_population(
            BASE_N,
            args.N,
            args.n_timesteps,
            N_FEATURES,
            base_data=base_data,
            seed=sc_seed,
            noise_std=NOISE_STD,
        )

        if algo == "splitrca":
            res = measure_splitrca_coordinator(
                N=args.N,
                data=sc_data,
                hidden_dim=args.hidden_dim,
                device=args.device,
                seed=sc_seed,
            )
        elif algo == "baro":
            res = measure_baro_coordinator(
                N=args.N,
                data=sc_data,
                seed=sc_seed,
                input_freq_s=INPUT_FREQ_S,
                timeout_s=args.timeout_s,
            )
        elif algo == "pagerank":
            res = measure_pagerank_coordinator(
                N=args.N,
                data=sc_data,
                seed=sc_seed,
            )
        elif algo == "pc_pagerank":
            res = measure_pc_pagerank_coordinator(
                N=args.N,
                data=sc_data,
                seed=sc_seed,
                input_freq_s=INPUT_FREQ_S,
                timeout_s=args.timeout_s,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo}")

        all_results.append(res)
        t_ms = res["coordinator_wall_time_per_step_s_mean"] * 1000
        to = " [TIMEOUT]" if res.get("timed_out") else ""
        print(
            f"  scenario {scenario+1}/{args.n_scenarios}: " f"{t_ms:.4f} ms/step{to}",
            flush=True,
        )

        if res.get("timed_out"):
            break  # no point running more scenarios if timed out

    # Aggregate across scenarios (mean of numeric keys)
    agg = {}
    for key in all_results[0]:
        vals = [
            r[key]
            for r in all_results
            if isinstance(r.get(key), (int, float))
            and not (isinstance(r.get(key), float) and np.isnan(r[key]))
        ]
        if vals:
            agg[key] = float(np.mean(vals))
            agg[key + "_sem"] = float(np.std(vals) / max(1, len(vals) ** 0.5))

    # Preserve non-numeric metadata from last result
    for key in ("timed_as", "timed_out"):
        if key in all_results[-1]:
            agg[key] = all_results[-1][key]

    # Optional: training time (splitrca only)
    training = None
    if algo == "splitrca" and args.measure_training:
        print("  Measuring training time …", flush=True)
        training = measure_splitrca_training(
            N=args.N,
            data=data,
            hidden_dim=args.hidden_dim,
            device=args.device,
            n_windows=args.n_training_windows,
            seed=args.seed,
        )

    return {
        "algorithm": algo,
        "N": args.N,
        "repeat": args.repeat,
        "seed": args.seed,
        "n_scenarios": args.n_scenarios,
        "n_timesteps": args.n_timesteps,
        "input_freq_s": INPUT_FREQ_S,
        "window_size": WINDOW_SIZE,
        "hidden_dim": args.hidden_dim,
        "features_per_node": N_FEATURES,
        "device": args.device,
        "data_group": args.data_group,
        "coordinator": agg,
        "training": training,
        "complexity": {
            "N": args.N,
            "F": N_FEATURES,
            "H": args.hidden_dim,
            "W": WINDOW_SIZE,
            "T": args.n_timesteps,
            "N2": args.N**2,
        },
    }


# ===========================================================================
# 9.  Aggregation, reporting, and plots
# ===========================================================================


def aggregate_and_report(out_dir: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    results_dir = Path(out_dir)
    jsons = sorted(results_dir.glob("task_*.json"))
    if not jsons:
        print(f"No task_*.json files in {out_dir}")
        return

    rows = []
    for jf in jsons:
        with open(jf) as fh:
            r = json.load(fh)
        coord = r.get("coordinator", {})
        train = r.get("training") or {}
        rows.append(
            {
                "algorithm": r["algorithm"],
                "N": r["N"],
                "repeat": r["repeat"],
                "seed": r["seed"],
                "n_timesteps": r.get("n_timesteps"),
                "input_freq_s": r.get("input_freq_s", INPUT_FREQ_S),
                "timed_as": coord.get("timed_as", "per_timestep"),
                "timed_out": bool(coord.get("timed_out", False)),
                # Core timing
                "coord_step_mean_s": coord.get("coordinator_wall_time_per_step_s_mean"),
                "coord_step_std_s": coord.get("coordinator_wall_time_per_step_s_std"),
                "coord_step_p95_s": coord.get("coordinator_wall_time_per_step_s_p95"),
                "coord_cpu_mean_s": coord.get("coordinator_cpu_time_per_step_s_mean"),
                "coord_total_s": coord.get("coordinator_total_wall_time_s"),
                "coord_throughput": coord.get("coordinator_throughput_steps_per_s"),
                "coord_scenario_s": coord.get(
                    "coordinator_wall_time_per_scenario_s_mean"
                ),
                # Memory
                "coord_mem_peak_mb": coord.get("memory_peak_tracemalloc_mb"),
                "coord_rss_delta_mb": coord.get("memory_rss_delta_mb"),
                "coord_rss_after_mb": coord.get("memory_rss_after_mb"),
                # splitrca model
                "model_params": coord.get("model_params_per_node"),
                "model_bytes": coord.get("model_bytes_per_node"),
                "comm_bytes_per_node": coord.get(
                    "communication_bytes_per_node_per_round"
                ),
                "comm_bytes_total": coord.get("communication_bytes_total_per_round"),
                "comm_bytes_5r": coord.get("communication_bytes_total_5_rounds"),
                "node_inf_mean_s": coord.get("per_node_inference_time_mean_s"),
                "node_inf_std_s": coord.get("per_node_inference_time_std_s"),
                # PageRank graph
                "graph_edges_mean": coord.get("graph_edges_mean"),
                "graph_density": coord.get("graph_density"),
                # Training
                "train_total_s": train.get("total_training_time_s"),
                "train_node_mean_s": train.get("training_time_per_node_mean_s"),
                "train_node_std_s": train.get("training_time_per_node_std_s"),
                "train_window_s": train.get("training_time_per_window_mean_s"),
                "train_loss": train.get("training_loss_mean"),
            }
        )

    df = pd.DataFrame(rows)
    csv_all = results_dir / "scaling_results_all.csv"
    df.to_csv(csv_all, index=False)
    print(f"Saved {len(df)} rows → {csv_all}")

    num_cols = [
        c
        for c in df.columns
        if c not in ("algorithm", "N", "repeat", "seed", "timed_as", "timed_out")
    ]
    summary = (
        df.groupby(["algorithm", "N"])[num_cols].agg(["mean", "std"]).reset_index()
    )
    summary.columns = ["_".join(str(x) for x in c).rstrip("_") for c in summary.columns]
    summary.to_csv(results_dir / "scaling_results_summary.csv", index=False)

    _write_text_report(df, results_dir)
    _plot_scaling(df, results_dir)
    print("Done.")


def _write_text_report(df: pd.DataFrame, out_dir: Path):
    rpt = out_dir / "scaling_report.txt"
    alg_order = ["splitrca", "baro", "pagerank", "pc_pagerank"]
    alg_labels = {
        "splitrca": "splitrca (O(N·K))",
        "baro": "BARO (O(T·N²))",
        "pagerank": "PageRank coord (O(N²·W))",
        "pc_pagerank": "pc_pagerank (O(N²·T·2^k))",
    }

    with open(rpt, "w") as f:
        f.write("=" * 90 + "\n")
        f.write("COORDINATOR SCALING EXPERIMENT — REPORT\n")
        f.write(f"Input frequency : {INPUT_FREQ_S}s per timestep\n")
        f.write("=" * 90 + "\n\n")

        # 1. Timing table (per-timestep equivalent)
        f.write("## Wall-Clock Time Per Timestep-Equivalent (ms)\n")
        f.write("   (batch methods: total scenario time / T)\n\n")
        header = f"{'N':>6}  " + "  ".join(
            f"{alg_labels.get(a, a):>28}" for a in alg_order
        )
        f.write(header + "\n" + "-" * 90 + "\n")
        for N_val in sorted(df["N"].unique()):
            line = f"{N_val:>6}  "
            for alg in alg_order:
                sub = df[(df["N"] == N_val) & (df["algorithm"] == alg)]
                valid = sub[~sub["timed_out"]]
                if valid.empty:
                    cell = "TIMEOUT" if not sub.empty else "N/A"
                else:
                    m = valid["coord_step_mean_s"].mean() * 1000
                    s = valid["coord_step_mean_s"].std() * 1000
                    cell = f"{m:.3f} ± {s:.3f} ms"
                line += f"{cell:>28}  "
            f.write(line + "\n")
        f.write("\n")

        # 2. splitrca details
        splitrca = df[(df["algorithm"] == "splitrca") & ~df["timed_out"]]
        if not splitrca.empty:
            f.write("## splitrca Detailed Metrics\n\n")
            for N_val in sorted(splitrca["N"].unique()):
                sub = splitrca[splitrca["N"] == N_val]
                f.write(f"  N = {N_val}:\n")
                for col, lbl in [
                    ("coord_step_mean_s", "Coord step (s)"),
                    ("node_inf_mean_s", "Inference/node (s)"),
                    ("model_params", "Model params/node"),
                    ("comm_bytes_per_node", "Comm bytes/node/round"),
                    ("comm_bytes_total", "Comm bytes total/round"),
                    ("train_node_mean_s", "Training/node (s)"),
                    ("train_total_s", "Training total (s)"),
                    ("coord_rss_after_mb", "RSS after (MB)"),
                ]:
                    v = sub[col].mean() if col in sub else float("nan")
                    if np.isnan(v):
                        continue
                    if "bytes" in col and v > 0:
                        f.write(f"    {lbl:35s}: {v:>15,.0f}  ({v/1e6:.2f} MB)\n")
                    elif "params" in col:
                        f.write(f"    {lbl:35s}: {v:>15,.0f}\n")
                    else:
                        f.write(f"    {lbl:35s}: {v:>15.6f}\n")
                f.write("\n")

        # 3. Log-log scaling slopes
        f.write("## Empirical Scaling Slopes (log₂-log₂ linear regression)\n")
        f.write("   slope ≈ 1.0 → linear O(N),  slope ≈ 2.0 → quadratic O(N²)\n\n")
        for alg in alg_order:
            sub = (
                df[(df["algorithm"] == alg) & ~df["timed_out"]]
                .groupby("N")["coord_step_mean_s"]
                .mean()
                .reset_index()
                .dropna()
            )
            if len(sub) >= 2:
                slope, _ = np.polyfit(
                    np.log2(sub["N"].astype(float)),
                    np.log2(sub["coord_step_mean_s"].astype(float)),
                    1,
                )
                f.write(f"  {alg_labels.get(alg, alg):35s}: slope = {slope:.3f}\n")

        f.write("\n")

        # 4. Speedup margin (relative to splitrca, per N)
        f.write("## Relative Speed vs splitrca (per-timestep)\n\n")
        for N_val in sorted(df["N"].unique()):
            t_splitrca = df[
                (df["N"] == N_val) & (df["algorithm"] == "splitrca") & ~df["timed_out"]
            ]["coord_step_mean_s"].mean()
            if pd.isna(t_splitrca) or t_splitrca <= 0:
                continue
            f.write(f"  N = {N_val}:\n")
            for alg in ["baro", "pagerank", "pc_pagerank"]:
                sub = df[(df["N"] == N_val) & (df["algorithm"] == alg)]
                if sub.empty:
                    continue
                if sub["timed_out"].all():
                    f.write(f"    {alg:15s}: TIMEOUT\n")
                    continue
                t = sub[~sub["timed_out"]]["coord_step_mean_s"].mean()
                ratio = t / t_splitrca
                tag = f"{ratio:.2f}× slower" if ratio >= 1 else f"{1/ratio:.2f}× faster"
                f.write(f"    {alg:15s}: {tag}\n")
            f.write("\n")

        f.write("=" * 90 + "\n")
    print(f"Saved text report → {rpt}")


def _plot_scaling(df: pd.DataFrame, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "splitrca": "#2196F3",
        "baro": "#F44336",
        "pagerank": "#4CAF50",
        "pc_pagerank": "#FF9800",
    }
    markers = {"splitrca": "o", "baro": "s", "pagerank": "^", "pc_pagerank": "D"}
    labels = {
        "splitrca": "splitrca — O(N·K)",
        "baro": "BARO — O(T·N²)",
        "pagerank": "PageRank coord — O(N²·W)",
        "pc_pagerank": "pc_pagerank — O(N²·T·2ᵏ)",
    }

    # Fig 1: per-step wall-clock (linear + log-log)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for scale, ax in zip(["linear", "log"], axes):
        for alg in ["splitrca", "baro", "pagerank", "pc_pagerank"]:
            sub = (
                df[(df["algorithm"] == alg) & ~df["timed_out"]]
                .groupby("N")["coord_step_mean_s"]
                .agg(["mean", "std"])
                .reset_index()
            )
            if sub.empty:
                continue
            ax.errorbar(
                sub["N"],
                sub["mean"] * 1000,
                yerr=sub["std"] * 1000,
                label=labels[alg],
                color=colors[alg],
                marker=markers[alg],
                linewidth=2,
                markersize=7,
                capsize=4,
            )
        ax.set_xlabel("Number of Nodes N", fontsize=12)
        ax.set_ylabel("Time per timestep (ms)", fontsize=12)
        ax.set_xscale(scale)
        ax.set_yscale(scale)
        ax.set_title(f"Coordinator Scaling — {scale} scale", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(
        out_dir / "coordinator_scaling_wallclock.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

    # Fig 2: per-scenario time (batch methods)
    batch = df[df["algorithm"].isin(["baro", "pc_pagerank"]) & ~df["timed_out"]]
    if not batch.empty and "coord_scenario_s" in batch.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        for alg in ["baro", "pc_pagerank"]:
            sub = (
                batch[batch["algorithm"] == alg]
                .groupby("N")["coord_scenario_s"]
                .agg(["mean", "std"])
                .reset_index()
            )
            if sub.empty or sub["mean"].isna().all():
                continue
            ax.errorbar(
                sub["N"],
                sub["mean"],
                yerr=sub["std"],
                label=labels[alg],
                color=colors[alg],
                marker=markers[alg],
                linewidth=2,
                markersize=7,
                capsize=4,
            )
        ax.set_xlabel("N", fontsize=12)
        ax.set_ylabel("Time per scenario (s)", fontsize=12)
        ax.set_title("Batch-method Scenario Runtime vs N", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(out_dir / "batch_scenario_time.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Fig 3: splitrca communication cost
    splitrca = (
        df[(df["algorithm"] == "splitrca") & ~df["timed_out"]]
        .groupby("N")[["comm_bytes_total", "comm_bytes_5r"]]
        .mean()
        .reset_index()
    )
    if not splitrca.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            splitrca["N"],
            splitrca["comm_bytes_5r"] / 1e6,
            "o-",
            color="#2196F3",
            linewidth=2,
            markersize=7,
            label="5-round total",
        )
        ax.plot(
            splitrca["N"],
            splitrca["comm_bytes_total"] / 1e6,
            "s--",
            color="#90CAF9",
            linewidth=1.5,
            markersize=6,
            label="Per round",
        )
        ax.set_xlabel("N", fontsize=12)
        ax.set_ylabel("Communication (MB)", fontsize=12)
        ax.set_title("splitrca Communication Cost vs N", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(
            out_dir / "splitrca_communication_cost.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

    # Fig 4: splitrca training time
    tr = df[
        (df["algorithm"] == "splitrca") & df["train_total_s"].notna() & ~df["timed_out"]
    ]
    if not tr.empty:
        grp = (
            tr.groupby("N")[["train_node_mean_s", "train_total_s"]].mean().reset_index()
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(
            grp["N"],
            grp["train_node_mean_s"] * 1000,
            "o-",
            color="#2196F3",
            linewidth=2,
            markersize=7,
        )
        axes[0].set_xlabel("N", fontsize=12)
        axes[0].set_ylabel("Training time/node (ms)", fontsize=12)
        axes[0].set_title("splitrca Per-Node Training Time", fontsize=13)
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(
            grp["N"],
            grp["train_total_s"],
            "o-",
            color="#F44336",
            linewidth=2,
            markersize=7,
        )
        axes[1].set_xlabel("N", fontsize=12)
        axes[1].set_ylabel("Total training time (s)", fontsize=12)
        axes[1].set_title("splitrca Total Training Time", fontsize=13)
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(
            out_dir / "splitrca_training_time.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

    # Fig 5: Memory
    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in ["splitrca", "baro", "pagerank", "pc_pagerank"]:
        sub = (
            df[(df["algorithm"] == alg) & ~df["timed_out"]]
            .groupby("N")["coord_mem_peak_mb"]
            .mean()
            .reset_index()
        )
        if not sub.empty and not sub["coord_mem_peak_mb"].isna().all():
            ax.plot(
                sub["N"],
                sub["coord_mem_peak_mb"],
                marker=markers[alg],
                color=colors[alg],
                linewidth=2,
                markersize=7,
                label=labels[alg],
            )
    ax.set_xlabel("N", fontsize=12)
    ax.set_ylabel("Peak memory (MB, tracemalloc)", fontsize=12)
    ax.set_title("Memory Footprint vs N", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "memory_vs_N.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Normalised relative increase (paper figure)
    # Each algorithm's time divided by its own value at N=68 so all start at 1.
    # Removes constant-factor differences (CUDA vs CPU, vectorised vs sequential)
    # and shows only the rate of growth — the quantity claimed in the paper.
    N_base = 68
    fig, ax = plt.subplots(figsize=(8, 6))

    N_range = np.array(sorted(df["N"].unique()), dtype=float)

    # Reference lines anchored at 1.0
    ax.plot(
        N_range,
        N_range / N_base,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label="O(N) reference",
        zorder=1,
    )
    ax.plot(
        N_range,
        (N_range / N_base) ** 2,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        label="O(N²) reference",
        zorder=1,
    )

    for alg in ["splitrca", "baro", "pagerank", "pc_pagerank"]:
        sub = (
            df[(df["algorithm"] == alg) & ~df["timed_out"]]
            .groupby("N")["coord_step_mean_s"]
            .agg(["mean", "std"])
            .reset_index()
        )
        if sub.empty:
            continue
        base_row = sub[sub["N"] == N_base]
        if base_row.empty:
            continue
        t0 = float(base_row["mean"].iloc[0])
        norm_mean = sub["mean"] / t0
        norm_err = sub["std"] / t0
        ax.errorbar(
            sub["N"],
            norm_mean,
            yerr=norm_err,
            label=labels[alg],
            color=colors[alg],
            marker=markers[alg],
            linewidth=2,
            markersize=7,
            capsize=4,
            zorder=2,
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Number of Nodes N", fontsize=13)
    ax.set_ylabel("Relative runtime increase\n(normalised to N=68)", fontsize=13)
    ax.set_title("Coordinator Scaling — Relative Rate of Increase", fontsize=13)
    ax.set_xticks(N_range)
    ax.set_xticklabels([str(int(n)) for n in N_range])
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    fig.savefig(
        out_dir / "coordinator_scaling_relative.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

    print(f"Plots saved → {out_dir}/")


# ===========================================================================
# 10.  CLI
# ===========================================================================


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--aggregate", action="store_true")

    # Task identity
    p.add_argument("--algorithm", choices=ALGORITHMS, default="splitrca")
    p.add_argument("--N", type=int, choices=N_VALUES, default=68)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)

    # Experiment config
    p.add_argument("--n_timesteps", type=int, default=TIMESTEPS)
    p.add_argument("--n_scenarios", type=int, default=N_FAULT_SCENARIOS)
    p.add_argument("--hidden_dim", type=int, default=HIDDEN_DIM)
    p.add_argument("--measure_training", action="store_true", default=True)
    p.add_argument(
        "--no_measure_training", dest="measure_training", action="store_false"
    )
    p.add_argument("--n_training_windows", type=int, default=10)
    p.add_argument(
        "--timeout_s",
        type=int,
        default=SCENARIO_TIMEOUT_S,
        help="Wall-clock timeout per scenario for batch methods (s).",
    )

    # Data / output
    p.add_argument("--data_group", type=str, default="RE2-TT")
    p.add_argument("--processed_dir", type=str, default="processed_data")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out_dir", type=str, default="outputs/coordinator_scaling")

    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.aggregate:
        aggregate_and_report(args.out_dir)
        return

    if args.seed is None:
        args.seed = args.repeat * 1000 + args.N

    result = run_single(args)

    fname = f"task_{args.algorithm}_N{args.N:04d}_rep{args.repeat:03d}.json"
    out_path = Path(args.out_dir) / fname
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2, default=str)

    print(f"Saved → {out_path}")
    coord = result["coordinator"]
    print(
        f"  step: {coord['coordinator_wall_time_per_step_s_mean']*1000:.4f} ms"
        f"  ({'TIMEOUT' if coord.get('timed_out') else 'OK'})"
    )
    if result.get("training"):
        t = result["training"]
        print(
            f"  train: {t['total_training_time_s']:.2f}s total, "
            f"{t['training_time_per_node_mean_s']*1000:.2f} ms/node"
        )


if __name__ == "__main__":
    main()
