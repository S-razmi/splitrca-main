import math
import torch
import numpy as np
import torch.nn.functional as F
import os
import pandas as pd
import yaml
from pathlib import Path
from typing import List
from sklearn.metrics import precision_recall_fscore_support
from prettytable import PrettyTable

from model.ablation import AblationConfig
from model.scoring import (
    zscore_hist,
    raw_error_scores,
    detect,
    fit_local_threshold,
    fit_spot,
    spot_peaks,
    spot_stream,
    first_true,
    feature_topk_zscore,
    mean_scaled_node_score,
    node_alarms,
)
from model.agent_protocol import agent_rca, fault_free_outbox, fit_send_limits, scope_map
from model.link_score import agent_link_alarm, agent_link_stat, fit_link_limits, host_stats, read_calls
from preprocess.misc import TRACE_FEATURE_PREFIX, calibration_indices
from utils.utils import freq_to_seconds

# =============================================================================
# RECONSTRUCTION METHODS
# =============================================================================
#
# A reconstruction method turns one node model's raw forward() output into:
#   - a scalar training loss
#   - a per-timestep anomaly score (standardised per run in evaluate() via
#     model/scoring.py exactly the same way regardless of method)
#   - the predicted value trajectory ("mu")
#   - any extra per-timestep diagnostics worth persisting to the node-loss-map
#     (e.g. predictive std for a probabilistic method). Methods that don't
#     produce extra diagnostics simply declare no extra_field_names.
#
# This is what lets RCAClient train/evaluate stay identical for
# every model family — only the method used to turn model output into
# loss/score changes.


class ReconstructionMethod:
    extra_field_names: tuple = ()

    def __init__(self, horizon: int = 1):
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = horizon

    def _stack_horizon(self, target):
        """[T, F] -> [T - horizon + 1, horizon, F]: for every step t, the
        `horizon` ground-truth values starting at t."""
        return target.unfold(0, self.horizon, 1).permute(0, 2, 1)

    def compute(self, raw_output, target):
        """
        raw_output: whatever node_model(window) returned for one node,
                    covering ALL windows in the input sequence. Each window's
                    prediction covers `self.horizon` future steps.
        target: [T, F] ground-truth next-step values (T == num_windows - 1),
                the same 1-step-shifted slice used before horizon support —
                this method reshapes it into overlapping horizon-length
                windows internally via `_stack_horizon`.
        Returns:
            loss:  scalar tensor used for backprop, averaged over the horizon
            score: [T - horizon + 1] per-window anomaly score, averaged over
                   the horizon (and feature) dims so the scoring in
                   evaluate() is unaffected by horizon
            mu:    [T - horizon + 1, F] the next-step (h=0) prediction slice
                   — kept single-step so it still aligns 1:1 with the real
                   time axis for diagnostics/plotting (mu_h, plot_node_prediction)
            extra: dict[str, Tensor[T - horizon + 1, F]] additional
                   per-timestep diagnostics (also the h=0 slice), keyed by
                   the names in `extra_field_names`
        """
        raise NotImplementedError

    def full_prediction(self, raw_output, target_len):
        """The raw predicted values for every horizon step:
        [target_len - horizon + 1, horizon, F]. `mu` returned by compute()
        is only its h=0 slice."""
        raise NotImplementedError


class ProbabilisticMethod(ReconstructionMethod):
    """problstm: the node model predicts a per-timestep Gaussian (mu, cov)
    for each of the next `horizon` steps. Loss and anomaly score are both
    the Gaussian NLL, averaged over the horizon; the predictive std is
    persisted as an extra diagnostic (h=0 slice)."""

    extra_field_names = ("std_h",)

    def compute(self, raw_output, target):
        mu_full, cov_full = raw_output  # [W, horizon, F], [W, horizon, F, F]
        valid = target.shape[0] - self.horizon + 1
        mu, cov = mu_full[:valid], cov_full[:valid]
        target_h = self._stack_horizon(target)  # [valid, horizon, F]
        dist = torch.distributions.MultivariateNormal(loc=mu, covariance_matrix=cov)
        nll = -dist.log_prob(target_h)  # [valid, horizon]
        per_step = nll.mean(dim=-1)  # [valid] — averaged over horizon
        return nll.mean(), per_step, mu[:, 0, :], {"std_h": dist.stddev[:, 0, :]}

    def full_prediction(self, raw_output, target_len):
        mu_full, _ = raw_output
        return mu_full[: target_len - self.horizon + 1]


class DeterministicMethod(ReconstructionMethod):
    """lstm / gru / tcn: the node model predicts the next `horizon` feature
    vectors directly (one [B, horizon, F] tensor per window — see each
    model's forward() docstring in model/models.py). The anomaly score is
    the per-window MSE averaged over the horizon. The training loss is Huber
    (smooth L1) instead of raw MSE: unlike ProbabilisticMethod, where a large
    residual is tempered by the (clamped) predicted variance, a plain
    squared error has no such bound — one outlier window can spike the loss
    and blow the gradient up. Huber caps that growth to linear beyond
    delta=1.0 while staying identical to MSE near zero, without changing
    what's reported."""

    def compute(self, raw_output, target):
        valid = target.shape[0] - self.horizon + 1
        mu = raw_output[:valid]  # [valid, horizon, F]
        target_h = self._stack_horizon(target)  # [valid, horizon, F]
        se = (mu - target_h) ** 2
        per_step = se.mean(dim=(-2, -1))  # [valid] — averaged over horizon + feature
        loss = F.smooth_l1_loss(mu, target_h)
        return loss, per_step, mu[:, 0, :], {}

    def full_prediction(self, raw_output, target_len):
        return raw_output[: target_len - self.horizon + 1]


_RECON_METHODS = {
    "problstm": ProbabilisticMethod,
    "lstm": DeterministicMethod,
    "gru": DeterministicMethod,
    "tcn": DeterministicMethod,
    "transformer": DeterministicMethod,
    "zscore": DeterministicMethod,
}


def get_recon_method(model_name, horizon: int = 1):
    if model_name not in _RECON_METHODS:
        raise ValueError(
            f"No reconstruction method registered for model '{model_name}'. "
            f"RCAClient currently supports: {sorted(_RECON_METHODS)}."
        )
    return _RECON_METHODS[model_name](horizon)


# =============================================================================
# BASELINE-SHIFT AUGMENTATION
# =============================================================================
#
# Runs recorded on different days sit at different steady levels for some
# features (e.g. container page cache) although nothing is wrong. Each training
# run's normal level of the selected features is measured (median over its
# normal part, normalized units) and, per node, a zero-mean multivariate
# Gaussian is fitted to the differences between the levels of all pairs of
# training runs. During training, a random offset drawn from that distribution
# is added as a constant to the whole sequence of the node (input windows and
# targets alike), so the model learns that the level may differ between runs
# while the dynamics do not. The joint covariance keeps related features
# (cache / usage / working set) shifting together as they do between real runs.


def present_in_run(sample, node_name, feat_idx):
    """A node is present in a run iff it is in the run's node_info and the run has at least one
    of the features its model uses (node_feature_mask); otherwise its input is only placeholders."""
    if node_name not in sample.node_info or not feat_idx:
        return False
    return bool(sample.node_feature_mask[sample.node_info[node_name][0], feat_idx].any())


def normal_levels(x, normal_end, node_info, shift_idx):
    """{node: [len(shift_idx)] median of the selected features over x[:normal_end]}."""
    if normal_end < 1:
        raise ValueError(f"normal_end must be >= 1, got {normal_end}")
    return {
        node: x[:normal_end, idx, shift_idx].median(dim=0).values
        for node, (idx, _) in node_info.items()
    }


def fit_level_offset_distribution(run_levels, node_feature_indices, shift_idx):
    """Per node, a zero-mean Gaussian of the level differences between runs.

    run_levels: list over training runs of {node: [len(shift_idx)] levels}.
    Returns {node: (cols, factor)}: cols are the positions in shift_idx of the
    features the node's model uses, and factor [k, k] maps a standard normal
    vector to an offset whose covariance is that of all pairwise differences
    L_i - L_j (i != j) of the node's run levels. Nodes seen in fewer than two
    runs get no distribution and are never shifted.
    """
    dist = {}
    for node, feats in node_feature_indices.items():
        used = set(feats)
        cols = [j for j, f in enumerate(shift_idx) if f in used]
        levels = [lv[node] for lv in run_levels if node in lv]
        if not cols or len(levels) < 2:
            continue
        lv = np.stack([np.asarray(v, dtype=np.float64)[cols] for v in levels])  # [runs, k]
        diffs = (lv[:, None, :] - lv[None, :, :])[~np.eye(len(lv), dtype=bool)]  # [runs*(runs-1), k]
        cov = diffs.T @ diffs / diffs.shape[0]  # mean of ordered pairwise differences is exactly 0
        eigval, eigvec = np.linalg.eigh(cov)
        factor = eigvec * np.sqrt(np.clip(eigval, 0.0, None))
        dist[node] = (cols, factor)
    return dist


def sample_level_offsets(dist, rng):
    """{node: (cols, [k] offset)} drawn from fit_level_offset_distribution()."""
    return {
        node: (cols, factor @ rng.standard_normal(factor.shape[1]))
        for node, (cols, factor) in dist.items()
    }


def apply_level_offsets(x, offsets, node_info, shift_idx):
    """Return a copy of x [T, N, F] with each node's offset added to every step.

    Nodes without an offset (absent from the distribution) are left unchanged.
    """
    out = x.clone()
    for node, (idx, _) in node_info.items():
        if node not in offsets:
            continue
        cols, offset = offsets[node]
        feats = [shift_idx[j] for j in cols]
        out[:, idx, feats] += torch.as_tensor(offset, dtype=x.dtype, device=x.device)
    return out


TOP_K = 5


def hits_at_k(ranked_names, root_cause):
    """[hit@1, ..., hit@5] (1.0/0.0): is the root cause among the top k?

    RCAEval's per-case evaluation (Evaluator.add_case).
    """
    rank = ranked_names.index(root_cause) + 1 if root_cause in ranked_names else None
    return [1.0 if rank is not None and rank <= k else 0.0 for k in range(1, TOP_K + 1)]


class RCAClient:
    def __init__(
        self,
        node_models: List,  # List[NodeLocalModel | NodeDummyModel], one per node
        client_id,
        client_name,
        train_size,
        dataLoader,
        node_optimizers: List,  # List[Optimizer], one per node
        node_registry: List,  # Ordered list of ALL service node names in the training set
        args,
        split_report: str = None,
        node_feature_indices: dict = None,  # {node_name: [feat_idx, ...]} — per-node available features
        node_schedulers: dict = None,  # {node_name: LRScheduler} — optional, stepped once per local epoch
    ):
        self.node_models = {name: m.to(args.device) for name, m in node_models.items()}
        self.node_optimizers = node_optimizers
        self.node_schedulers = node_schedulers or {}
        self.node_registry = (
            node_registry  # stable global ordering; index i == registry[i]
        )
        self.id = client_id
        self.name = client_name
        self.train_size = train_size
        self.dataLoader = dataLoader
        self.args = args
        self.split_report = split_report  # human-readable train/val/test sample table
        # Per-node feature indices: only the features available for each node are used.
        # Empty dict means all features are used for every node (backward-compat fallback).
        self.node_feature_indices = node_feature_indices or {}
        self.recon_method = get_recon_method(args.model, args.horizon)
        # None trains every node model; a set of names restricts train() to those
        # nodes (service-local adaptation, scripts/service_adaptation.py).
        self.train_nodes = None
        # Calibration-run error reference (score_calibration=calib_set), set in evaluate().
        self._calib_ref = None
        # Per-node SPOT calibration states (ad_threshold=spot), set in _detection_threshold().
        self._spot_fits = None
        # Limits of the agent alarm {signal: {host: fit}}, set in _detection_threshold() (_fit_agent_limits).
        self._agent_fits = None
        # Per-agent send limits ({host: limit}, limit of the other hosts), set in _detection_threshold()
        # (agent_send_threshold: fitted).
        self._send_limits = None

        # Baseline-shift augmentation (see fit_level_offset_distribution). The
        # offset distribution is fitted lazily on the first train() call.
        if args.aug_baseline_shift:
            if not args.aug_baseline_features:
                raise ValueError("aug_baseline_shift needs a non-empty aug_baseline_features list")
            if not 0.0 < float(args.aug_baseline_prob) <= 1.0:
                raise ValueError(
                    f"aug_baseline_prob must be in (0, 1], got {args.aug_baseline_prob}"
                )
        self._aug_rng = np.random.default_rng(args.seed)
        self._aug_dist = None  # {node: (cols, factor)} fitted on the training runs
        self._aug_shift_idx = None

        self.train_stats = {
            "trainLosses": [],
            "valLosses": [],
            "testLosses": [],
        }
        self.logged_train_stats = False  # Track if we have logged dataset info

    def _baseline_shift(self, sample, x):
        """With probability aug_baseline_prob, add a random constant level offset
        (drawn from the run-to-run level-difference distribution); otherwise return x."""
        if self._aug_dist is None:
            names = list(sample.feature_names)
            patterns = list(self.args.aug_baseline_features)
            shift_idx = [i for i, n in enumerate(names) if any(p in n for p in patterns)]
            unmatched = [p for p in patterns if not any(p in n for n in names)]
            if unmatched:
                raise ValueError(f"aug_baseline_features match no input feature: {unmatched}")
            run_levels = []
            for s in self.dataLoader["train"]:
                s = s[0]
                if list(s.feature_names) != names:
                    raise ValueError("training runs have different feature axes")
                onset = (s.y == 1).nonzero(as_tuple=True)[0][0].item()
                # Same normal segment as training (x[: t_f - 10]).
                run_levels.append(
                    {n: v.cpu().numpy() for n, v in normal_levels(s.x, onset - 10, s.node_info, shift_idx).items()}
                )
            if len(run_levels) < 2:
                raise ValueError("baseline shift needs at least two training runs")
            self._aug_shift_idx = shift_idx
            self._aug_dist = fit_level_offset_distribution(
                run_levels, self.node_feature_indices, shift_idx
            )
        if self._aug_rng.random() >= float(self.args.aug_baseline_prob):
            return x
        offsets = sample_level_offsets(self._aug_dist, self._aug_rng)
        return apply_level_offsets(x, offsets, sample.node_info, self._aug_shift_idx)

    def train(self, local_epoch):
        """
        Per-node training:
        For each sliding window step, each NodeLocalModel is trained independently
        on only its own node's feature slice.
        Phase A (Normal Data): Backprop updates.
        """
        if self.args.model == "zscore":
            return  # nothing to fit: the input is already z-scored on the normal training data
        train_loader = self.dataLoader["train"]
        device = self.args.device
        # num_nodes = len(self.node_models)

        for m in self.node_models.values():
            m.train()

        # Filled during the first local epoch only (see `if ep == 0` below);
        # kept outside the epoch loop so the last epoch does not wipe them.
        train_fault_counts = {}
        train_fault_losses = {}

        for ep in range(local_epoch):
            batch_loss_rec = 0
            batch_count = 0

            node_epoch_loss_sum = {name: 0.0 for name in self.node_models}
            node_epoch_loss_count = {name: 0 for name in self.node_models}

            for sample in train_loader:
                sample = sample[0]
                x = sample.x.to(device)
                # --- Identify Fault Type ---
                try:
                    t_f = (sample.y == 1).nonzero(as_tuple=True)[0][0].item()
                except:
                    raise RuntimeError(
                        f"No injection point for the sample {sample.root_cause, sample.fault_type, sample.run}"
                    )
                ft = sample.fault_type

                if ep == 0:
                    train_fault_counts[ft] = train_fault_counts.get(ft, 0) + 1
                    if ft not in train_fault_losses:
                        train_fault_losses[ft] = []

                if self.args.aug_baseline_shift:
                    x = self._baseline_shift(sample, x)

                window_size = self.args.window_size
                current_sample_loss_sum = 0
                current_sample_steps = 0

                # ============================================================
                # PHASE A: REPRESENTATION LEARNING on Normal Data
                # ============================================================
                normal_seq = x[: t_f - 10]
                input_windows = normal_seq.unfold(0, window_size, 1).permute(
                    [0, 3, 1, 2]
                )

                # max_start = (
                #     len(normal_seq) - window_size
                # )  # same boundary as evaluate()

                # Read node masks (1=service, 0=infra) from first graph in sequence
                node_info = sample.node_info

                total_loss = 0.0
                trained_nodes = 0

                # --- Train each SERVICE node model independently ---
                # Skip nodes absent from this sample's node_info (don't penalise them)

                for node_name in self.node_models:
                    if node_name not in node_info:
                        continue  # node not present in this sample → skip
                    if self.train_nodes is not None and node_name not in self.train_nodes:
                        continue  # frozen node (service-local adaptation)
                    node_model = self.node_models[node_name]
                    node_opt = self.node_optimizers[node_name]
                    node_idx = node_info[node_name][0]
                    feat_idx = self.node_feature_indices[node_name]
                    if not present_in_run(sample, node_name, feat_idx):
                        continue  # no features of this node in this run
                    # Slice this node's features across the window
                    node_opt.zero_grad()
                    raw_output = node_model(input_windows[:, :, node_idx, feat_idx])
                    loss, _, _, _ = self.recon_method.compute(
                        raw_output, normal_seq[window_size:, node_idx, feat_idx]
                    )

                    loss.backward()

                    # Check gradients BEFORE optimizer update
                    for name, p in node_model.named_parameters():
                        if p.grad is not None:
                            if not torch.isfinite(p.grad).all():
                                print(f"INVALID GRADIENT: {node_name}.{name}")
                                print(
                                    "grad min:",
                                    p.grad.nan_to_num().min().item(),
                                    "grad max:",
                                    p.grad.nan_to_num().max().item(),
                                )
                                raise RuntimeError("Gradient became NaN/Inf")

                    # Check gradient magnitude
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        node_model.parameters(), max_norm=5.0
                    )

                    # print(f"{node_name}: grad norm = {grad_norm.item()}")

                    node_opt.step()

                    # Check parameters AFTER optimizer update
                    for name, p in node_model.named_parameters():
                        if not torch.isfinite(p).all():
                            print(f"PARAMETER CORRUPTED: {node_name}.{name}")
                            raise RuntimeError("Parameter became NaN/Inf")

                    # node_opt.step()

                    total_loss += loss.item()
                    trained_nodes += 1
                    node_epoch_loss_sum[node_name] += loss.item()
                    node_epoch_loss_count[node_name] += 1

                avg_node_loss = total_loss / max(1, trained_nodes)
                batch_loss_rec += avg_node_loss
                batch_count += 1
                current_sample_loss_sum += avg_node_loss
                current_sample_steps += 1

            if ep == 0 and current_sample_steps > 0:
                avg_s_loss = current_sample_loss_sum / current_sample_steps
                train_fault_losses[ft].append(avg_s_loss)

            # --- Learning-rate adaptation: one step per node per local epoch ---
            for node_name, scheduler in self.node_schedulers.items():
                if node_epoch_loss_count[node_name] > 0:
                    node_avg_loss = (
                        node_epoch_loss_sum[node_name]
                        / node_epoch_loss_count[node_name]
                    )
                    scheduler.step(node_avg_loss)

            # End of Epoch Stats
            avg_rec = batch_loss_rec / max(1, batch_count)
            self.train_stats["trainLosses"].append(avg_rec)

            losses_to_store = {}
            for ft, loss_list in train_fault_losses.items():
                losses_to_store[ft] = np.mean(loss_list) if loss_list else 0.0

            self.latest_train_metrics = {
                "counts": train_fault_counts,
                "losses": losses_to_store,
            }

    # ------------------------------------------------------------------
    # Inference (model only) — no detection, no RCA
    # ------------------------------------------------------------------
    def infer(self, loader_name="val", sample_indices=None):
        """Run every node model over every sample of `loader_name` and yield
        one record per sample with the forecasts and per-step errors.

        This is the only place the models are executed at evaluation time.
        Nothing here depends on the scoring parameters (warm-up, thresholds,
        RCA window), so callers that only need the reconstruction error —
        model selection, hyper-parameter tuning — consume this directly via
        reconstruction_loss() and skip the scoring entirely.

        Record keys:
            sample_idx, sample, seq (on device), t_fault, onset_gt (index
            into the evaluable axis), node_info, present [N] bool,
            per_step_nll [T, N] (cpu), mu_h [T, N, F], mu_full [T, N, H, F]
            (every horizon step; mu_h is its h=0 slice), extra_h {name: [T, N, F]}
        sample_indices: if given, only these samples are run (the others are skipped).
        """
        for m in self.node_models.values():
            m.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]
        window_size = self.args.window_size
        num_registry = len(self.node_registry)

        with torch.no_grad():
            for sample_idx, sample in enumerate(loader):
                if not sample:
                    continue
                if sample_indices is not None and sample_idx not in sample_indices:
                    continue
                sample = sample[0]
                seq = sample.x.to(device)
                try:
                    t_fault = (sample.y == 1).nonzero(as_tuple=True)[0][0].item()
                except IndexError:
                    raise RuntimeError(
                        f"No injection point for the sample {sample.root_cause, sample.fault_type, sample.run}"
                    )

                input_window = seq.unfold(0, window_size, 1).permute([0, 3, 1, 2])
                node_info = sample.node_info
                usable_len = seq.shape[0] - window_size - self.recon_method.horizon + 1

                horizon = self.recon_method.horizon
                mu_h = torch.zeros((usable_len, num_registry, seq.shape[2])).to(device)
                mu_full = torch.zeros(
                    (usable_len, num_registry, horizon, seq.shape[2])
                ).to(device)
                extra_h = {
                    key: torch.zeros((usable_len, num_registry, seq.shape[2])).to(
                        device
                    )
                    for key in self.recon_method.extra_field_names
                }
                per_step_nll = torch.zeros((usable_len, num_registry)).to(device)
                present = torch.zeros(num_registry, dtype=torch.bool)
                for reg_idx, node_name in enumerate(self.node_registry):
                    if node_name not in node_info:
                        continue  # absent from this run → zero error, masked by `present`
                    local_idx, _ = node_info[node_name]
                    node_model = self.node_models[node_name]
                    feat_idx = self.node_feature_indices[node_name]
                    if not present_in_run(sample, node_name, feat_idx):
                        continue  # no features of this node in this run → absent
                    present[reg_idx] = True
                    raw_output = node_model(input_window[:, :, local_idx, feat_idx])
                    target = seq[window_size:, local_idx, feat_idx]
                    _, score, mu, extra = self.recon_method.compute(raw_output, target)
                    mu_h[:, reg_idx, feat_idx] = mu
                    # Index via the reg_idx view: a slice between the int and
                    # the feat_idx list would move the indexed dims to the front.
                    mu_full[:, reg_idx][:, :, feat_idx] = (
                        self.recon_method.full_prediction(raw_output, target.shape[0])
                    )
                    for key, val in extra.items():
                        extra_h[key][:, reg_idx, feat_idx] = val
                    per_step_nll[:, reg_idx] = score

                yield {
                    "sample_idx": sample_idx,
                    "sample": sample,
                    "seq": seq,
                    "t_fault": t_fault,
                    "onset_gt": t_fault - window_size,
                    "node_info": node_info,
                    "present": present,
                    "per_step_nll": per_step_nll.cpu(),
                    "mu_h": mu_h,
                    "mu_full": mu_full,
                    "extra_h": extra_h,
                }

    def reconstruction_loss(self, loader_name="val", eval_from_step=None):
        """Pre-fault reconstruction error only — no detection, no RCA.

        eval_from_step: optional ABSOLUTE step index (into the raw sequence)
            from which the error is averaged, so that configurations with
            different window sizes are scored on the same stretch of every
            run rather than on whatever the window happened to leave. None
            averages over every evaluable pre-fault step.

        Returns {"val_rec_loss": float, "per_node_val_loss": {node: float}}
        where val_rec_loss is the mean per-step error over all present nodes
        and the selected pre-fault steps of every sample, and
        per_node_val_loss the same restricted to each node (inf for nodes
        never present).
        """
        window_size = self.args.window_size
        normal_parts = []
        node_parts: dict = {name: [] for name in self.node_registry}
        for rec in self.infer(loader_name):
            start = 0
            if eval_from_step is not None:
                start = max(0, int(eval_from_step) - window_size)
                if start >= rec["onset_gt"]:
                    raise ValueError(
                        f"eval_from_step={eval_from_step} leaves no pre-fault steps for "
                        f"{rec['sample'].root_cause}/{rec['sample'].fault_type}/"
                        f"{rec['sample'].run} (fault at {rec['t_fault']})"
                    )
            p = rec["per_step_nll"][start : rec["onset_gt"]]
            present = rec["present"]
            normal_parts.append(p[:, present].flatten())
            for reg_idx, name in enumerate(self.node_registry):
                if present[reg_idx]:
                    node_parts[name].append(p[:, reg_idx])
        if not normal_parts:
            raise RuntimeError(
                f"reconstruction_loss(): no samples in loader '{loader_name}'"
            )
        flat = torch.cat(normal_parts)
        return {
            "val_rec_loss": float(flat.mean()) if flat.numel() else 0.0,
            "per_node_val_loss": {
                name: (float(torch.cat(parts).mean()) if parts else float("inf"))
                for name, parts in node_parts.items()
            },
        }

    # ------------------------------------------------------------------
    # Full evaluation: inference + detection + RCA + reporting
    # ------------------------------------------------------------------
    def _run_links(self, sample, t_fault, present, service):
        """Agent view of one run: (candidate registry indices = present services, their names, {name: host},
        services with copies on several hosts at the same time, all calls made by a candidate, link calls between
        candidates, sec(step) -> seconds from the fault to the start of a step)."""
        import json

        run_dir = Path(sample.artifact_dir)
        placement = json.loads((run_dir / "placement.json").read_text())
        cand = torch.nonzero(present & service, as_tuple=True)[0].tolist()
        names = [self.node_registry[i] for i in cand]
        host = {n: placement[n][0] for n in names}
        copies = [n for n in names if placement[n][1] == "copies"]
        calls, table = read_calls(run_dir / self.args.link_table, names)
        step_sec = freq_to_seconds(self.args.input_freq)
        offset = int(self.args.window_size) + int(self.args.horizon) - 1 - int(t_fault)
        return cand, names, host, copies, calls, table, (lambda j: (j + offset) * step_sec)

    def _agent_stat(self, sample, t_fault, T, present, service):
        """{signal: {agent: [T]}} statistics of the agent alarm in one run. agent_alarm host: the host monitor
        (host_stats: latency, failed share and count of all calls made by the agent's pods). agent_alarm link: the
        largest z-score of log latency over the agent's own outgoing links (agent_link_stat)."""
        _, _, host, _, calls, table, sec = self._run_links(sample, t_fault, present, service)
        how = (T, sec, freq_to_seconds(self.args.input_freq), int(self.args.warmup_steps), float(self.args.link_z_floor))
        if self.args.agent_alarm == "host":
            return host_stats(calls, host, *how)
        if self.args.agent_alarm == "link":
            return {"link": agent_link_stat(table, host, *how)}
        raise ValueError(f"agent_alarm must be 'host' or 'link', got {self.args.agent_alarm!r}")

    def _fixed_k(self):
        """ad_persistence: fitted = every pod and host signal takes its k from the calibration runs (longest
        fault-free stretch above its limit + 1), returns None; fixed = persist_k for all of them, returns it."""
        mode = self.args.ad_persistence
        if mode == "fitted":
            return None
        if mode != "fixed":
            raise ValueError(f"ad_persistence must be 'fitted' or 'fixed', got {mode!r}")
        if int(self.args.persist_k) < 1:
            raise ValueError(f"persist_k must be >= 1, got {self.args.persist_k}")
        return int(self.args.persist_k)

    def _agent_alarm(self, stat):
        """{agent: [T] bool} alarm of one run next to the pod alarms: any signal of the agent (_agent_stat) above the
        agent's calibration limit of _detection_threshold() for its k steps (model/link_score.py agent_link_alarm)."""
        out = {}
        for s, by_agent in stat.items():
            alarm = agent_link_alarm(by_agent, self._agent_fits[s], int(self.args.warmup_steps),
                                     float(self.args.ad_spot_q), float(self.args.ad_node_quantile),
                                     self.args.ad_use_persistence, self._fixed_k())
            for h, x in alarm.items():
                out[h] = out[h] | x if h in out else x
        return out

    def _agent_inputs(self, sample, t_fault, onset_gt, T, present, service):
        """What scripts/agent_stress_test.py needs to rebuild the agent view of one run (save_agent_inputs)."""
        _, names, host, copies, _, _, sec = self._run_links(sample, t_fault, present, service)
        return dict(
            run_dir=str(sample.artifact_dir), run=sample.run, fault_type=sample.fault_type,
            root_cause=sample.root_cause, names=names, host=[host[n] for n in names], copies=copies, T=T,
            onset_gt=onset_gt, sec0=sec(0), step_sec=freq_to_seconds(self.args.input_freq),
        )

    def _error_edges(self):
        """agent_error_edges: true = a link also counts as degraded when its failed share rises (link_slowdowns)."""
        if self.args.agent_error_edges not in (True, False):
            raise ValueError(f"agent_error_edges must be true or false, got {self.args.agent_error_edges!r}")
        return self.args.agent_error_edges

    def _agent_rca(self, sample, t_fault, onset_gt, z_rca, pod_alarm, agent_alarm, present, service, mode):
        """Agent protocol (agent_protocol: scoped, Method v5 = threshold, or the one-hop rule) on one run, candidates = present
        services. Returns (ranked names, protocol output or None when no agent starts, services with copies on several
        hosts at the same time)."""
        cand, names, host, copies, _, table, sec = self._run_links(sample, t_fault, present, service)
        step_sec = freq_to_seconds(self.args.input_freq)
        if self.args.agent_send_threshold == "fitted":  # per-agent limits of _detection_threshold()
            theta, theta_default = self._send_limits
        else:
            theta, theta_default = float(self.args.agent_send_threshold), None
        scope = None
        if self.args.agent_protocol == "scoped":  # agent_scopes: host, one, or a file {scope: [host name patterns]}
            rule = self.args.agent_scopes
            if rule not in ("host", "one"):
                rule = yaml.safe_load(Path(rule).read_text())
            scope = scope_map(rule, set(host.values()))
        out = agent_rca(
            names, [host[n] for n in names], z_rca[:, cand].numpy(), pod_alarm[:, cand].numpy(), agent_alarm, onset_gt,
            L=int(self.args.rca_window),
            lead=int(math.ceil(float(self.args.rca_pre_trigger_sec) / step_sec)),
            warmup=int(self.args.warmup_steps), table=table, sec=sec, mode=mode,
            alpha=float(self.args.agent_alpha), eps_rel=float(self.args.agent_eps_rel), hops=int(self.args.agent_hops),
            d=float(self.args.agent_msg_delay), list_len=int(self.args.agent_list_len),
            protocol=self.args.agent_protocol, theta=theta, theta_default=theta_default,
            earliest=bool(self.args.agent_earliest_timestamp), errors=self._error_edges(), scope=scope,
            baseline_q=float(self.args.agent_baseline_quantile),
        )
        return (out["ranking"] if out is not None else []), out, copies

    def _registry_feature_error(self, seq, mu_h, node_info, present, usable_len):
        """Per-feature squared next-step error [T, N_registry, F] and the
        [N_registry, F] mask of features each node's model predicts."""
        window_size = int(self.args.window_size)
        num_features = seq.shape[2]
        feature_err = torch.zeros(
            (usable_len, len(self.node_registry), num_features), dtype=mu_h.dtype
        )
        feature_mask = torch.zeros(
            (len(self.node_registry), num_features), dtype=torch.bool
        )
        for reg_idx, node_name in enumerate(self.node_registry):
            if not present[reg_idx]:
                continue
            local_idx = node_info[node_name][0]
            feat_idx = self.node_feature_indices[node_name]
            target = seq[window_size : window_size + usable_len, local_idx, feat_idx]
            err = (mu_h[:, reg_idx, feat_idx] - target) ** 2
            feature_err[:, reg_idx, feat_idx] = err.detach().cpu()
            feature_mask[reg_idx, feat_idx] = True
        return feature_err, feature_mask

    def _rca_node_scores(self, z_raw, feature_err, feature_mask, present, onset):
        """[T, N] node evidence consumed by every ranker for an RCA onset."""
        if self.args.rca_score == "node_mean":
            return z_raw
        if self.args.score_calibration == "calib_set":
            ref_mu, ref_sd = self._run_reference("sq", feature_err, int(self.args.warmup_steps))
        else:
            if not 1 < int(onset) <= feature_err.shape[0]:
                raise ValueError(f"onset must be in (1, T={feature_err.shape[0]}], got {onset}")
            ref = feature_err[: int(onset)]
            ref_mu, ref_sd = ref.mean(dim=0), ref.std(dim=0)
        return feature_topk_zscore(
            feature_err,
            ref_mu=ref_mu,
            ref_sd=ref_sd,
            feature_mask=feature_mask,
            present=present,
            topk=int(self.args.rca_feature_topk),
            std_floor=float(self.args.rca_feature_std_floor),
            standardize=self.args.rca_use_zscore,
        )

    def _score_parts(self, per_step_nll, feature_err, feature_mask, feature_names):
        """(pod mask [N, F], link mask [N, F], pod error [T, N], link error [T, N]). The call features (name prefix
        'trace', use_traces) give the link score and take no part in the pod score. A node error is the mean squared
        forecast error over the node's features of that part, 0 without any."""
        link_cols = torch.tensor([n.startswith(TRACE_FEATURE_PREFIX) for n in feature_names])
        pod_mask, link_mask = feature_mask & ~link_cols, feature_mask & link_cols
        if not link_mask.any():  # no call features: the node error of the forecaster, as before
            return pod_mask, link_mask, per_step_nll, torch.zeros_like(per_step_nll)

        def node_error(mask):
            return (feature_err * mask).sum(dim=2) / mask.sum(dim=1).clamp_min(1)

        return pod_mask, link_mask, node_error(pod_mask).to(per_step_nll.dtype), node_error(link_mask).to(per_step_nll.dtype)

    def _forecast_quality(self, sums, seq, feature_err, feature_mask, node_info, present, onset):
        """Adds one run to `sums` {forecast: [F] sum of squared errors, 'n': [F] values}: the normal steps [0, onset)
        of the forecaster ('model') and of three rule forecasts on the same normalized data (zero = the normal level
        of the training data, last value, mean of the last window_size steps)."""
        w, T = int(self.args.window_size), feature_err.shape[0]
        seq = seq.detach().cpu()
        target, windows = seq[w:w + T], seq.unfold(0, w, 1)[:T]  # window t = seq[t : t + w], target seq[t + w]
        rules = {"zero": target ** 2, "last": (windows[..., -1] - target) ** 2,
                 "mean": (windows.mean(dim=-1) - target) ** 2}
        for reg_idx, name in enumerate(self.node_registry):
            if not present[reg_idx]:
                continue
            m, local = feature_mask[reg_idx], node_info[name][0]
            sums.setdefault("model", torch.zeros(len(m), dtype=torch.float64))[m] += feature_err[:onset, reg_idx, m].sum(dim=0).double()
            for k, err in rules.items():
                sums.setdefault(k, torch.zeros(len(m), dtype=torch.float64))[m] += err[:onset, local, m].sum(dim=0).double()
            sums.setdefault("n", torch.zeros(len(m), dtype=torch.float64))[m] += onset

    def _node_error_z(self, per_step_nll, warmup, present, stat="nll"):
        """[T, N] z-score of the per-node error (rca_score=node_mean evidence). stat 'nll': the pod error; 'link_nll':
        the link error (_score_parts), against its own calibration reference."""
        std_floor = float(self.args.z_std_floor)
        if self.args.score_calibration == "per_run":
            return zscore_hist(per_step_nll, warmup, present, log=False, std_floor=std_floor)
        nll_mu, nll_sd = self._run_reference(stat, per_step_nll, warmup)
        z = (per_step_nll - nll_mu) / nll_sd.clamp_min(std_floor)
        z[:, ~present] = 0.0
        return z

    def _monitored_nodes(self, node_info, present):
        """(service [N], monitored [N]) bool masks: detection runs on the monitored nodes."""
        service = torch.tensor(
            [bool(node_info[name][1]) if name in node_info else False for name in self.node_registry],
            dtype=torch.bool,
        )
        monitored = service & present if self.args.ad_service_only else present.clone()
        return service, monitored

    def _ad_score(self, feature_err, feature_mask, warmup):
        """[T, N] detection score from the per-feature squared error (mean_scaled_node_score),
        centered on the run's warm-up mean (per_run) or the calibration-run mean (calib_set)."""
        abs_err = feature_err.sqrt()
        if self.args.score_calibration == "calib_set":
            ref_mean, _ = self._run_reference("abs", abs_err, warmup)
        else:
            if not 0 < warmup < abs_err.shape[0]:
                raise ValueError(f"warmup must be in (0, T={abs_err.shape[0]}), got {warmup}")
            ref_mean = abs_err[:warmup].mean(dim=0)
        return mean_scaled_node_score(abs_err, feature_mask, ref_mean)

    def _calib_indices(self):
        """Indices of the calibration runs in the val loader."""
        return calibration_indices(
            len(self.dataLoader["val"]), float(self.args.ad_calib_fraction), self.args.seed
        )

    def _calib_reference(self):
        """Reference error statistics set by _fit_calib_reference() (score_calibration=calib_set)."""
        if self._calib_ref is None:
            raise RuntimeError("score_calibration=calib_set: _fit_calib_reference() has not run")
        return self._calib_ref

    def _run_reference(self, stat, x, warmup):
        """(mean, std) reference of `stat` (abs, sq or nll) for one run's x [T, N(, F)]: the
        calibration-run values, except for nodes never present in a calibration run, which take
        the mean/std of this run's first `warmup` steps (as score_calibration=per_run)."""
        ref = self._calib_reference()
        mu, sd = ref[f"{stat}_mu"].clone(), ref[f"{stat}_sd"].clone()
        uncal = ~ref["calibrated"]
        if uncal.any():
            if not 1 < warmup < x.shape[0]:
                raise ValueError(f"warmup must be in (1, T={x.shape[0]}), got {warmup}")
            mu[uncal] = x[:warmup][:, uncal].mean(dim=0)
            sd[uncal] = x[:warmup][:, uncal].std(dim=0)
        return mu, sd

    def _fit_calib_reference(self):
        """Pool the forecast errors of the pre-fault steps [0, onset) of the calibration
        runs: per (node, feature) mean |err|, mean/std of the squared error, and per
        node mean/std of the node error. Replaces the per-run warm-up/pre-onset references.
        Nodes never present in a calibration run are marked uncalibrated (_run_reference)."""
        N = len(self.node_registry)
        sq_parts, mask_parts, nll_parts, link_parts, present_parts = [], [], [], [], []
        for rec in self.infer("val", sample_indices=set(self._calib_indices())):
            T_norm = rec["onset_gt"]
            feature_err, feature_mask = self._registry_feature_error(
                rec["seq"], rec["mu_h"], rec["node_info"], rec["present"], rec["per_step_nll"].shape[0]
            )
            _, _, pod_err, link_err = self._score_parts(
                rec["per_step_nll"], feature_err, feature_mask, rec["sample"].feature_names)
            sq_parts.append(feature_err[:T_norm])
            mask_parts.append(feature_mask.unsqueeze(0).expand(T_norm, -1, -1))
            nll_parts.append(pod_err[:T_norm])
            link_parts.append(link_err[:T_norm])
            present_parts.append(rec["present"].unsqueeze(0).expand(T_norm, -1))
        sq = torch.cat(sq_parts)
        mask = torch.cat(mask_parts).float()
        nll = torch.cat(nll_parts)
        pres = torch.cat(present_parts).float()

        node_count = pres.sum(dim=0)
        has_features = torch.tensor(
            [bool(self.node_feature_indices[n]) for n in self.node_registry]
        )
        calibrated = (node_count > 0) | ~has_features  # featureless nodes are never present
        uncalibrated = [self.node_registry[i] for i in range(N) if not calibrated[i]]

        def masked_mean_std(x, m):
            count = m.sum(dim=0).clamp_min(1)
            mu = (x * m).sum(dim=0) / count
            var = (((x - mu) ** 2) * m).sum(dim=0) / (count - 1).clamp_min(1)
            return mu, var.sqrt()

        abs_mu, abs_sd = masked_mean_std(sq.sqrt(), mask)
        sq_mu, sq_sd = masked_mean_std(sq, mask)
        nll_mu, nll_sd = masked_mean_std(nll, pres)
        link_mu, link_sd = masked_mean_std(torch.cat(link_parts), pres)
        self._calib_ref = {
            "abs_mu": abs_mu, "abs_sd": abs_sd, "sq_mu": sq_mu, "sq_sd": sq_sd,
            "nll_mu": nll_mu, "nll_sd": nll_sd, "link_nll_mu": link_mu, "link_nll_sd": link_sd,
            "calibrated": calibrated,
        }
        print(f"  Score reference fitted on {len(sq_parts)} calibration runs "
              f"({int(node_count.max())} normal steps)")
        if uncalibrated:
            print(f"  {len(uncalibrated)} node(s) never present in the calibration runs use each "
                  f"run's warm-up as reference: {uncalibrated}")

    def _fit_agent_limits(self, agent_normal, mode):
        """One limit per agent (host name) and signal of the agent alarm, fitted like the pod limits on the agent's
        statistic in the calibration runs: SPOT, or the ad_node_quantile rule when it has fewer than ad_spot_min_peaks
        peaks (spot), or the quantile rule (local). Sets self._agent_fits {signal: {host: ('spot', state) | ('fixed',
        limit, k)}}."""
        quantile, level = float(self.args.ad_node_quantile), float(self.args.ad_spot_level)
        self._agent_fits = {}
        for s, normal in agent_normal.items():
            fits, few = fit_link_limits(
                normal, mode, quantile, level, float(self.args.ad_spot_q), int(self.args.ad_spot_min_peaks)
            )
            self._agent_fits[s] = fits
            spot = [f for f in fits.values() if f[0] == "spot"]
            ks = [f[1]["k"] if f[0] == "spot" else f[2] for f in fits.values()]
            print(f"  Agent alarm, signal {s}: SPOT limits for {len(spot)} of {len(fits)} agents "
                  f"(q={self.args.ad_spot_q}, level={level}, normal steps of the same calibration runs); limit median "
                  f"{float(np.median([f[1]['z'] for f in spot])) if spot else float('nan'):.3f}, GPD shape median "
                  f"{float(np.median([f[1]['gamma'] for f in spot])) if spot else float('nan'):.3f}; persistence k "
                  f"median {int(np.median(ks)) if ks else 0}, range [{min(ks, default=0)}, {max(ks, default=0)}]")
            if few:
                print(f"  {len(few)} agent(s) with < {self.args.ad_spot_min_peaks} SPOT peaks use the {quantile} "
                      f"quantile of their calibration values: {few}")

    def _detection_threshold(self):
        """Detection thresholds and persistence, fitted on the normal steps [warmup, onset) of the
        calibration runs (a fixed random ad_calib_fraction of the val runs). Returns (thresh, k):
          * ad_threshold=local (main method): per node [N], each node on its own scores only —
            thresh = ad_node_quantile of its scores, k = longest run of consecutive steps above
            it + 1 (no calibration exceedance fires). Nodes never monitored get NaN / 0.
          * ad_threshold=global: one threshold, the (1 - ad_fa_target) quantile of the
            max-over-monitored-nodes score, and k = persist_k for every node.
          * ad_threshold=spot: per node, the SPOT initialization (fit_spot) on the same scores;
            returns the initial z_q [N] and k [N] and keeps the states for _run_threshold().
            A node with fewer than ad_spot_min_peaks peaks gets the local rule above instead.
        Nodes without a fit here (k = 0) get their threshold from each run's warm-up (_run_threshold).
        The same loop fits the limits of the agent alarm and, for agent_send_threshold=fitted, the send limits."""
        mode = self.args.ad_threshold
        if mode not in ("local", "global", "spot"):
            raise ValueError(f"ad_threshold must be 'local', 'global' or 'spot', got {mode!r}")
        warmup = int(self.args.warmup_steps)
        calib = set(self._calib_indices())

        normal = []  # per calibration run: ([T_norm, N] score, [N] monitored)
        agent_normal = {}  # signal -> agent (host name) -> per calibration run: its statistic on the normal steps
        fit_send = self.args.agent_send_threshold == "fitted"
        send_normal = {}  # agent (host name) -> per calibration run: its largest fault-free outbox sum
        self._calib_agent_inputs = []  # save_agent_inputs: the calibration runs' agent views
        for rec in self.infer("val", sample_indices=calib):
            feature_err, feature_mask = self._registry_feature_error(
                rec["seq"], rec["mu_h"], rec["node_info"], rec["present"], rec["per_step_nll"].shape[0]
            )
            pod_mask, _, pod_err, _ = self._score_parts(
                rec["per_step_nll"], feature_err, feature_mask, rec["sample"].feature_names)
            score = self._ad_score(feature_err, pod_mask, warmup)
            service, monitored = self._monitored_nodes(rec["node_info"], rec["present"])
            normal.append((score[warmup:rec["onset_gt"]], monitored))
            stat = self._agent_stat(rec["sample"], rec["t_fault"], score.shape[0], rec["present"], service)
            for s, by_agent in stat.items():
                normal_s = agent_normal.setdefault(s, {})  # a signal without data (no error record) has no agents
                for h, x in by_agent.items():  # the agent's normal steps with a value
                    x = x[warmup:rec["onset_gt"]]
                    normal_s.setdefault(h, []).append(torch.from_numpy(x[np.isfinite(x)]))
            if fit_send:  # the agents' own scoring on the steps before the fault, evidence as in evaluate()
                if self.args.rca_use_zscore:
                    z_raw = self._node_error_z(pod_err, warmup, rec["present"])
                else:
                    z_raw = raw_error_scores(pod_err, rec["present"])
                z_rca = self._rca_node_scores(z_raw, feature_err, pod_mask, rec["present"], rec["onset_gt"])
                cand, names, host, _, _, table, sec = self._run_links(rec["sample"], rec["t_fault"], rec["present"], service)
                largest = fault_free_outbox(
                    names, [host[n] for n in names], z_rca[:, cand].numpy(), table, sec, rec["onset_gt"],
                    float(self.args.agent_alpha), float(self.args.agent_eps_rel), self._error_edges())
                for h, x in largest.items():
                    send_normal.setdefault(h, []).append(x)
            if self.args.save_agent_inputs:
                self._calib_agent_inputs.append(self._agent_inputs(
                    rec["sample"], rec["t_fault"], rec["onset_gt"], score.shape[0], rec["present"], service))
        self._fit_agent_limits(agent_normal, mode)
        if fit_send:
            self._send_limits = fit_send_limits(send_normal, float(self.args.ad_node_quantile))
            lim = np.array(list(self._send_limits[0].values()))
            print(f"  Send limits for {len(lim)} agents ({self.args.ad_node_quantile} quantile of each agent's largest "
                  f"fault-free outbox sum in {len(calib)} calibration runs); median {float(np.median(lim)):.3f}, largest "
                  f"{float(lim.max()):.3f}, {int((lim == 0).sum())} at 0; agents without values take "
                  f"{self._send_limits[1]:.3f}")

        if mode == "global":
            fa_target = float(self.args.ad_fa_target)
            if not 0.0 < fa_target < 1.0:
                raise ValueError(f"ad_fa_target must be in (0, 1), got {fa_target}")
            stats = torch.cat([sc[:, mon].max(dim=1).values for sc, mon in normal])
            threshold = float(torch.quantile(stats, 1.0 - fa_target))
            print(f"  Detection threshold {threshold:.4f} ({fa_target:.0%} FA on normal steps "
                  f"of {len(calib)}/{len(self.dataLoader['val'])} val runs)")
            return threshold, int(self.args.persist_k)

        N = len(self.node_registry)
        quantile = float(self.args.ad_node_quantile)
        if not 0.0 < quantile < 1.0:
            raise ValueError(f"ad_node_quantile must be in (0, 1), got {quantile}")
        if mode == "spot":
            q, level = float(self.args.ad_spot_q), float(self.args.ad_spot_level)
            min_peaks = int(self.args.ad_spot_min_peaks)
            if not 0.0 < level < 1.0:
                raise ValueError(f"ad_spot_level must be in (0, 1), got {level}")
            if min_peaks < 2:
                raise ValueError(f"ad_spot_min_peaks must be >= 2 (GPD has 2 parameters), got {min_peaks}")
            thresh = torch.full((N,), float("nan"))
            k = torch.zeros(N, dtype=torch.long)
            self._spot_fits = [None] * N
            few_peaks = []
            for n in range(N):
                runs = [sc[:, n] for sc, mon in normal if mon[n]]
                if not runs:
                    continue
                if len(spot_peaks(runs, level)[2]) < min_peaks:
                    thresh[n], k[n] = fit_local_threshold(runs, quantile)
                    few_peaks.append(self.node_registry[n])
                else:
                    self._spot_fits[n] = fit_spot(runs, level, q, self.node_registry[n])
                    thresh[n], k[n] = self._spot_fits[n]["z"], self._spot_fits[n]["k"]
            fitted = k > 0
            gammas = [f["gamma"] for f in self._spot_fits if f is not None]
            print(f"  SPOT thresholds for {len(gammas)} nodes (q={q}, level={level}, normal steps "
                  f"of {len(calib)}/{len(self.dataLoader['val'])} val runs); GPD shape median "
                  f"{float(np.median(gammas)) if gammas else float('nan'):.3f}; persistence k median "
                  f"{int(k[fitted].median())}, range [{int(k[fitted].min())}, {int(k[fitted].max())}]")
            if few_peaks:
                print(f"  {len(few_peaks)} node(s) with < {min_peaks} SPOT peaks use the {quantile} "
                      f"quantile of their calibration scores: {few_peaks}")
            return thresh, k

        thresh = torch.full((N,), float("nan"))
        k = torch.zeros(N, dtype=torch.long)
        for n in range(N):
            runs = [sc[:, n] for sc, mon in normal if mon[n]]
            if runs:
                t, kn = fit_local_threshold(runs, quantile)
                thresh[n], k[n] = t, kn
        fitted = k > 0
        print(f"  Local thresholds for {int(fitted.sum())} nodes ({quantile} quantile of each "
              f"node's normal steps in {len(calib)}/{len(self.dataLoader['val'])} val runs); "
              f"persistence k median {int(k[fitted].median())}, range "
              f"[{int(k[fitted].min())}, {int(k[fitted].max())}]")
        return thresh, k

    def _run_threshold(self, ad_score, monitored, warmup, thresh, k):
        """This run's detection (threshold [T, N], k [N]) from the calibration fit (thresh, k) of
        _detection_threshold(); for ad_threshold=spot it is streamed along the run (spot_stream),
        except for nodes that got the quantile rule (too few SPOT peaks), which stays fixed.
        A monitored node without calibration fit (k = 0) takes the ad_node_quantile of its scores
        on this run's warm-up and k = longest run above it + 1 (fit_local_threshold)."""
        if self.args.ad_threshold == "global":
            return thresh, k
        quantile = float(self.args.ad_node_quantile)
        if not 0.0 < quantile < 1.0:
            raise ValueError(f"ad_node_quantile must be in (0, 1), got {quantile}")
        run_thresh = thresh.to(ad_score.dtype).expand(ad_score.shape).clone()
        run_k = k.clone()
        for n in torch.nonzero(monitored, as_tuple=True)[0].tolist():
            if k[n] == 0:
                run_thresh[:, n], run_k[n] = fit_local_threshold([ad_score[:warmup, n]], quantile)
            elif self.args.ad_threshold == "spot" and self._spot_fits[n] is not None:
                run_thresh[:, n] = spot_stream(
                    ad_score[:, n], self._spot_fits[n], warmup, float(self.args.ad_spot_q)
                )
        if self._fixed_k() is not None:  # ad_persistence: fixed
            run_k[monitored] = self._fixed_k()
        return run_thresh, run_k

    def evaluate(
        self,
        loader_name="val",
        log_file=None,
        csv_file=None,
        save_dir=None,
    ):
        """
        Per-sample evaluation on top of infer().

        Detection score (model/scoring.py mean_scaled_node_score): per node, the max
        over its features of |error| minus the feature's mean over the run's first
        `warmup_steps` steps (score_calibration=per_run) or over the normal steps of
        the calibration runs (calib_set). Thresholds and persistence k come from
        _detection_threshold() (per node for ad_threshold=local; for ad_threshold=spot the
        threshold also moves along each run; nodes never monitored in calibration use the
        run's warm-up, _run_threshold()).
          * Node alarm: a monitored service alarms while its score has been above
            its threshold for its k consecutive steps (never in the warm-up).
          * Host monitor (_agent_alarm, agent_alarm: host): per agent (host), three signals over all calls made
            by its pods in a step: z-score of the log mean latency against the run's warm-up, failed share of the
            calls, and fall of the call count against the warm-up. Each above the agent's own limit for its k steps.
            (agent_alarm: link is the link alarm of Method v5: largest latency z-score over the agent's own links.)
          * Per-step prediction: 1 iff a service or a host monitor alarms at that step (an agent alarm;
            unlatched). These give MCC/F1/precision/recall and the FA rate.
          * Detection: the first per-step alarm at or after injection (detection
            rate, delay, onset of triggered RCA); an alarm before injection is
            reported as a false alarm but does not block it. The stored `alarm`
            is the same signal with latched node broadcasts.
          * RCA: agent protocol (_agent_rca; agent_protocol scoped: one RCL agent per scope of agent_scopes collects
            its hosts' summaries and pushes, and the rankings of the active scopes are merged for the metrics;
            threshold: Method v5). Pod evidence = mean error z over the agent's window
            of rca_window steps; links = slowdown of each own outgoing link, or the rise of its failed share when
            that is larger (agent_error_edges); forward push, and score for pods of
            other agents is sent when it is above agent_send_threshold (agent_protocol onehop: the one-hop rule).
            Oracle: every window at the injection step. Triggered: each agent's window starts
            rca_pre_trigger_sec before its own first alarm after injection — no ground truth.
        """
        save_pickles = bool(self.args.save_pickles)
        sample_diag_data = {} if save_pickles and save_dir else None

        window_size = self.args.window_size
        warmup = int(self.args.warmup_steps)
        min_normal = int(self.args.min_normal_eval_steps)
        node_alarm_count = int(self.args.node_alarm_count)
        rca_dropped = []  # runs left out of the RCA metrics (services with copies on several hosts)
        agent_inputs = []  # save_agent_inputs: every run's agent view, for scripts/agent_stress_test.py
        if self.args.save_agent_inputs and not save_dir:
            raise ValueError("save_agent_inputs needs save_dir")
        if node_alarm_count != 1:
            raise ValueError(f"node_alarm_count must be 1: an agent alarms on its own pods and links, got {node_alarm_count}")
        rca_score = self.args.rca_score
        if rca_score not in ("node_mean", "feature_topk"):
            raise ValueError(
                f"rca_score must be 'node_mean' or 'feature_topk', got {rca_score!r}"
            )
        if rca_score == "feature_topk":
            if self.args.rca_feature_topk is None:
                raise ValueError("rca_feature_topk is required for rca_score='feature_topk'")
            if self.args.rca_feature_std_floor is None:
                raise ValueError(
                    "rca_feature_std_floor is required for rca_score='feature_topk'"
                )
        freq_s = freq_to_seconds(self.args.input_freq)
        pre_trigger_steps = int(
            math.ceil(float(self.args.rca_pre_trigger_sec) / freq_s)
        )

        if self.args.score_calibration not in ("per_run", "calib_set"):
            raise ValueError(
                f"score_calibration must be 'per_run' or 'calib_set', got {self.args.score_calibration!r}"
            )
        if self.args.score_calibration == "calib_set":
            self._fit_calib_reference()  # refit: the models change between rounds
        ad_threshold, ad_persist_k = self._detection_threshold()

        per_fault_stats = {}
        y_det_true = []  # per-timestep ground truth (1 = fault period)
        y_det_pred = []  # per-timestep alarm state
        normal_nll = []
        node_nll_norm: dict = {name: [] for name in self.node_registry}
        detailed_rows = []
        quality = {}  # forecast quality on the normal steps (_forecast_quality), written to save_dir

        for rec in self.infer(loader_name):
            sample = rec["sample"]
            seq = rec["seq"]
            sample_idx = rec["sample_idx"]
            t_fault = rec["t_fault"]
            onset_gt = rec["onset_gt"]
            node_info = rec["node_info"]
            present = rec["present"]
            per_step_nll = rec["per_step_nll"]
            mu_h = rec["mu_h"]
            mu_full = rec["mu_full"]
            extra_h = rec["extra_h"]
            usable_len = per_step_nll.shape[0]
            feature_names = sample.feature_names
            seq_labels = sample.y
            fault_type = sample.fault_type

            if fault_type not in per_fault_stats:
                per_fault_stats[fault_type] = {
                    "y_true": [],
                    "y_pred": [],
                    "delays": [],
                    "detected": [],
                    "fa_rate": [],
                    **{f"rca_ac{k}": [] for k in range(1, TOP_K + 1)},
                    "rca_avg5": [],
                    **{f"trig_ac{k}": [] for k in range(1, TOP_K + 1)},
                    "trig_avg5": [],
                    "sample_nll": [],
                    "count": 0,
                }
            per_fault_stats[fault_type]["count"] += 1

            if onset_gt - warmup < min_normal:
                raise ValueError(
                    f"{sample.root_cause}/{fault_type}/{sample.run}: only "
                    f"{onset_gt - warmup} normal steps remain after window_size="
                    f"{window_size} and warmup_steps={warmup} (fault at step "
                    f"{t_fault}); min_normal_eval_steps={min_normal}. Lower "
                    "window_size/warmup_steps or min_normal_eval_steps."
                )

            normal_nll.append(per_step_nll[:onset_gt][:, present].flatten())
            for reg_idx, _nn in enumerate(self.node_registry):
                if present[reg_idx]:
                    node_nll_norm[_nn].append(per_step_nll[:onset_gt, reg_idx])

            # --- Scores: detection (mean-scaled feature error) and RCA (raw-error z) ---
            feature_err, feature_mask = self._registry_feature_error(
                seq, mu_h, node_info, present, usable_len
            )
            pod_mask, link_mask, pod_err, link_err = self._score_parts(
                per_step_nll, feature_err, feature_mask, feature_names)
            ad_score = self._ad_score(feature_err, pod_mask, warmup)
            if self.args.rca_use_zscore:
                z_raw = self._node_error_z(pod_err, warmup, present)
                z_link = self._node_error_z(link_err, warmup, present, "link_nll")
            else:
                z_raw = raw_error_scores(pod_err, present)
                z_link = raw_error_scores(link_err, present)
            z_rca = self._rca_node_scores(
                z_raw, feature_err, pod_mask, present, onset_gt
            )
            # link score: the same z-score as the pod score, from the call features only (0 for a node without them)
            z_link = self._rca_node_scores(z_link, feature_err, link_mask, present, onset_gt)
            self._forecast_quality(quality, seq, feature_err, feature_mask, node_info, present, onset_gt)

            # --- Detection ---
            service, monitored = self._monitored_nodes(node_info, present)
            run_threshold, run_persist_k = self._run_threshold(
                ad_score, monitored, warmup, ad_threshold, ad_persist_k
            )
            # `trigger` marks every step at which >= node_alarm_count services hold
            # their persistence condition (unlatched). It is the per-step prediction
            # (MCC/F1/precision/recall, FA rate); its first step at or after injection
            # is the detection and the onset of triggered RCA, so a false alarm before
            # injection is reported but does not block detection of the fault.
            detect_kwargs = dict(
                service_only=self.args.ad_service_only,
                use_persistence=self.args.ad_use_persistence,
                use_quorum=self.args.ad_use_quorum,
            )
            alarm, _ = detect(
                ad_score, warmup, run_threshold, run_persist_k, present,
                service, node_alarm_count,
                latch_broadcasts=self.args.ad_latch_broadcasts, **detect_kwargs,
            )
            trigger, stat = detect(
                ad_score, warmup, run_threshold, run_persist_k, present,
                service, node_alarm_count, latch_broadcasts=False, **detect_kwargs,
            )
            # Agent alarm: an agent alarms on an own pod alarm or its host monitor (_agent_alarm), so a step is
            # alarmed when a pod or a host monitor alarms. `alarm` (saved) is the same with latched broadcasts.
            agent_alarm = self._agent_alarm(self._agent_stat(sample, t_fault, ad_score.shape[0], present, service))
            agent_any = torch.zeros(ad_score.shape[0], dtype=torch.bool)
            for x in agent_alarm.values():
                agent_any |= torch.from_numpy(x)
            trigger = trigger | agent_any
            alarm = alarm | torch.cummax(agent_any.long(), dim=0).values.bool()
            step_pred = trigger
            first_alarm = first_true(trigger)
            post_alarm = first_true(trigger, onset_gt)
            detected = post_alarm is not None
            delay = (post_alarm - onset_gt) if detected else None
            pre_window = step_pred[warmup:onset_gt]
            fa_rate = float(pre_window.float().mean()) if pre_window.numel() else 0.0
            false_alarm_before = first_alarm is not None and first_alarm < onset_gt

            # --- RCA: agent protocol (model/agent_protocol.py agent_rca) ---
            # Each agent (host) alarms on its own pods' alarms; candidates are the present services.
            T_ = ad_score.shape[0]
            pod_alarm = node_alarms(
                ad_score, warmup, torch.as_tensor(run_threshold, dtype=ad_score.dtype).expand(T_, -1),
                torch.as_tensor(run_persist_k, dtype=torch.long).expand(ad_score.shape[1]), monitored,
                self.args.ad_use_persistence,
            )
            root_cause = sample.root_cause
            # oracle: every window at the true fault time
            ranked_names, _, copies = self._agent_rca(
                sample, t_fault, onset_gt, z_rca, pod_alarm, agent_alarm, present, service, "oracle"
            )
            probs = torch.zeros(len(ranked_names))
            scores = torch.zeros(len(self.node_registry))
            rca_hits = hits_at_k(ranked_names, root_cause)
            _rca_ac1, _rca_ac3, _rca_ac5 = rca_hits[0], rca_hits[2], rca_hits[4]

            # triggered: each agent uses its own first alarm after the fault and its own window
            trig_ranked_names = []
            trig_onset = None
            if post_alarm is not None:
                trig_onset = max(warmup, post_alarm - pre_trigger_steps)  # first agent's onset (saved only)
                trig_ranked_names, _, _ = self._agent_rca(
                    sample, t_fault, onset_gt, z_rca, pod_alarm, agent_alarm, present, service, "triggered"
                )

            if self.args.save_agent_inputs:
                cand = torch.nonzero(present & service, as_tuple=True)[0]
                agent_inputs.append(dict(
                    self._agent_inputs(sample, t_fault, onset_gt, T_, present, service),
                    z=z_rca[:, cand].numpy(), pod_alarm=pod_alarm[:, cand].numpy(),
                    ranked=ranked_names, trig_ranked=trig_ranked_names if post_alarm is not None else None,
                ))

            # Triggered RCA exists only for detected faults; undetected runs are
            # left out of the triggered metrics (detection rate reports them).
            if detected:
                trig_hits = hits_at_k(trig_ranked_names, root_cause)
                _trig_ac1, _trig_ac3, _trig_ac5 = trig_hits[0], trig_hits[2], trig_hits[4]
            else:
                trig_hits = None
                _trig_ac1 = _trig_ac3 = _trig_ac5 = float("nan")

            # --- Bookkeeping ---
            avg_sample_nll = per_step_nll[:, present].mean()
            st = per_fault_stats[fault_type]
            st["sample_nll"].append(avg_sample_nll)
            if copies:  # left out of the RCA metrics, listed in the log
                rca_dropped.append((fault_type, sample.run, root_cause, ";".join(copies)))
            else:
                # RCAEval Avg@5: mean of hit@1..hit@5 (Evaluator.average).
                for k in range(1, TOP_K + 1):
                    st[f"rca_ac{k}"].append(rca_hits[k - 1])
                st["rca_avg5"].append(float(np.mean(rca_hits)))
            if trig_hits is not None and not copies:
                for k in range(1, TOP_K + 1):
                    st[f"trig_ac{k}"].append(trig_hits[k - 1])
                st["trig_avg5"].append(float(np.mean(trig_hits)))
            st["detected"].append(1.0 if detected else 0.0)
            st["fa_rate"].append(fa_rate)
            if detected:
                st["delays"].append(delay)

            # Per-timestep labels/predictions over the evaluable axis.
            processed_labels = (
                (seq_labels[window_size : window_size + usable_len] == 1)
                .long()
                .tolist()
            )
            sample_pred = step_pred.long().tolist()
            # Class-balance PER SAMPLE: keep the whole post-warm-up normal
            # period and the same number of fault steps from the fault
            # onset, so precision/recall/F1 are not dominated by the long
            # fault tail and the alarm onset is never trimmed away.
            bal_true, bal_pred = balance_sample_labels(
                processed_labels, sample_pred, warmup, onset_gt
            )
            y_det_true.extend(bal_true)
            y_det_pred.extend(bal_pred)
            st["y_true"].extend(bal_true)
            st["y_pred"].extend(bal_pred)
            current_sample_fault_steps_gt = int(sum(processed_labels))

            if sample_diag_data is not None:
                if fault_type not in sample_diag_data:
                    sample_diag_data[fault_type] = []
                diag_entry = {
                    "sample_idx": sample_idx,
                    "run": sample.run,
                    "root_cause": sample.root_cause,
                    "fault_type": fault_type,
                    "t_fault": t_fault,
                    "detection_time": (post_alarm + window_size) if detected else None,
                    "first_alarm": (
                        (first_alarm + window_size) if first_alarm is not None else None
                    ),
                    "trig_onset": (
                        (trig_onset + window_size) if trig_onset is not None else None
                    ),
                    "node_names": list(self.node_registry),
                    "feature_names": feature_names,
                    "input_data": seq.detach().cpu().numpy(),
                    "node_info": node_info,
                    "mu_h": mu_h.detach().cpu().numpy(),
                    "mu_full": mu_full.detach().cpu().numpy(),
                    "per_step_nll": per_step_nll.numpy(),
                    "ad_score_hist": ad_score.numpy(),
                    "z_raw_hist": z_raw.numpy(),
                    "z_rca_hist": z_rca.numpy(),
                    "z_link_hist": z_link.numpy(),
                    "alarm": alarm.numpy(),
                    "step_pred": step_pred.numpy(),
                    "detect_stat": stat.numpy(),
                    "labels": np.array(processed_labels, dtype=np.int8),
                    "rc_ranking_order": ranked_names,
                    "rc_ranking_probs": probs.numpy().astype(np.float32),
                    "rc_scores": scores.numpy().astype(np.float32),
                    "trig_ranking_order": trig_ranked_names,
                    "ac1": _rca_ac1,
                    "ac3": _rca_ac3,
                    "ac5": _rca_ac5,
                    "trig_ac1": _trig_ac1,
                    "trig_ac3": _trig_ac3,
                    "trig_ac5": _trig_ac5,
                }
                for key, val in extra_h.items():
                    diag_entry[key] = val.detach().cpu().numpy()
                sample_diag_data[fault_type].append(diag_entry)

            if detected:
                det_status = "TP"
            elif false_alarm_before:
                det_status = "FA"  # alarm(s) before the fault, none after
            else:
                det_status = "FN"
            detailed_rows.append(
                [
                    sample_idx,
                    fault_type,
                    sample.run,
                    sample.root_cause,
                    len(seq),
                    current_sample_fault_steps_gt,
                    det_status,
                    delay if detected else "-",
                    "yes" if false_alarm_before else "no",
                    f"{fa_rate:.3f}",
                    f"{avg_sample_nll:.4f}",
                    f"{_rca_ac1:.0f}",
                    f"{_rca_ac3:.0f}",
                    f"{_rca_ac5:.0f}",
                    *(
                        [f"{_trig_ac1:.0f}", f"{_trig_ac3:.0f}", f"{_trig_ac5:.0f}"]
                        if detected
                        else ["-", "-", "-"]
                    ),
                ]
            )

        # --- Reporting ---
        normal_nll_flat = (
            torch.cat([t for t in normal_nll if t.numel() > 0]).numpy()
            if any(t.numel() > 0 for t in normal_nll)
            else np.array([])
        )
        glob = generate_global_statistics(
            normal_nll_flat, y_det_true, y_det_pred, per_fault_stats
        )

        train_stats = getattr(
            self, "latest_train_metrics", {"counts": {}, "losses": {}}
        )
        normal_rows, fault_rows = generate_report_table(per_fault_stats, train_stats)
        if log_file:
            write_log(
                self.name, log_file, loader_name, detailed_rows, fault_rows, normal_rows
            )
            if rca_dropped:
                with open(log_file, "a") as f:
                    f.write(f"\n{len(rca_dropped)} run(s) left out of the RCA metrics (a service with copies on "
                            "several hosts at the same time): fault type, run, cause, services with copies\n")
                    f.writelines(f"  {r}\n" for r in rca_dropped)
        if csv_file:
            write_csv_file(self.name, csv_file, loader_name, fault_rows, normal_rows)
        if save_dir:  # per feature: mean squared forecast error on the normal steps, forecaster and rule forecasts
            rows = {k: (v / quality["n"].clamp_min(1)).tolist() for k, v in quality.items() if k != "n"}
            pd.DataFrame({"feature": list(feature_names), "n": quality["n"].tolist(), **rows}).to_csv(
                Path(save_dir) / f"forecast_quality_{self.name}_{loader_name}.csv", index=False)
        if self.args.save_agent_inputs:
            pd.to_pickle({"calib": self._calib_agent_inputs, "runs": agent_inputs},
                         Path(save_dir) / f"agent_inputs_{self.name}_{loader_name}.pkl")
        if sample_diag_data:
            save_node_loss_map(
                self.name,
                loader_name,
                save_dir,
                sample_diag_data,
                node_registry=self.node_registry,
                node_feature_indices=self.node_feature_indices,
                horizon=self.recon_method.horizon,
            )

        per_node_val_loss = {
            name: (
                float(torch.cat([t for t in losses if t.numel() > 0]).mean())
                if any(t.numel() > 0 for t in losses)
                else float("inf")
            )
            for name, losses in node_nll_norm.items()
        }

        return {
            "val_rec_loss": glob["avg_rec_val"],
            "ad_f1_score": glob["ad_f1"],
            "ad_prec_score": glob["ad_prec"],
            "ad_rec_score": glob["ad_rec"],
            "avg_delay_steps": glob["avg_delay_steps"],
            "det_rate": glob["det_rate"],
            "fa_rate": glob["fa_rate"],
            # rca_acc / trig_acc: [AC@1, AC@2, AC@3, AC@4, AC@5], pooled over all cases.
            "rca_acc": glob["rca_ac"],
            "rca_avg5": glob["rca_avg5"],
            "trig_acc": glob["trig_ac"],
            "trig_avg5": glob["trig_avg5"],
            # local thresholds: the median over nodes (the log holds a single number).
            "ad_threshold": float(torch.as_tensor(ad_threshold).nanmedian()),
            "per_node_val_loss": per_node_val_loss,
        }

    def get_public_weights(self):
        """
        Return {node_name: state_dict} for all per-node models.
        Server uses this to aggregate across clients node by node.
        """
        return {name: model.state_dict() for name, model in self.node_models.items()}

    def set_public_weights(self, aggregated_weights: dict):
        """
        Load averaged weights from the server.
        aggregated_weights: {node_name: state_dict}
        Only nodes present in both the registry and aggregated_weights are updated.
        """
        for name, sd in aggregated_weights.items():
            if name in self.node_models:
                self.node_models[name].load_state_dict(sd)


DETAILED_FIELDS = [
    "ID",
    "Fault",
    "Run",
    "Root Cause",
    "Len",
    "F-Steps",
    "Status",
    "Delay",
    "FA before",
    "FA rate",
    "Recon",
    "AC@1",
    "AC@3",
    "AC@5",
    "AC@1 trig",
    "AC@3 trig",
    "AC@5 trig",
]

FAULT_FIELDS = [
    "Fault Type",
    "Train #",
    "Train Loss",
    "Samples",
    "TP",
    "FN",
    "FP",
    "TN",
    "MCC",
    "F1",
    "Prec",
    "Rec",
    "Det Rate",
    "FA Rate",
    "Avg Delay",
    "Recon Loss",
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "AC@1 trig",
    "AC@3 trig",
    "AC@5 trig",
    "Avg@5 trig",
]

NORMAL_FIELDS = [
    "Type",
    "Train #",
    "Train Loss",
    "Samples",
    "TP",
    "FN",
    "FP",
    "TN",
    "MCC",
    "F1",
    "Prec",
    "Rec",
    "Recon Loss",
]


def write_log(name, log_file, loader_name, detailed_rows, fault_rows, normal_rows):
    with open(log_file, "a") as f:
        f.write(f"\n[{name} - {loader_name.upper()}] Evaluation Results\n")
        if detailed_rows:
            t_det = PrettyTable()
            t_det.field_names = DETAILED_FIELDS
            for r in detailed_rows:
                t_det.add_row(r)
            f.write(f"\n[Detailed Sample Results]\n{t_det}\n")

        if fault_rows:
            t = PrettyTable()
            t.field_names = FAULT_FIELDS
            for r in fault_rows:
                t.add_row(r)
            f.write(f"\n[Validation Results - Faults]\n{t}\n")

        if normal_rows:
            t2 = PrettyTable()
            t2.field_names = NORMAL_FIELDS
            for r in normal_rows:
                t2.add_row(r)
            f.write(f"\n[Validation Results - Normal]\n{t2}\n")


def write_csv_file(name, csv_file, loader_name, fault_rows, normal_rows):
    colnames = ["Client", "Phase"] + FAULT_FIELDS
    all_eval_rows = []
    for r in fault_rows:
        all_eval_rows.append([name, loader_name] + r)
    for r in normal_rows:
        # Normal rows have fewer columns, pad the metric columns not defined for normal samples.
        all_eval_rows.append(
            [name, loader_name] + r + ["N/A"] * (len(colnames) - 2 - len(r))
        )

    if all_eval_rows:
        df_eval = pd.DataFrame(all_eval_rows, columns=colnames)
        df_eval.to_csv(
            csv_file, mode="a", header=not os.path.exists(csv_file), index=False
        )


def save_node_loss_map(
    name,
    loader_name,
    save_dir,
    node_loss_sequences,
    node_registry=None,
    node_feature_indices=None,
    horizon=1,
):
    """Write the per-sample reporting data (mu_h, std_h, per_step_nll,
    ad_score_hist, z_raw_hist, alarm, RCA ranking, ...) to a single HDF5 file, grouped
    /{fault_type}/{sample_idx}/. Arrays are stored as datasets; everything
    else (run id, ground truth, ranking order, ...) as JSON-encoded attrs.

    `horizon` (also written as a file-level attr) is the prediction horizon
    the model was trained/evaluated with. mu_h/std_h/per_step_nll here are
    already the h=0 (next-step) slice — see ReconstructionMethod.compute —
    so they still align 1:1 with the real time axis, but the usable length is
    `seq_len - window_size - horizon + 1` rather than `seq_len - window_size`:
    when deriving window_size from shapes (e.g.
    `input_data.shape[0] - mu_h.shape[0]`), add back `horizon - 1` to recover
    the true window_size.

    Two index spaces coexist in this file and are NOT interchangeable:
      - registry index (0..len(node_registry)-1): axis 1 of mu_h/std_h/
        per_step_nll/ad_score_hist/z_raw_hist. Position of a node
        in the sorted,
        SERVICE-nodes-only `node_registry` (this is the "node_names" attr
        already written per sample, and is also written once at the file
        root below for direct lookup without opening a sample group).
      - local/graph index (node_info[name][0]): axis 1 of input_data. Indexes
        into THIS SAMPLE's service-node-only node list (infra nodes are
        dropped from `x` upstream), which is why it can still disagree with
        the registry index and have a different length (this sample may be
        missing service nodes present elsewhere in `node_registry`).

    `node_feature_indices` ({node_name: [feat_idx, ...]}) records, per node,
    which columns of `feature_names` that node's model was actually trained
    on / predicts — i.e. the feature axis of its raw (un-padded) forward()
    output, in order. mu_h/std_h are already padded out to the full
    feature_names width (see RCAClient.evaluate), so mu_h[:, reg_idx,
    feat_idx] for feat_idx in this list gives the real prediction; any other
    feature index for that node was never predicted (stays zero) because it
    wasn't part of that node's training feature set.

    `mu_full` [T, N, horizon, F] holds the raw predicted values for every
    horizon step (same registry/feature indexing and padding as mu_h):
    mu_full[t, :, h] is the forecast of step t + h made from the window
    ending just before t, so mu_full[:, :, 0] == mu_h. All predictions and
    input_data are in the model's (normalized) input space.
    """
    import json

    import h5py

    # Fixed base array datasets, always present regardless of reconstruction method.
    _BASE_ARRAY_KEYS = (
        "mu_h",
        "mu_full",
        "input_data",
        "per_step_nll",
        "ad_score_hist",
        "z_raw_hist",
        "z_rca_hist",
        "z_link_hist",
        "alarm",
        "step_pred",
        "detect_stat",
        "rc_scores",
    )
    _META_KEYS = {
        "sample_idx",
        "run",
        "root_cause",
        "fault_type",
        "t_fault",
        "detection_time",
        "node_names",
        "feature_names",
        "node_info",
        "rc_ranking_order",
        "trig_ranking_order",
        "first_alarm",
        "trig_onset",
        "ac1",
        "ac3",
        "ac5",
        "trig_ac1",
        "trig_ac3",
        "trig_ac5",
        "labels",
        "rc_ranking_probs",
    }

    fname = os.path.join(save_dir, f"node_loss_map_{name}_{loader_name}.h5")
    with h5py.File(fname, "w") as f:
        # File-level lookup tables (constant across every sample/fault_type
        # in this file — stored once here instead of duplicated per sample).
        if node_registry is not None:
            f.attrs["node_registry"] = json.dumps(list(node_registry))
        if node_feature_indices is not None:
            f.attrs["node_feature_indices"] = json.dumps(
                {k: list(v) for k, v in node_feature_indices.items()}
            )
        f.attrs["horizon"] = horizon

        for fault_type, samples in node_loss_sequences.items():
            fault_group = f.create_group(fault_type)
            for sample_data in samples:
                grp = fault_group.create_group(str(sample_data["sample_idx"]))
                for key in _BASE_ARRAY_KEYS:
                    grp.create_dataset(key, data=sample_data[key], compression="gzip")
                # Extra per-method diagnostics (e.g. std_h for problstm) —
                # any array key beyond the fixed base set is persisted here.
                for key, value in sample_data.items():
                    if key in _BASE_ARRAY_KEYS or key in _META_KEYS:
                        continue
                    grp.create_dataset(key, data=value, compression="gzip")
                grp.create_dataset("labels", data=sample_data["labels"])
                grp.create_dataset(
                    "rc_ranking_probs", data=sample_data["rc_ranking_probs"]
                )

                grp.attrs["run"] = sample_data["run"]
                grp.attrs["root_cause"] = sample_data["root_cause"]
                grp.attrs["fault_type"] = sample_data["fault_type"]
                grp.attrs["t_fault"] = sample_data["t_fault"]
                grp.attrs["detection_time"] = (
                    sample_data["detection_time"]
                    if sample_data["detection_time"] is not None
                    else -1
                )
                grp.attrs["node_names"] = json.dumps(sample_data["node_names"])
                grp.attrs["feature_names"] = json.dumps(sample_data["feature_names"])
                grp.attrs["node_info"] = json.dumps(sample_data["node_info"])
                grp.attrs["rc_ranking_order"] = json.dumps(
                    sample_data["rc_ranking_order"]
                )
                grp.attrs["trig_ranking_order"] = json.dumps(
                    sample_data["trig_ranking_order"]
                )
                grp.attrs["first_alarm"] = (
                    sample_data["first_alarm"]
                    if sample_data["first_alarm"] is not None
                    else -1
                )
                grp.attrs["trig_onset"] = (
                    sample_data["trig_onset"]
                    if sample_data["trig_onset"] is not None
                    else -1
                )
                for key in ("ac1", "ac3", "ac5", "trig_ac1", "trig_ac3", "trig_ac5"):
                    grp.attrs[key] = sample_data[key]


def balance_sample_labels(y_true, y_pred, warmup, onset):
    """Per-sample class balancing on the evaluable axis.

    Keeps every post-warm-up normal step [warmup, onset) and the same number
    of fault steps starting at `onset` (fewer if the run is shorter). Fault
    steps beyond that are dropped, so the two classes have equal weight
    without ever removing the alarm onset."""
    n_normal = onset - warmup
    if n_normal <= 0:
        raise ValueError(f"warmup={warmup} must be before onset={onset}")
    end = min(len(y_true), onset + n_normal)
    return list(y_true[warmup:end]), list(y_pred[warmup:end])


def compute_classification_stats(y_true, y_pred):
    """TP/FN/FP/TN, MCC and precision/recall/F1 on the (already per-sample
    balanced) per-timestep labels."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    mcc_d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (tp * tn - fp * fn) / (mcc_d**0.5) if mcc_d > 0 else 0.0

    if len(np.unique(y_true)) > 1:
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
    else:
        prec = rec = f1 = 0.0

    return tp, fn, fp, tn, mcc, float(prec), float(rec), float(f1)


def generate_report_table(per_fault_stats, train_stats):
    fault_rows = []
    normal_rows = []
    for f_type, stats in per_fault_stats.items():
        tr_count = train_stats["counts"].get(f_type, 0)
        tr_loss_val = train_stats["losses"].get(f_type, 0.0)
        tr_loss_str = f"{tr_loss_val:.4f}" if tr_count > 0 else "-"

        _tp, _fn, _fp, _tn, _mcc, _prec, _rec, _f1 = compute_classification_stats(
            stats["y_true"], stats["y_pred"]
        )
        avg_l = np.mean(stats["sample_nll"]) if stats["sample_nll"] else 0.0

        if f_type == "Normal":
            normal_rows.append(
                [
                    f_type,
                    tr_count,
                    tr_loss_str,
                    stats["count"],
                    _tp,
                    _fn,
                    _fp,
                    _tn,
                    f"{_mcc:.3f}",
                    f"{_f1:.3f}",
                    f"{_prec:.3f}",
                    f"{_rec:.3f}",
                    f"{avg_l:.4f}",
                ]
            )
            continue

        # Avg delay over detected samples only; Det Rate says how many were detected.
        avg_d = np.mean(stats["delays"]) if stats["delays"] else 0.0
        det_rate = np.mean(stats["detected"]) if stats["detected"] else 0.0
        fa_rate = np.mean(stats["fa_rate"]) if stats["fa_rate"] else 0.0

        ac1 = np.mean(stats["rca_ac1"]) if stats["rca_ac1"] else 0.0
        ac3 = np.mean(stats["rca_ac3"]) if stats["rca_ac3"] else 0.0
        ac5 = np.mean(stats["rca_ac5"]) if stats["rca_ac5"] else 0.0
        avg5 = np.mean(stats["rca_avg5"]) if stats["rca_avg5"] else 0.0
        # Triggered RCA over detected runs only; "-" when none was detected.
        def _trig(key):
            return f"{np.mean(stats[key]):.2f}" if stats[key] else "-"

        fault_rows.append(
            [
                f_type,
                tr_count,
                tr_loss_str,
                stats["count"],
                _tp,
                _fn,
                _fp,
                _tn,
                f"{_mcc:.3f}",
                f"{_f1:.3f}",
                f"{_prec:.3f}",
                f"{_rec:.3f}",
                f"{det_rate:.2f}",
                f"{fa_rate:.3f}",
                f"{avg_d:.2f}",
                f"{avg_l:.4f}",
                f"{ac1:.2f}",
                f"{ac3:.2f}",
                f"{ac5:.2f}",
                f"{avg5:.2f}",
                _trig("trig_ac1"),
                _trig("trig_ac3"),
                _trig("trig_ac5"),
                _trig("trig_avg5"),
            ]
        )
    return normal_rows, fault_rows


def generate_global_statistics(
    recon_losses_norm, y_det_true, y_det_pred, per_fault_stats
):
    """Dataset-level summary. RCA AC@k and Avg@5 are pooled over all fault
    cases, like RCAEval's "all faults" evaluator: AC@k = share of cases with
    the root cause in the top k, Avg@5 = mean of AC@1..AC@5. Triggered RCA is
    pooled over the detected fault cases only."""
    avg_rec_val = (
        float(np.mean(recon_losses_norm)) if len(recon_losses_norm) > 0 else 0.0
    )

    if y_det_true and any(v > 0 for v in y_det_true):
        ad_prec, ad_rec, ad_f1, _ = precision_recall_fscore_support(
            y_det_true, y_det_pred, average="binary", zero_division=0
        )
    else:
        ad_prec = ad_rec = ad_f1 = 0.0

    def _pool(key):
        vals = []
        for f_type, stats in per_fault_stats.items():
            if f_type != "Normal":
                vals.extend(stats[key])
        return vals

    def _mean(vals):
        return float(np.mean(vals)) if vals else 0.0

    rca_ac = [_mean(_pool(f"rca_ac{k}")) for k in range(1, TOP_K + 1)]
    # Triggered RCA is pooled over detected faults only; NaN when none was detected.
    trig_ac = [
        float(np.mean(_pool(f"trig_ac{k}"))) if _pool(f"trig_ac{k}") else float("nan")
        for k in range(1, TOP_K + 1)
    ]

    return {
        "avg_rec_val": avg_rec_val,
        "ad_f1": float(ad_f1),
        "ad_prec": float(ad_prec),
        "ad_rec": float(ad_rec),
        "avg_delay_steps": _mean(_pool("delays")),
        "det_rate": _mean(_pool("detected")),
        "fa_rate": _mean(_pool("fa_rate")),
        "rca_ac": rca_ac,
        "rca_avg5": float(np.mean(rca_ac)),
        "trig_ac": trig_ac,
        "trig_avg5": float(np.mean(trig_ac)),
    }
