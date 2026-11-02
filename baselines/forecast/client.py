"""Non-learned / simple forecaster baselines of splitrca.

The per-node LSTM is replaced by a simple rule; everything downstream
(detection threshold, per-step alarms, RCA scoring, trace PageRank, reports)
is the unchanged RCAClient.evaluate(), which only consumes infer()'s records.

    last_value     : x[t] = x[t-1].
    moving_average : x[t] = mean of the previous window_size steps (the LSTM's input window).
    drift          : x[t] = x[t-1] + mean step of the input window (linear trend).
    ewma           : x[t] = exponentially weighted mean of the input window (ewma_alpha).
    ar             : x[t] = per-feature linear AR(ar_lags) + intercept, least squares
                     on the normal training data of the node.
    zscore         : no forecast; every (node, feature) is standardized with the
                     mean/std of that node's normal training data and predicted as
                     0, so the error is the squared z-score.

All methods run on the raw telemetry (run.py sets normalization=none) and
score the same evaluable steps as the LSTM (steps window_size..T-1).
"""

import math

import torch

from model.client import RCAClient, present_in_run

FORECASTERS = ("last_value", "moving_average", "drift", "ewma", "ar", "zscore")


class ForecastBaselineClient(RCAClient):
    def __init__(
        self,
        forecaster,
        client_id,
        client_name,
        train_size,
        dataLoader,
        node_registry,
        args,
        split_report,
        node_feature_indices,
    ):
        if forecaster not in FORECASTERS:
            raise ValueError(f"forecaster must be one of {FORECASTERS}, got {forecaster!r}")
        if args.horizon != 1:
            raise ValueError(f"Forecast baselines support horizon=1 only, got {args.horizon}")
        if forecaster == "ewma" and not 0.0 < args.ewma_alpha <= 1.0:
            raise ValueError(f"ewma_alpha must be in (0, 1], got {args.ewma_alpha}")
        if forecaster == "ar" and not 1 <= args.ar_lags <= args.window_size:
            raise ValueError(f"ar_lags must be in [1, window_size], got {args.ar_lags}")
        missing = [n for n in node_registry if n not in node_feature_indices]
        if missing:
            raise ValueError(f"No feature indices for registry node(s): {missing}")
        # No learned models: node_models / optimizers stay empty, so run_env
        # has no weights to select or restore.
        super().__init__(
            {},
            client_id,
            client_name,
            train_size,
            dataLoader,
            {},
            node_registry,
            args,
            split_report=split_report,
            node_feature_indices=node_feature_indices,
        )
        self.forecaster = forecaster
        self.fitted = None  # zscore: {node: (mean, std)}; ar: {node: coef [F_n, lags + 1]}

    def _normal_train_series(self):
        """{node: [[T_i, F_n] normal segment of every training run]} (same x[: t_f - 10] as the LSTM)."""
        parts = {name: [] for name in self.node_registry}
        for sample in self.dataLoader["train"]:
            sample = sample[0]
            fault_idx = (sample.y == 1).nonzero(as_tuple=True)[0]
            if fault_idx.numel() == 0:
                raise RuntimeError(f"No injection point for the sample {sample.run}")
            normal = sample.x[: fault_idx[0].item() - 10]
            for name in self.node_registry:
                if present_in_run(sample, name, self.node_feature_indices[name]):
                    idx = sample.node_info[name][0]
                    parts[name].append(normal[:, idx, self.node_feature_indices[name]])
        for name, p in parts.items():
            if not p:
                raise ValueError(f"Node {name} has no normal training data")
        return parts

    def train(self, local_epoch):
        """Fit the zscore statistics or the AR coefficients once; the other methods have nothing to fit."""
        if self.forecaster not in ("zscore", "ar") or self.fitted is not None:
            return
        parts = self._normal_train_series()
        self.fitted = {}
        for name, p in parts.items():
            if self.forecaster == "zscore":
                data = torch.cat(p).to(self.args.device)
                std = data.std(dim=0).clamp_min(float(self.args.z_std_floor))
                self.fitted[name] = (data.mean(dim=0), std)
                continue
            # AR: float64 on CPU, raw values reach 1e9; gelsd handles constant features.
            lags = int(self.args.ar_lags)
            X = torch.cat([s.double().unfold(0, lags, 1)[:-1] for s in p])  # [n, F, lags]
            y = torch.cat([s.double()[lags:] for s in p])  # [n, F]
            X = torch.cat([X, torch.ones_like(X[..., :1])], dim=-1).permute(1, 0, 2)  # [F, n, lags + 1]
            coef = torch.linalg.lstsq(X, y.T.unsqueeze(-1), driver="gelsd").solution
            self.fitted[name] = coef.squeeze(-1).float().to(self.args.device)  # [F, lags + 1]

    def _predict(self, name, x):
        """[T, F] node series -> [T - window_size, F] prediction of x[window_size:]."""
        w = self.args.window_size
        if self.forecaster == "last_value":
            return x[w - 1 : -1]
        if self.forecaster == "zscore":
            return torch.zeros_like(x[w:])  # x is already standardized
        if self.forecaster == "ar":
            lags = int(self.args.ar_lags)
            coef = self.fitted[name]
            lag_windows = x.unfold(0, lags, 1)[w - lags : -1]  # [T - w, F, lags]
            return (lag_windows * coef[:, :lags]).sum(dim=-1) + coef[:, lags]
        # Window i covers x[i : i + w] (last element most recent) and predicts x[i + w].
        windows = x.unfold(0, w, 1)[:-1]  # [T - w, F, w]
        if self.forecaster == "moving_average":
            return windows.mean(dim=-1)
        if self.forecaster == "drift":
            slope = (windows[..., -1] - windows[..., 0]) / max(w - 1, 1)
            return windows[..., -1] + slope
        # ewma: weight alpha * (1 - alpha)^age, normalized over the window.
        alpha = float(self.args.ewma_alpha)
        age = torch.arange(w - 1, -1, -1, device=x.device, dtype=x.dtype)
        weights = alpha * (1 - alpha) ** age
        return (windows * (weights / weights.sum())).sum(dim=-1)

    def _ad_score(self, feature_err, feature_mask, warmup):
        """With ad_warmup_reference=False: node score = max over its features of |error|,
        without subtracting the run's warm-up mean (for zscore: max |z|)."""
        if self.args.ad_warmup_reference:
            return super()._ad_score(feature_err, feature_mask, warmup)
        err = feature_err.sqrt().masked_fill(~feature_mask.unsqueeze(0), -math.inf)
        return err.max(dim=2).values

    def infer(self, loader_name="val", sample_indices=None):
        """Same records as RCAClient.infer(), from the simple forecaster."""
        if self.forecaster in ("zscore", "ar") and self.fitted is None:
            raise RuntimeError(f"{self.forecaster} baseline: train() must run before infer()")
        device = self.args.device
        window_size = self.args.window_size
        num_registry = len(self.node_registry)
        for sample_idx, sample in enumerate(self.dataLoader[loader_name]):
            if not sample:
                continue
            if sample_indices is not None and sample_idx not in sample_indices:
                continue
            sample = sample[0]
            seq = sample.x.to(device)
            fault_idx = (sample.y == 1).nonzero(as_tuple=True)[0]
            if fault_idx.numel() == 0:
                raise RuntimeError(f"No injection point for the sample {sample.run}")
            t_fault = fault_idx[0].item()
            node_info = sample.node_info
            if self.forecaster == "zscore":
                seq = seq.clone()
                for name, (mean, std) in self.fitted.items():
                    if name in node_info:
                        feat_idx = self.node_feature_indices[name]
                        idx = node_info[name][0]
                        seq[:, idx, feat_idx] = (seq[:, idx, feat_idx] - mean) / std

            usable_len = seq.shape[0] - window_size
            num_features = seq.shape[2]
            mu_h = torch.zeros((usable_len, num_registry, num_features), device=device)
            per_step_nll = torch.zeros((usable_len, num_registry), device=device)
            present = torch.zeros(num_registry, dtype=torch.bool)
            for reg_idx, name in enumerate(self.node_registry):
                feat_idx = self.node_feature_indices[name]
                if not present_in_run(sample, name, feat_idx):
                    continue
                present[reg_idx] = True
                x = seq[:, node_info[name][0], feat_idx]
                mu = self._predict(name, x)
                mu_h[:, reg_idx, feat_idx] = mu
                # Same per-step score as DeterministicMethod: MSE over features.
                per_step_nll[:, reg_idx] = ((mu - x[window_size:]) ** 2).mean(dim=1)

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
                "mu_full": mu_h.unsqueeze(2),
                "extra_h": {},
            }
