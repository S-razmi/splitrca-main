#!/usr/bin/env python3
"""Can the per-node LSTM be replaced by a forecaster that needs no training?

Every variant replaces only the next-step forecast. The input normalization, detection and RCA
(RCAClient.evaluate) are the ones of the config, the same for every variant and dataset.
Each CV fold is loaded once and every variant is evaluated on its test split.

Variants (x = one node's normalized series, w = window_size):
  rules, nothing fitted
    zero       0, the level of the normal training data (same as --model zscore)
    last       x[t-1]
    mean       mean of the last w steps
    median     median of the last w steps
    ewma_A     exponentially weighted mean of the last w steps, weight A on the newest
    drift      x[t-1] + mean step of the last w steps
    run_start  mean of the run's first w steps, kept fixed for the whole run
  closed-form least squares on the node's normal training data, no gradient steps
    ar_P       per feature: P last values + intercept
    blend      per feature: last value, mean of the last w steps + intercept
    var_1      all features of the node at t-1 -> all features at t, ridge 1.0
  reference
    lstm            trained as in main.py (local_epoch epochs)
    lstm_untrained  the same network with its random initial weights

    python scripts/forecaster_study.py --config configs/re2-ob.yaml --folds 0 1 2 --variants zero last lstm

Results: <outbase>/forecaster_study/<data_group>/<variant>/fold<k>/
         metrics_<dataset>.json, evaluation_details.csv, log.txt
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import parse_args
from model.client import RCAClient, present_in_run
from model.setup import (
    collect_all_nodes,
    collect_node_feature_indices,
    prepare_datasets,
    setup_devices,
    validate_node_feature_availability,
)
from utils.utils import discover_dataset_dir

RULES = ("zero", "last", "mean", "median", "ewma", "drift", "run_start")
FITTED = ("ar", "blend", "var")
VAR_RIDGE = 1.0


def parse_variant(variant):
    """'ewma_0.3' -> ('ewma', 0.3); 'ar_3' -> ('ar', 3); 'mean' -> ('mean', None)."""
    kind, _, value = variant.partition("_")
    if kind == "ewma":
        return kind, float(value)
    if kind in ("ar", "var"):
        return kind, int(value)
    if variant in RULES or variant in FITTED:
        return variant, None
    raise ValueError(f"Unknown variant {variant!r}")


class RuleClient(RCAClient):
    """RCAClient whose forecast is a fixed rule or a closed-form linear fit; evaluate() is unchanged."""

    def __init__(self, variant, name, dataloaders, node_registry, node_feature_indices, args, split_report):
        super().__init__(
            {}, 0, name, len(node_registry), dataloaders, {}, node_registry, args,
            split_report=split_report, node_feature_indices=node_feature_indices,
        )
        self.kind, self.param = parse_variant(variant)
        w = int(args.window_size)
        if self.kind == "ewma" and not 0.0 < self.param <= 1.0:
            raise ValueError(f"ewma weight must be in (0, 1], got {self.param}")
        if self.kind == "ar" and not 1 <= self.param <= w:
            raise ValueError(f"ar lags must be in [1, window_size={w}], got {self.param}")
        if self.kind == "var" and self.param != 1:
            raise ValueError(f"only var_1 is implemented, got var_{self.param}")
        self.coef = None  # ar / blend: {node: [F, k + 1]}; var: {node: [F + 1, F]}

    def _regressors(self, windows):
        """[n, F, w] windows -> [n, F, k] inputs of the per-feature linear model (ar, blend)."""
        if self.kind == "ar":
            return windows[..., -self.param:]
        return torch.stack([windows[..., -1], windows.mean(dim=-1)], dim=-1)

    def fit(self):
        """Least squares on the normal part x[: t_fault - 10] of the training runs (the LSTM's training data)."""
        if self.kind not in FITTED:
            return
        w = int(self.args.window_size)
        self.coef = {}
        for name in self.node_registry:
            feat = self.node_feature_indices[name]
            if not feat:
                continue  # a node without features is never present
            inputs, targets = [], []
            for sample in self.dataLoader["train_eval"]:
                sample = sample[0]
                if not present_in_run(sample, name, feat):
                    continue
                t_fault = (sample.y == 1).nonzero(as_tuple=True)[0][0].item()
                x = sample.x[: t_fault - 10, sample.node_info[name][0], feat].double()
                windows = x.unfold(0, w, 1)[:-1]  # window i = x[i : i + w], target x[i + w]
                inputs.append(windows[..., -1] if self.kind == "var" else self._regressors(windows))
                targets.append(x[w:])
            if not inputs:
                raise ValueError(f"Node {name} has no normal training data")
            X, Y = torch.cat(inputs), torch.cat(targets)
            if self.kind == "var":
                A = torch.cat([X, torch.ones_like(X[:, :1])], dim=1)  # [n, F + 1]
                gram = A.T @ A + VAR_RIDGE * torch.eye(A.shape[1], dtype=A.dtype)
                coef = torch.linalg.solve(gram, A.T @ Y)  # [F + 1, F]
            else:
                A = torch.cat([X, torch.ones_like(X[..., :1])], dim=-1).permute(1, 0, 2)  # [F, n, k + 1]
                # gelsd: minimum-norm solution, also for constant features
                coef = torch.linalg.lstsq(A, Y.T.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
            self.coef[name] = coef.float().to(self.args.device)

    def _predict(self, name, x):
        """[T, F] node series -> [T - w, F] forecast of x[w:]."""
        w = int(self.args.window_size)
        kind = self.kind
        if kind == "zero":
            return torch.zeros_like(x[w:])
        if kind == "last":
            return x[w - 1 : -1]
        if kind == "run_start":
            return x[:w].mean(dim=0).expand(x.shape[0] - w, -1)
        windows = x.unfold(0, w, 1)[:-1]  # [T - w, F, w], newest value last
        if kind == "mean":
            return windows.mean(dim=-1)
        if kind == "median":
            return windows.median(dim=-1).values
        if kind == "drift":
            return windows[..., -1] + (windows[..., -1] - windows[..., 0]) / (w - 1)
        if kind == "ewma":
            age = torch.arange(w - 1, -1, -1, device=x.device, dtype=x.dtype)
            weights = (1 - self.param) ** age
            return (windows * (weights / weights.sum())).sum(dim=-1)
        coef = self.coef[name]
        if kind == "var":
            return windows[..., -1] @ coef[:-1] + coef[-1]
        return (self._regressors(windows) * coef[:, :-1]).sum(dim=-1) + coef[:, -1]

    def infer(self, loader_name="val", sample_indices=None):
        """Same records as RCAClient.infer(), with the forecast of _predict()."""
        device = self.args.device
        w = int(self.args.window_size)
        N = len(self.node_registry)
        for sample_idx, sample in enumerate(self.dataLoader[loader_name]):
            if sample_indices is not None and sample_idx not in sample_indices:
                continue
            sample = sample[0]
            seq = sample.x.to(device)
            t_fault = (sample.y == 1).nonzero(as_tuple=True)[0][0].item()
            mu_h = torch.zeros((seq.shape[0] - w, N, seq.shape[2]), device=device)
            per_step_nll = torch.zeros((seq.shape[0] - w, N), device=device)
            present = torch.zeros(N, dtype=torch.bool)
            for reg_idx, name in enumerate(self.node_registry):
                feat = self.node_feature_indices[name]
                if not present_in_run(sample, name, feat):
                    continue
                present[reg_idx] = True
                x = seq[:, sample.node_info[name][0], feat]
                mu = self._predict(name, x)
                mu_h[:, reg_idx, feat] = mu
                per_step_nll[:, reg_idx] = ((mu - x[w:]) ** 2).mean(dim=1)  # as DeterministicMethod
            yield {
                "sample_idx": sample_idx,
                "sample": sample,
                "seq": seq,
                "t_fault": t_fault,
                "onset_gt": t_fault - w,
                "node_info": sample.node_info,
                "present": present,
                "per_step_nll": per_step_nll.cpu(),
                "mu_h": mu_h,
                "mu_full": mu_h.unsqueeze(2),
                "extra_h": {},
            }


def build_client(variant, data, args):
    """Client of one dataset for one variant, fitted / trained and ready for evaluate()."""
    (name, loaders), = data.items()
    if variant in ("lstm", "lstm_untrained"):
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        clients, _, _ = setup_devices(data, args)
        if variant == "lstm":
            clients[0].train(args.local_epoch)
        return clients[0]
    loaders = dict(loaders)
    split_report = loaders.pop("split_report")
    node_registry = collect_all_nodes(loaders["train"])
    node_feature_indices = collect_node_feature_indices(
        loaders["train"], require_every_case=args.features_in_every_case
    )
    if args.features_in_every_case:
        for split in ("val", "test"):
            validate_node_feature_availability(loaders[split], node_feature_indices, split)
    client = RuleClient(variant, name, loaders, node_registry, node_feature_indices, args, split_report)
    client.fit()
    return client


def main():
    # Not config keys: taken off argv before main.parse_args().
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--variants", nargs="+", required=True)
    pre.add_argument("--folds", nargs="+", type=int, required=True)
    study, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = parse_args()

    if not args.cross_validation:
        raise ValueError("forecaster_study runs on the cross-validation folds; set cross_validation=true")
    if args.horizon != 1:
        raise ValueError(f"forecaster_study supports horizon=1 only, got {args.horizon}")
    for v in study.variants:
        if v not in ("lstm", "lstm_untrained"):
            parse_variant(v)
    args.model = "lstm"  # reference network; the rule variants use only its error definition (MSE)
    args.save_pickles = False
    args.save_agent_inputs = False
    root = Path(args.outbase) / "forecaster_study" / args.data_group_name
    dataset_dirs = discover_dataset_dir(args.data_group, Path(args.processed_dir))

    for fold in study.folds:
        for dataset_dir in dataset_dirs:
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            data = prepare_datasets(
                dataset_dir, args, seed=args.seed, cv_fold=fold, exclude_features=args.exclude_features
            )
            for variant in study.variants:
                out = root / variant / f"fold{fold}"
                metrics_file = out / f"metrics_{dataset_dir.name}.json"
                if metrics_file.exists():
                    raise FileExistsError(f"{metrics_file} exists; remove {out} to run it again")
                out.mkdir(parents=True, exist_ok=True)
                print(f"\n=== {dataset_dir.name} fold {fold}: {variant} ===", flush=True)
                start = time.perf_counter()
                client = build_client(variant, data, args)
                fit_seconds = time.perf_counter() - start
                res = client.evaluate(
                    "test", log_file=str(out / "log.txt"), csv_file=str(out / "evaluation_details.csv"),
                    save_dir=str(out),  # writes forecast_quality_<dataset>_test.csv (nothing else: save_pickles is off)
                )
                res.pop("per_node_val_loss")
                res.update(
                    variant=variant, dataset=dataset_dir.name, fold=fold,
                    n_test=len(client.dataLoader["test"]), fit_seconds=fit_seconds,
                    eval_seconds=time.perf_counter() - start - fit_seconds,
                )
                metrics_file.write_text(json.dumps(res, indent=2))
                print(f"    AD F1 {res['ad_f1_score']:.3f}  det {res['det_rate']:.3f}  FA {res['fa_rate']:.3f}  "
                      f"AC@1 {res['rca_acc'][0]:.3f}  Avg@5 {res['rca_avg5']:.3f}  trig Avg@5 {res['trig_avg5']:.3f}  "
                      f"({fit_seconds:.0f} s fit, {res['eval_seconds']:.0f} s eval)", flush=True)


if __name__ == "__main__":
    main()
