"""Service-local adaptation experiment.

Train all node models on the original data, then change one service X (a root cause
of some test run) in all splits and compare:
  distribution shift of X's telemetry (see SHIFTS):
      original | frozen (old models) | local (retrain only X) | full (retrain all)
  feature change (drop a random drop_frac of X's features):
      original | frozen (old models, dropped features filled with their training mean) | local (new X model on the kept features)
Retraining uses the normal pre-fault steps only, like the original training.
--method zscore runs the same experiment for the zscore baseline (baselines/forecast,
raw telemetry): "training" fits per-node mean/std, local retraining refits only X.
The coordinator (detection + RCA scoring) is unchanged; its threshold is
recalibrated on the (changed) val runs, as in every evaluation.

Usage (repo root):
    python scripts/service_adaptation.py --method splitrca --config configs/re2-ob.yaml \
        --seed_index 0 --n_services 5 --drop_frac 0.5 --shifts smooth noise seasonal spikes feature
Rows are appended to <outbase>/service_adaptation/<data_group>/results.csv.
"""

import argparse
import copy
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import main
from model.setup import prepare_datasets, setup_devices
from model.training import run_env
from baselines.forecast.setup import setup_forecast
from preprocess.misc import collate_sequence
from utils.utils import discover_dataset_dir


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def load_data(args):
    dirs = discover_dataset_dir(
        data_group=args.data_group, preprocessed_data_dir=Path(args.processed_dir)
    )
    if len(dirs) != 1:
        raise ValueError(f"Expected one dataset for {args.data_group}, found {dirs}")
    data = prepare_datasets(
        dataset=dirs[0],
        batch_size=args.batch_size,
        seed=args.split_seed,
        train_ratio=args.split_ratio,
        use_logs=args.use_logs,
        use_traces=args.use_traces,
        use_metrics=args.use_metrics,
        from_cache=args.from_cache,
        input_freq=args.input_freq,
        exclude_features=args.exclude_features,
        normalization_window_size=args.normalization_window_size,
        normalization=args.normalization,
        baseline_window=args.baseline_window,
        spread_floor_frac=args.spread_floor_frac,
        normalization_use_run_correction=args.normalization_use_run_correction,
        normalization_use_train_global=args.normalization_use_train_global,
        normalization_use_asinh=args.normalization_use_asinh,
    )
    (name,) = data.keys()
    return name, data[name]


def changed_loaders(loaders, change):
    """Copy of the split loaders with change(sample) applied in place to a copy of every run."""
    out = {"split_report": loaders["split_report"]}
    train_runs = [copy.deepcopy(s) for s in loaders["train"].dataset]
    for s in train_runs:
        change(s)
    out["train"] = DataLoader(train_runs, batch_size=1, shuffle=True, collate_fn=collate_sequence)
    out["train_eval"] = DataLoader(train_runs, batch_size=1, shuffle=False, collate_fn=collate_sequence)
    for split in ("val", "test"):
        runs = [copy.deepcopy(s) for s in loaders[split].dataset]
        for s in runs:
            change(s)
        out[split] = DataLoader(runs, batch_size=1, shuffle=False, collate_fn=collate_sequence)
    return out


# Distribution shifts of one service's [T, F] series. Amplitudes are in units of each
# feature's std over the run's pre-fault steps (sd), so they work on raw and normalized data.
SEASONAL_PERIOD = 300  # steps
SPIKE_RATE, SPIKE_LEN = 0.005, 10  # burst starts per step, burst length in steps


def smooth(x, sd, gen):
    """Slower dynamics (e.g. added caching/batching): x'_t = 0.5 x_t + 0.5 x_{t-1}."""
    return 0.5 * x + 0.5 * torch.cat([x[:1], x[:-1]])


def noise(x, sd, gen):
    """Noisier service (new version with more contention/GC jitter): + N(0, (2 sd)^2)."""
    return x + 2.0 * sd * torch.randn(x.shape, generator=gen)


def seasonal(x, sd, gen):
    """New periodic workload (cron/batch job): + 2 sd sin(2 pi t / SEASONAL_PERIOD + phase_f)."""
    t = torch.arange(x.shape[0], dtype=x.dtype).unsqueeze(1)
    phase = 2 * torch.pi * torch.rand(x.shape[1], generator=gen)
    return x + 2.0 * sd * torch.sin(2 * torch.pi * t / SEASONAL_PERIOD + phase)


def spikes(x, sd, gen):
    """Sporadic bursts (retry storms, batch jobs): SPIKE_LEN-step bursts of +5 sd."""
    starts = (torch.rand(x.shape[0], generator=gen) < SPIKE_RATE).to(x.dtype)
    burst = torch.nn.functional.conv1d(
        starts.view(1, 1, -1), torch.ones(1, 1, SPIKE_LEN, dtype=x.dtype), padding=SPIKE_LEN - 1
    ).view(-1)[: x.shape[0]].clamp(max=1.0)
    return x + 5.0 * sd * burst.unsqueeze(1)


SHIFTS = {"smooth": smooth, "noise": noise, "seasonal": seasonal, "spikes": spikes}


def distribution_shift(node, shift, seed):
    """Apply SHIFTS[shift] to all features of `node`; same random draws for the same seed."""
    gen = torch.Generator().manual_seed(seed)

    def change(sample):
        if node not in sample.node_info:
            return
        i = sample.node_info[node][0]
        onset = (sample.y.view(-1) == 1).nonzero(as_tuple=True)[0][0].item()
        x = sample.x[:, i].cpu()
        sd = x[:onset].std(dim=0)
        sample.x[:, i] = SHIFTS[shift](x, sd, gen).to(sample.x.device, sample.x.dtype)
    return change


def drop_features(node, dropped, fill, remove_from_mask):
    """Set `dropped` features of `node` to their training mean `fill` (a missing metric
    imputed by its mean); remove_from_mask also hides them from the node model."""
    def change(sample):
        if node not in sample.node_info:
            return
        i = sample.node_info[node][0]
        sample.x[:, i, dropped] = fill.to(sample.x.dtype)
        if remove_from_mask:
            sample.node_feature_mask[i, dropped] = False
    return change


def build_client(args, name, loaders):
    setup_fn = setup_forecast if args.method == "zscore" else setup_devices
    clients, server, _ = setup_fn({name: loaders}, args)
    return clients[0], server


def get_state(client):
    """Per-node fitted state: model weights (splitrca) or (mean, std) (zscore)."""
    if client.args.method == "zscore":
        return {n: tuple(t.detach().cpu().clone() for t in ms) for n, ms in client.fitted.items()}
    return {n: {k: v.detach().cpu().clone() for k, v in sd.items()}
            for n, sd in client.get_public_weights().items()}


def set_state(client, state):
    if client.args.method == "zscore":
        dev = client.args.device
        client.fitted = {n: tuple(t.to(dev) for t in ms) for n, ms in state.items()}
    else:
        client.set_public_weights(state)


def state_size(state, node):
    """Number of fitted values (parameters or mean/std entries) of one node."""
    values = state[node].values() if isinstance(state[node], dict) else state[node]
    return sum(v.numel() for v in values)


def test_metrics(client, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    r = client.evaluate(
        loader_name="test",
        log_file=f"{out_dir}/test_log.txt",
        csv_file=f"{out_dir}/evaluation_details.csv",
        save_dir=out_dir,
    )
    return {
        "ad_f1": r["ad_f1_score"], "det_rate": r["det_rate"], "fa_rate": r["fa_rate"],
        "ac1": r["rca_acc"][0], "ac3": r["rca_acc"][2], "avg5": r["rca_avg5"],
    }


def train_and_test(args, name, loaders, out_dir, init_weights=None, train_nodes=None):
    """Build fresh models, optionally load init_weights for all nodes but train_nodes,
    train (only train_nodes if given) and test. Returns (client, metrics, train seconds)."""
    seed_all(args.seed)
    client, server = build_client(args, name, loaders)
    if train_nodes is not None and args.method == "splitrca":
        set_state(client, {n: w for n, w in init_weights.items() if n not in train_nodes})
        client.train_nodes = set(train_nodes)
    train_time = 0.0
    original_train = client.train

    def timed_train(local_epoch):
        nonlocal train_time
        start = time.perf_counter()
        original_train(local_epoch)
        train_time += time.perf_counter() - start

    client.train = timed_train
    run_env([client], server, args.num_rounds, args.local_epoch, args, out_dir=out_dir, dataset=name)
    if train_nodes is not None and args.method == "zscore":
        # zscore fits every node at once (in milliseconds); keep the original fit of the others.
        state = get_state(client)
        state.update({n: s for n, s in init_weights.items() if n not in train_nodes})
        set_state(client, state)
    return client, test_metrics(client, out_dir), train_time


def frozen_test(args, name, loaders, state, out_dir):
    client, _ = build_client(args, name, loaders)
    set_state(client, state)
    return test_metrics(client, out_dir)


def check_unchanged(client, state, changed_node):
    """Raise unless every node other than changed_node is bit-for-bit the original."""
    new = get_state(client)
    for n in state:
        if n == changed_node:
            continue
        old_vals = state[n].values() if isinstance(state[n], dict) else state[n]
        new_vals = new[n].values() if isinstance(new[n], dict) else new[n]
        if not all(torch.equal(a, b) for a, b in zip(old_vals, new_vals)):
            raise RuntimeError(f"Frozen node {n} changed during local adaptation")


def main_experiment():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--method", required=True, choices=["splitrca", "zscore"])
    own.add_argument("--seed_index", type=int, required=True, help="model seed = config seed + seed_index")
    own.add_argument("--n_services", type=int, required=True)
    own.add_argument("--drop_frac", type=float, required=True)
    own.add_argument("--shifts", nargs="+", required=True, choices=list(SHIFTS) + ["feature"])
    own_args, rest = own.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = main.parse_args()

    # Same split for every seed; the seed only changes model init / training order.
    args.split_seed = args.seed
    args.seed = args.seed + own_args.seed_index
    # Model selection on val reconstruction only; the test evaluation is done here.
    args.test = False
    args.eval_mode = "recon"
    args.eval_train = False
    args.save_pickles = False
    if args.enable_fl or args.load_weights:
        raise ValueError("service_adaptation needs enable_fl=false and no load_weights")
    args.method = own_args.method
    if args.method == "zscore":
        # As baselines/forecast/run.py: raw telemetry, warm-up-referenced detection score.
        args.forecaster = "zscore"
        args.ad_warmup_reference = True
        args.normalization = "none"

    root = Path(args.outbase) / "service_adaptation" / args.data_group_name
    run_root = root / args.method / f"seed{args.seed}"
    results_csv = root / "results.csv"
    os.makedirs(run_root, exist_ok=True)

    name, loaders = load_data(args)
    rows = []

    def record(service, experiment, condition, metrics, retrained, train_sec, param_frac):
        row = {"dataset": name, "method": args.method, "seed": args.seed, "service": service, "experiment": experiment,
               "condition": condition, "models_retrained": retrained,
               "param_frac_retrained": param_frac, "train_sec": train_sec, **metrics}
        print(f"  >> {row}")
        rows.append(row)
        pd.DataFrame([row]).to_csv(results_csv, mode="a", header=not results_csv.exists(), index=False)

    # 1. Original system.
    base_client, base_m, base_sec = train_and_test(args, name, loaders, str(run_root / "original"))
    base_w = get_state(base_client)
    total_params = sum(state_size(base_w, n) for n in base_w)
    n_models = len(base_w)
    record("-", "-", "original", base_m, n_models, base_sec, 1.0)

    # Same services for every seed: root causes of the test runs (a change elsewhere
    # cannot move AC@k); feature change needs >= 2 features to drop one.
    test_root_causes = {s.root_cause for s in loaders["test"].dataset}
    candidates = sorted(n for n in base_client.node_registry
                        if n in test_root_causes and len(base_client.node_feature_indices[n]) >= 2)
    if len(candidates) < own_args.n_services:
        raise ValueError(f"Only {len(candidates)} test root-cause services available: {candidates}")
    rng = random.Random(args.split_seed)
    services = rng.sample(candidates, own_args.n_services)
    print(f"Services to change: {services}")

    for svc in services:
        svc_dir = run_root / svc
        frac = state_size(base_w, svc) / total_params

        # 2. Distribution shifts.
        for shift in [sh for sh in own_args.shifts if sh in SHIFTS]:
            shifted = changed_loaders(loaders, distribution_shift(svc, shift, args.split_seed))
            record(svc, shift, "original", base_m, 0, 0.0, 0.0)
            record(svc, shift, "frozen",
                   frozen_test(args, name, shifted, base_w, str(svc_dir / f"{shift}_frozen")), 0, 0.0, 0.0)
            local_client, m, sec = train_and_test(args, name, shifted, str(svc_dir / f"{shift}_local"),
                                                  init_weights=base_w, train_nodes=[svc])
            check_unchanged(local_client, base_w, svc)
            record(svc, shift, "local", m, 1, sec, frac)
            _, m, sec = train_and_test(args, name, shifted, str(svc_dir / f"{shift}_full"))
            record(svc, shift, "full", m, n_models, sec, 1.0)
            del shifted, local_client

        # 3. Feature-set change.
        if "feature" not in own_args.shifts:
            continue
        feats = base_client.node_feature_indices[svc]
        n_drop = max(1, min(len(feats) - 1, round(own_args.drop_frac * len(feats))))
        dropped = sorted(rng.sample(feats, n_drop))
        print(f"  {svc}: dropping {n_drop}/{len(feats)} features")
        record(svc, "feature", "original", base_m, 0, 0.0, 0.0)
        if args.method == "zscore":
            fill = base_w[svc][0][[feats.index(f) for f in dropped]]
        else:
            fill = torch.zeros(len(dropped))  # the normalized input has training mean ~0
        mean_filled = changed_loaders(loaders, drop_features(svc, dropped, fill, remove_from_mask=False))
        record(svc, "feature", "frozen",
               frozen_test(args, name, mean_filled, base_w, str(svc_dir / "feature_frozen")), 0, 0.0, 0.0)
        del mean_filled
        removed = changed_loaders(loaders, drop_features(svc, dropped, fill, remove_from_mask=True))
        local_client, m, sec = train_and_test(args, name, removed, str(svc_dir / "feature_local"),
                                              init_weights=base_w, train_nodes=[svc])
        check_unchanged(local_client, base_w, svc)
        new_w = get_state(local_client)
        new_frac = state_size(new_w, svc) / sum(state_size(new_w, n) for n in new_w)
        record(svc, "feature", "local", m, 1, sec, new_frac)
        del removed, local_client

    df = pd.DataFrame(rows)
    df = df[df.experiment != "-"]
    print("\n=== Summary (mean over services, this seed) ===")
    print(df.groupby(["experiment", "condition"])[["ad_f1", "ac1", "avg5", "train_sec", "param_frac_retrained"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main_experiment()
