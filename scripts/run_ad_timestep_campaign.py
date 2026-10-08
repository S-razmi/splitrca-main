#!/usr/bin/env python3
"""Five-repeat, three-fold AD campaign with saved per-second predictions.

Each ``run`` invocation handles one dataset/method/repeat/fold. The companion
Slurm array launches all 180 independent combinations. This runner uses the
baseline checkout's exact case windows, grids and detectors. Injection times
are read only by the window builder, calibration normal-slice builder and
evaluator; the detector always receives ``inject_time=None``.

The main metrics use the detector's per-step signal. For UniBCP, its one
offline changepoint marks the start of the changed regime. ``y_pred_latched``
is saved separately to reproduce the older first-alarm baseline reports.
UniBCP has no native pointwise anomaly score, so its score/threshold columns
are empty while its per-second predictions and labels are fully saved.
"""

from __future__ import annotations

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from ad_timestep_series import assert_first_alarm_matches, detector_series

METHODS = ("unibcp", "birch", "ccm_tad", "nsigma")
DATASETS = ("re2-ob", "re2-tt", "rcabench")
REPEATS = 5
FOLDS = 3
BASE_SEED = 123
EVAL_ROWS = {"re2-ob": 600, "re2-tt": 600, "rcabench": 240}
STEP_COLUMNS = ("dataset", "method", "seed", "fold", "case", "time", "y_true",
                "y_pred", "y_pred_latched", "anomaly_score", "threshold")
COUNT_COLUMNS = ("tp_steps", "fp_steps", "fn_steps", "tn_steps")


def baseline_api(root: Path):
    entry = root / "ad_baselines" / "run_ad.py"
    if not entry.is_file():
        raise FileNotFoundError(f"baseline runner missing: {entry}")
    sys.path.insert(0, str(entry.parent))
    import run_ad as baseline
    from ad_methods import birch, ccm_tad, unibcp
    return baseline, {"birch": birch, "ccm_tad": ccm_tad, "unibcp": unibcp}


def case_key(case: dict) -> str:
    return f"{case['service']}_{case['fault']}_{case['run']}"


def strict_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def source_fingerprint(baseline_root: Path, method: str) -> str:
    relative = [Path("ad_baselines") / name for name in ("run_ad.py", "ad_data.py", "ad_grids.py")]
    relative.append(Path("ad_baselines") / "ad_methods" / f"{method}.py")
    if method == "ccm_tad":
        upstream = Path("ad_baselines/third_party/CCM_TAD_upstream")
        relative.extend(sorted(path.relative_to(baseline_root) for path in
                               (baseline_root / upstream).rglob("*.py")))
    digest = hashlib.sha256()
    for name in relative:
        path = baseline_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(str(name).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def split_cases(baseline, args):
    folds = strict_json(args.folds_file)
    if folds["dataset"] != args.dataset:
        raise ValueError(f"{args.folds_file} is for {folds['dataset']}, not {args.dataset}")
    cases = baseline.dataset_cases(args.dataset, args.dataset_root, args.split_manifest,
                                   allow_partial=False)
    by_key = {case_key(case): case for case in cases}
    if len(by_key) != len(cases):
        raise ValueError("duplicate dataset case keys")
    partition = folds["partition"]
    excluded = folds["excluded"]
    if set(partition) & set(excluded):
        raise ValueError("fold manifest both includes and excludes a case")
    if set(partition) | set(excluded) != set(by_key):
        raise ValueError(f"fold manifest and dataset differ: missing={sorted(set(by_key) - set(partition) - set(excluded))[:5]}, "
                         f"unknown={sorted((set(partition) | set(excluded)) - set(by_key))[:5]}")
    for key, part in partition.items():
        if part not in range(FOLDS):
            raise ValueError(f"invalid partition for {key}: {part}")
        baseline.check_case(Path(by_key[key]["path"]), args.dataset, 0, baseline.WINDOWS[args.dataset])
    roles = {}
    for role, offset in baseline.CV_ROLE_OFFSETS.items():
        part = (args.fold + offset) % FOLDS
        roles[role] = [by_key[key] for key in sorted(partition) if partition[key] == part]
        if not roles[role]:
            raise ValueError(f"fold {args.fold} has no {role} cases")
    return roles, {"partition": partition, "excluded": excluded,
                   "source": str(args.folds_file.resolve()), "splitrca_run": folds["splitrca_run"]}


def metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    product = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (tp * tn - fp * fn) / math.sqrt(product) if product else 0.0
    return {"ad_precision": precision, "ad_recall": recall, "ad_f1": f1, "ad_mcc": mcc}


def calibration_for(baseline, args, config: dict, roles: dict, calib_cases: list,
                    modules: dict, cache_dir: Path):
    if args.method not in ("birch", "ccm_tad"):
        return None
    accepted = baseline.calibration_config(args, config)
    identifier = hashlib.sha256(json.dumps(accepted, sort_keys=True).encode()).hexdigest()[:12]
    path = cache_dir / f"calibration_{identifier}.json"
    expected = {"method": args.method, "config": accepted, "seed": BASE_SEED + args.repeat,
                "train_cases": [case_key(c) for c in roles["train"]],
                "calibration_cases": [case_key(c) for c in calib_cases]}
    if path.is_file():
        stored = strict_json(path)
        if stored["settings"] != expected:
            raise ValueError(f"incompatible calibration cache: {path}")
        return stored["calibration"]

    window = baseline.WINDOWS[args.dataset]
    cfg = {"window": vars(window), "dataset": args.dataset, "tdelta": 0, "config": config}

    def normal(case):
        rows, injection = baseline.load_rows(case, cfg)
        result = rows.loc[rows["time"] < injection].drop(columns=["time"])
        if result.empty:
            raise ValueError(f"no normal calibration rows for {case_key(case)}")
        return result

    calibration_dfs = [normal(case) for case in calib_cases]
    if args.method == "birch":
        calibration = modules["birch"].fit_calibration(calibration_dfs)
        if not calibration:
            raise ValueError("BIRCH calibration is empty")
    else:
        train_dfs = [normal(case) for case in roles["train"]]
        all_cases = roles["train"] + roles["val"] + roles["test"]
        columns_by_case = [set(baseline.case_columns(Path(case["path"]), args.dataset,
                                                     config["columns"])) for case in all_cases]
        common = sorted(set.intersection(*columns_by_case))
        if not common:
            raise ValueError("CCM-TAD has no common metric columns")
        all_normal = train_dfs + calibration_dfs
        calibration = modules["ccm_tad"].fit_calibration(
            all_normal, common, seq_len=config["seq_len"], smooth=config["smooth"],
            vali_ratio=len(calibration_dfs) / len(all_normal), seed=BASE_SEED + args.repeat)
    save_json(path, {"settings": expected, "calibration": calibration})
    return calibration


def detect_job(job):
    case, method, dataset, config, calibration, seed, fold, baseline_root, with_series = job
    baseline, modules = baseline_api(baseline_root)
    window = baseline.WINDOWS[dataset]
    cfg = {"window": vars(window), "dataset": dataset, "tdelta": 0, "config": config}
    rows, injection = baseline.load_rows(case, cfg)
    detect_from = window.warmup // config["resolution"]
    kwargs = {key: value for key, value in config.items() if key not in baseline.INPUT_KEYS}
    kwargs["detect_from"] = detect_from
    if method in ("birch", "ccm_tad"):
        kwargs["calibration"] = calibration
    start = time.perf_counter()
    # The detector sees no injection timestamp or labels.
    output = baseline.METHODS[method](rows, inject_time=None, **kwargs)
    elapsed = time.perf_counter() - start
    first_time = output["ad_detected_time"]
    case_result = {"dataset": dataset, "method": method, "seed": seed, "fold": fold,
                   "case": case_key(case), "service": case["service"], "fault": case["fault"],
                   "run": case["run"], "inject_time": injection,
                   "ad_detected_time": first_time, "ad_detected_step": output["ad_detected_steps"],
                   "runtime_sec": elapsed, "resolution": config["resolution"],
                   "columns": config["columns"]}
    if not with_series:
        hit = int(first_time is not None and first_time >= injection)
        false_alarm = int(first_time is not None and first_time < injection)
        return case_result | {"ad_hit": hit, "ad_false_alarm": false_alarm}

    prediction, score, threshold = detector_series(method, rows, config, calibration,
                                                   detect_from, modules)
    assert_first_alarm_matches(prediction, output)
    # Evaluation is always at the dataset's native 1-second timestamps, even
    # when a selected detector config uses 15-second bins.
    eval_times = np.arange(injection - window.pre, injection + window.post, dtype=float)
    row_times = rows["time"].to_numpy(dtype=float)
    bin_at_second = np.searchsorted(row_times, eval_times, side="left")
    if np.any(bin_at_second >= len(rows)):
        raise RuntimeError(f"{case_key(case)}: evaluation time has no detector bin")
    # A coarse bin's result becomes available only at its last second.
    current = np.searchsorted(row_times, eval_times, side="right") - 1
    per_second_pred = np.where(current >= 0, prediction[np.maximum(current, 0)], 0).astype(np.int8)
    per_second_score = np.where(current >= 0, score[np.maximum(current, 0)], np.nan)
    per_second_threshold = np.where(current >= 0, threshold[np.maximum(current, 0)], np.nan)
    truth = (eval_times >= injection).astype(np.int8)
    latched = (eval_times >= first_time).astype(np.int8) if first_time is not None else np.zeros(len(eval_times), dtype=np.int8)
    reference_latched = baseline.timestep_scores(eval_times, injection, first_time)
    latched_counts = {
        "tp_steps": int(np.sum((truth == 1) & (latched == 1))),
        "fp_steps": int(np.sum((truth == 0) & (latched == 1))),
        "fn_steps": int(np.sum((truth == 1) & (latched == 0))),
        "tn_steps": int(np.sum((truth == 0) & (latched == 0))),
    }
    if any(latched_counts[key] != reference_latched[key] for key in COUNT_COLUMNS):
        raise RuntimeError(f"{case_key(case)}: latched predictions differ from the baseline evaluator")
    tp = int(np.sum((truth == 1) & (per_second_pred == 1)))
    fp = int(np.sum((truth == 0) & (per_second_pred == 1)))
    fn = int(np.sum((truth == 1) & (per_second_pred == 0)))
    tn = int(np.sum((truth == 0) & (per_second_pred == 0)))
    if tp + fp + fn + tn != window.pre + window.post:
        raise RuntimeError(f"{case_key(case)}: confusion counts do not span the evaluation window")
    case_result.update(dict(zip(COUNT_COLUMNS, (tp, fp, fn, tn))))
    case_result.update(metrics(tp, fp, fn, tn))
    case_result.update({key + "_latched": value for key, value in latched_counts.items()})
    case_result["ad_hit"] = int(first_time is not None and first_time >= injection)
    case_result["ad_false_alarm"] = int(first_time is not None and first_time < injection)
    series = pd.DataFrame({"dataset": dataset, "method": method, "seed": seed, "fold": fold,
                           "case": case_key(case), "time": eval_times.astype(np.int64),
                           "y_true": truth, "y_pred": per_second_pred,
                           "y_pred_latched": latched, "anomaly_score": per_second_score,
                           "threshold": per_second_threshold})
    return case_result, series


def map_jobs(jobs: list, workers: int):
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        return [detect_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(detect_job, jobs))


def run(args):
    baseline, modules = baseline_api(args.baseline_root)
    roles, fold_info = split_cases(baseline, args)
    seed = BASE_SEED + args.repeat
    sys.path.append(str(PROJECT_ROOT))
    from preprocess.misc import calibration_indices
    val_indices = calibration_indices(len(roles["val"]), args.calib_fraction, seed)
    calib_cases = [roles["val"][index] for index in val_indices]
    tune_cases = [case for index, case in enumerate(roles["val"]) if index not in set(val_indices)]
    if not tune_cases:
        raise ValueError("calibration consumes all validation cases; none remain for tuning")
    configs = baseline.configs_for(args)
    if args.smoke:
        roles = {role: cases[:2] for role, cases in roles.items()}
        calib_cases = calib_cases[:1]
        tune_cases = tune_cases[:1]
        configs = configs[:1]
    run_dir = args.output_root / args.campaign_id / args.dataset / args.method / f"seed{seed}_fold{args.fold}"
    manifest = {"method": args.method, "dataset": args.dataset, "seed": seed, "fold": args.fold,
                "folds": fold_info, "train": [case_key(c) for c in roles["train"]],
                "calibration": [case_key(c) for c in calib_cases],
                "tuning": [case_key(c) for c in tune_cases],
                "test": [case_key(c) for c in roles["test"]], "configs": configs,
                "calib_fraction": args.calib_fraction, "smoke": args.smoke,
                "baseline_root": str(args.baseline_root.resolve()),
                "baseline_source_sha256": source_fingerprint(args.baseline_root, args.method),
                "folds_file_sha256": hashlib.sha256(args.folds_file.read_bytes()).hexdigest()}
    if run_dir.exists():
        previous = strict_json(run_dir / "manifest.json")
        if previous != manifest:
            raise ValueError(f"existing run has different settings: {run_dir}")
        if (run_dir / "summary.json").is_file():
            completed = strict_json(run_dir / "summary.json")
            details_path = run_dir / "evaluation_details.csv"
            if not details_path.is_file():
                raise FileNotFoundError(details_path)
            details = pd.read_csv(details_path)
            files = list((run_dir / "timesteps").glob("*.csv.gz"))
            if (len(details) != completed["cases"] or len(files) != completed["cases"]
                    or any(path.stat().st_size == 0 for path in files)):
                raise ValueError(f"summary exists but case artifacts are incomplete: {run_dir}")
            print(json.dumps({"run_dir": str(run_dir), "status": "already complete", **completed}, sort_keys=True))
            return
    else:
        run_dir.mkdir(parents=True)
        save_json(run_dir / "manifest.json", manifest)
    tuning_rows = []
    calibrations = {}
    cache_dir = run_dir / "calibrations"
    cache_dir.mkdir(exist_ok=True)
    for config in configs:
        config_id = baseline.config_id(config)
        calibration = calibration_for(baseline, args, config, roles, calib_cases,
                                      modules, cache_dir)
        calibrations[config_id] = calibration
        jobs = [(case, args.method, args.dataset, config, calibration, seed, args.fold,
                 args.baseline_root, False) for case in tune_cases]
        results = map_jobs(jobs, args.workers)
        hits = sum(row["ad_hit"] for row in results)
        false_alarms = sum(row["ad_false_alarm"] for row in results)
        precision = hits / (hits + false_alarms) if hits + false_alarms else 0.0
        recall = hits / len(results)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        tuning_rows.append({"config_id": config_id, "case_f1": f1, "case_precision": precision,
                            "case_recall": recall, "config": json.dumps(config, sort_keys=True)})
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(run_dir / "tuning.csv", index=False)
    best_index = int(tuning["case_f1"].to_numpy().argmax())
    selected = configs[best_index]
    selected_id = baseline.config_id(selected)
    save_json(run_dir / "selected_config.json", {"config": selected, "config_id": selected_id,
                                                   "validation_case_f1": tuning_rows[best_index]["case_f1"]})
    jobs = [(case, args.method, args.dataset, selected, calibrations[selected_id], seed,
             args.fold, args.baseline_root, True) for case in roles["test"]]
    evaluated = map_jobs(jobs, args.workers)
    details = pd.DataFrame([record for record, _ in evaluated]).sort_values("case")
    details.to_csv(run_dir / "evaluation_details.csv", index=False)
    step_dir = run_dir / "timesteps"
    step_dir.mkdir(exist_ok=True)
    for record, series in evaluated:
        series[list(STEP_COLUMNS)].to_csv(step_dir / f"{record['case']}.csv.gz", index=False)
    totals = {column: int(details[column].sum()) for column in COUNT_COLUMNS}
    summary = {"method": args.method, "dataset": args.dataset, "seed": seed, "fold": args.fold,
               "cases": len(details), "timesteps": sum(totals.values()), **totals,
               **metrics(totals["tp_steps"], totals["fp_steps"], totals["fn_steps"], totals["tn_steps"])}
    save_json(run_dir / "summary.json", summary)
    print(json.dumps({"run_dir": str(run_dir), **summary}, sort_keys=True))


def aggregate(args):
    root = args.output_root / args.campaign_id
    rows = []
    reference_cases = {}
    reference_folds = {}
    reference_sources = {}
    for dataset in DATASETS:
        for method in METHODS:
            repeat_metrics = []
            for repeat in range(REPEATS):
                seed = BASE_SEED + repeat
                folds = []
                case_ids = []
                for fold in range(FOLDS):
                    run_dir = root / dataset / method / f"seed{seed}_fold{fold}"
                    summary = strict_json(run_dir / "summary.json")
                    manifest = strict_json(run_dir / "manifest.json")
                    fold_hash = manifest["folds_file_sha256"]
                    source_hash = manifest["baseline_source_sha256"]
                    if dataset in reference_folds and fold_hash != reference_folds[dataset]:
                        raise ValueError(f"{run_dir}: fold manifest changed during the campaign")
                    reference_folds[dataset] = fold_hash
                    source_key = (dataset, method)
                    if source_key in reference_sources and source_hash != reference_sources[source_key]:
                        raise ValueError(f"{run_dir}: baseline code changed during the campaign")
                    reference_sources[source_key] = source_hash
                    details = pd.read_csv(run_dir / "evaluation_details.csv")
                    expected = summary["cases"]
                    files = list((run_dir / "timesteps").glob("*.csv.gz"))
                    if (len(details) != expected or len(files) != expected
                            or any(path.stat().st_size == 0 for path in files)):
                        raise ValueError(f"incomplete run: {run_dir}")
                    if summary["timesteps"] != expected * EVAL_ROWS[dataset]:
                        raise ValueError(f"incorrect number of evaluated timesteps: {run_dir}")
                    if set(path.name for path in files) != {f"{case}.csv.gz" for case in details["case"]}:
                        raise ValueError(f"timestep files do not match cases: {run_dir}")
                    for column in COUNT_COLUMNS:
                        if int(details[column].sum()) != int(summary[column]):
                            raise ValueError(f"{run_dir}: {column} does not match its summary")
                    case_ids.extend(details["case"].tolist())
                    folds.append(summary)
                if len(case_ids) != len(set(case_ids)):
                    raise ValueError(f"{dataset} {method} seed {seed}: a case is tested more than once")
                case_set = frozenset(case_ids)
                if dataset in reference_cases and case_set != reference_cases[dataset]:
                    raise ValueError(f"{dataset} {method} seed {seed}: case set differs across methods/repeats")
                reference_cases[dataset] = case_set
                totals = {column: sum(row[column] for row in folds) for column in COUNT_COLUMNS}
                repeat_metrics.append({"seed": seed, "cases": len(case_ids), **totals,
                                       **metrics(totals["tp_steps"], totals["fp_steps"],
                                                 totals["fn_steps"], totals["tn_steps"])})
            counts = {row["cases"] for row in repeat_metrics}
            if len(counts) != 1:
                raise ValueError(f"{dataset} {method}: inconsistent case counts {sorted(counts)}")
            for repeat_result in repeat_metrics:
                rows.append({"dataset": dataset, "method": method, **repeat_result})
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "repeat_metrics.csv", index=False)
    summary_rows = []
    for (dataset, method), group in frame.groupby(["dataset", "method"], sort=True):
        row = {"dataset": dataset, "method": method, "repeats": REPEATS,
               "cases_per_repeat": int(group["cases"].iloc[0])}
        for metric in ("ad_f1", "ad_precision", "ad_recall", "ad_mcc"):
            row[metric + "_mean"] = float(group[metric].mean())
            row[metric + "_std"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(root / "summary.csv", index=False)
    print(root / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "aggregate"))
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--folds-file", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--calib-fraction", type=float, default=0.25)
    parser.add_argument("--grid", choices=("tuned", "default"), default="tuned")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if Path(args.campaign_id).name != args.campaign_id or args.campaign_id in (".", ".."):
        raise ValueError("campaign-id must be a single directory name")
    if args.stage == "run":
        required = ("dataset", "method", "dataset_root", "folds_file", "repeat", "fold")
        missing = [name for name in required if getattr(args, name) is None]
        if missing:
            parser.error(f"run requires {missing}")
        if args.repeat not in range(REPEATS) or args.fold not in range(FOLDS):
            raise ValueError("repeat must be 0..4 and fold must be 0..2")
        if args.dataset == "rcabench" and args.split_manifest is None:
            parser.error("RCABench requires --split-manifest")
        if args.dataset != "rcabench" and args.split_manifest is not None:
            parser.error("--split-manifest is only valid for RCABench")
        run(args)
    else:
        aggregate(args)


if __name__ == "__main__":
    main()
