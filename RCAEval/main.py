import argparse
import glob
import json
import os
import random
import sys
import shutil
import warnings
from collections import defaultdict
from datetime import datetime, timedelta
from multiprocessing import Pool
from os.path import abspath, basename, dirname, exists, join

# turn off all warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Import business-service lists from the main project ───────────────────────
sys.path.insert(0, dirname(dirname(abspath(__file__))))
from utils.service_names import (
    TT_BUSINESS_SERVICES,
    SS_BUSINESS_SERVICES,
    OB_BUSINESS_SERVICES,
)

# Precompute service-family prefixes (mirrors extract_samples.py logic).
# A node is "primary" if node.rsplit("-", 1)[0] is in the prefix set.
# This keeps both business services AND their associated stateful components
# (e.g. ts-assurance-mongo shares prefix "ts-assurance" with ts-assurance-service).
_TT_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in TT_BUSINESS_SERVICES}
_SS_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in SS_BUSINESS_SERVICES}
_OB_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in OB_BUSINESS_SERVICES}


# ── Replicate the train/val/test split from the main training pipeline ─────────
# Mirrors get_fault_type_splits() in utils/misc.py (without the torch dependency).
# fault_id = basename two levels above the data file (e.g. "ts-auth-service_cpu").
# All cases under the same fault_id are assigned to the same split bucket,
# matching the behaviour of the main project.

SPLIT_SEED = 123
SPLIT_TRAIN_RATIO = 0.2
SPLIT_MIN_TRAIN = 2


def _fault_type(fault_id: str) -> str:
    return fault_id.rsplit("_", 1)[-1]


def _split_data_paths(data_paths, seed=SPLIT_SEED, train_ratio=SPLIT_TRAIN_RATIO, min_train_size=SPLIT_MIN_TRAIN):
    """Return (train_paths, val_paths, test_paths) using the same algorithm as
    get_fault_type_splits() in utils/misc.py."""
    rng = random.Random(seed)

    exp_to_paths = defaultdict(list)
    for p in data_paths:
        fid = basename(dirname(dirname(p)))
        exp_to_paths[fid].append(p)

    all_experiments = list(exp_to_paths.keys())
    total_exps = len(all_experiments)
    val_ratio = (1 - train_ratio) / 2
    target_train = round(total_exps * train_ratio)
    target_val = round(total_exps * val_ratio)
    target_test = total_exps - target_train - target_val

    remaining = defaultdict(list)
    for exp in all_experiments:
        remaining[_fault_type(exp)].append(exp)

    train_exps, val_exps, test_exps = [], [], []

    for _ in range(min_train_size):
        priority = [ft for ft, exps in remaining.items() if len(exps) > 2]
        pool = priority if priority else [ft for ft, exps in remaining.items() if exps]
        if not pool:
            break
        ft = rng.choice(pool)
        exp = rng.choice(remaining[ft])
        train_exps.append(exp)
        remaining[ft].remove(exp)

    for ft, exps in remaining.items():
        rng.shuffle(exps)
        if len(exps) >= 2:
            test_exps.append(exps.pop())
            val_exps.append(exps.pop())
        elif len(exps) == 1:
            test_exps.append(exps.pop())

    leftovers = [exp for exps in remaining.values() for exp in exps]
    rng.shuffle(leftovers)
    for exp in leftovers:
        defns = [("train", target_train - len(train_exps)),
                 ("val",   target_val   - len(val_exps)),
                 ("test",  target_test  - len(test_exps))]
        defns.sort(key=lambda x: x[1], reverse=True)
        {"train": train_exps, "val": val_exps, "test": test_exps}[defns[0][0]].append(exp)

    def _collect(exps):
        return [p for exp in exps for p in exp_to_paths[exp]]

    return _collect(train_exps), _collect(val_exps), _collect(test_exps)

from RCAEval.benchmark.evaluation import Evaluator
from RCAEval.classes.graph import Node

from RCAEval.io.time_series import drop_constant, drop_time, preprocess
from RCAEval.utility import (
    dump_json,
    is_py38,
    is_py312,
    load_json,
)


if is_py312():
    from RCAEval.e2e import (
        baro,
        causalrca,
        circa,
        cloudranger,
        cmlp_pagerank,
        dummy,
        e_diagnosis,
        easyrca,
        fci_pagerank,
        fci_randomwalk,
        ges_pagerank,
        granger_pagerank,
        granger_randomwalk,
        lingam_pagerank,
        lingam_randomwalk,
        micro_diag,
        microcause,
        microrank,
        mscred,
        nsigma,
        ntlr_pagerank,
        ntlr_randomwalk,
        pc_pagerank,
        pc_randomwalk,
        run,
        tracerca,
    )

elif is_py38():
    from RCAEval.e2e import dummy, e_diagnosis, ht, rcd, mmrcd
else:
    print("Please use Python 3.8 or 3.12")
    exit(1)

try:
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from RCAEval.e2e.causalrca import causalrca
except ImportError:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="RCAEval evaluation")
    parser.add_argument(
        "--method", type=str, help="Choose a method.", default="microcause"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Choose a dataset.",
        choices=[
            "online-boutique",
            "sock-shop-1",
            "sock-shop-2",
            "train-ticket",
            "re1-ob",
            "re1-ss",
            "re1-tt",
            "re2-ob",
            "re2-ss",
            "re2-tt",
            "re3-ob",
            "re3-ss",
            "re3-tt",
        ],
        default="re2-ob",
    )
    parser.add_argument(
        "--length", type=int, default=20, help="Time series length (RQ4)"
    )
    parser.add_argument(
        "--tdelta",
        type=int,
        default=0,
        help="Specify $t_delta$ to simulate delay in anomaly detection",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Perform smoke test on certain methods without fully run on all data",
    )
    args = parser.parse_args()

    if args.method not in globals():
        raise ValueError(f"{args.method=} not defined. Please check imported methods.")

    return args


args = parse_args()

_PROJECT_ROOT = dirname(dirname(abspath(__file__)))
_DATA_ROOT = join(_PROJECT_ROOT, "data")

DATASET_MAP = {
    "online-boutique": join(_DATA_ROOT, "online-boutique"),
    "sock-shop-1":     join(_DATA_ROOT, "sock-shop-1"),
    "sock-shop-2":     join(_DATA_ROOT, "sock-shop-2"),
    "train-ticket":    join(_DATA_ROOT, "train-ticket"),
    "re1-ob":          join(_DATA_ROOT, "RE1-OB"),
    "re1-ss":          join(_DATA_ROOT, "RE1-SS"),
    "re1-tt":          join(_DATA_ROOT, "RE1-TT"),
    "re2-ob":          join(_DATA_ROOT, "RE2-OB"),
    "re2-ss":          join(_DATA_ROOT, "RE2-SS"),
    "re2-tt":          join(_DATA_ROOT, "RE2-TT"),
    "re3-ob":          join(_DATA_ROOT, "RE3-OB"),
    "re3-ss":          join(_DATA_ROOT, "RE3-SS"),
    "re3-tt":          join(_DATA_ROOT, "RE3-TT"),
}
dataset = DATASET_MAP[args.dataset]


# prepare input paths
data_paths = list(glob.glob(os.path.join(dataset, "**/data.csv"), recursive=True))
if not data_paths:
    data_paths = list(
        glob.glob(os.path.join(dataset, "**/simple_metrics.csv"), recursive=True)
    )
# new_data_paths = []
# for p in data_paths:
#     if os.path.exists(p.replace("data.csv", "simple_data.csv")):
#         new_data_paths.append(p.replace("data.csv", "simple_data.csv"))
#     elif os.path.exists(p.replace("data.csv", "simple_metrics.csv")):
#         new_data_paths.append(p.replace("data.csv", "simple_metrics.csv"))
#     else:
#         new_data_paths.append(p)
# data_paths = new_data_paths
if args.test is True:
    data_paths = data_paths[:2]
else:
    # Apply the same train/val/test split as the main training pipeline
    # so that evaluation is only over the held-out test cases.
    data_paths = sorted(data_paths)
    _, _, data_paths = _split_data_paths(data_paths, seed=SPLIT_SEED, train_ratio=SPLIT_TRAIN_RATIO)
    print(
        f"[split] seed={SPLIT_SEED}, train_ratio={SPLIT_TRAIN_RATIO} → "
        f"{len(data_paths)} test paths"
    )


# prepare output paths
from tempfile import TemporaryDirectory

# output_path = TemporaryDirectory().name
output_path = "output"
report_path = join(output_path, f"report.xlsx")
result_path = join(output_path, "results")
os.makedirs(result_path, exist_ok=True)


def process(data_path):
    run_args = argparse.Namespace()
    run_args.root_path = os.getcwd()
    run_args.data_path = data_path

    # convert length from minutes to seconds
    if args.length is None:
        args.length = 10
    data_length = args.length * 60 // 2

    data_dir = dirname(data_path)

    service, metric = basename(dirname(dirname(data_path))).split("_")
    case = basename(dirname(data_path))

    rp = join(result_path, f"{service}_{metric}_{case}.json")

    # == Load and Preprocess data ==
    data = pd.read_csv(data_path)

    # remove lat-50, only selecte lat-90
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]

    if "mm-tt" in data_path:
        time_col = data["time"]
        data = data.loc[:, data.columns.str.startswith("ts-")]
        data["time"] = time_col

    # == Filter to service-family nodes only (mirrors extract_samples.py logic) ==
    # A node is kept if node.rsplit("-", 1)[0] is in the service-base prefix set.
    # This retains both business services AND their stateful components
    # (e.g. ts-assurance-mongo kept alongside ts-assurance-service),
    # while dropping infra nodes (gke-*, loadgenerator, redis, etc.).
    if "RE2-TT" in data_path or "train-ticket" in data_path or "fse-tt" in data_path:
        _svc_base = _TT_SERVICE_BASE
    elif "RE2-SS" in data_path or "sock-shop" in data_path or "fse-ss" in data_path or "my-sock-shop" in data_path:
        _svc_base = _SS_SERVICE_BASE
    elif "RE2-OB" in data_path or "online-boutique" in data_path or "fse-ob" in data_path:
        _svc_base = _OB_SERVICE_BASE
    else:
        _svc_base = None

    if _svc_base is not None:
        data = data[[c for c in data.columns
                     if c == "time" or c.split("_")[0].rsplit("-", 1)[0] in _svc_base]]

    # handle inf
    data = data.replace([np.inf, -np.inf], np.nan)

    # handle na
    data = data.fillna(method="ffill")
    data = data.fillna(0)

    with open(join(data_dir, "inject_time.txt")) as f:
        inject_time = int(f.readlines()[0].strip()) + args.tdelta
    # for metrics, minutes -> seconds // 2
    normal_df = data[data["time"] < inject_time].tail(args.length * 60 // 2)
    anomal_df = data[data["time"] >= inject_time].head(args.length * 60 // 2)

    data = pd.concat([normal_df, anomal_df], ignore_index=True)

    # num column, exclude time
    num_node = len(data.columns) - 1

    # rename latency
    data = data.rename(
        columns={
            c: c.replace("_latency-90", "_latency")
            for c in data.columns
            if c.endswith("_latency-90")
        }
    )

    # == Get SLI ===
    sli = None
    if "my-sock-shop" in data_path or "fse-ss" in data_path:
        sli = "front-end_cpu"
        if f"{service}_latency" in data:
            sli = f"{service}_latency"
    elif "sock-shop" in data_path:
        sli = "front-end_cpu"
        if f"{service}_lat_90" in data:
            sli = f"{service}_lat_90"
    elif "train-ticket" in data_path or "fse-tt" in data_path or "RE2-TT" in data_path:
        sli = "ts-ui-dashboard_latency"
        if f"{service}_latency" in data:
            sli = f"{service}_latency"
    elif (
        "online-boutique" in data_path
        or "fse-ob" in data_path
        or "RE2-OB" in data_path
        or "RE2-SS" in data_path
    ):
        sli = "frontend_latency"
        if f"{service}_latency" in data:
            sli = f"{service}_latency"
        elif "frontend_1" in data:
            sli = "frontend_1"
    else:
        raise ValueError("SLI not implemented")

    # == PROCESS ==
    func = globals()[args.method]

    try:
        st = datetime.now()

        out = func(
            data,
            inject_time,
            dataset=args.dataset,
            anomalies=None,
            dk_select_useful=False,
            sli=sli,
            verbose=False,
            n_iter=num_node,
            args=run_args,
        )
        root_causes = out.get("ranks")
        # print("==============")
        # print(f"{data_path=}")
        # print(root_causes[:5])
        dump_json(filename=rp, data={0: root_causes})
    except Exception as e:
        raise e
        print(f"{args.method=} failed on {data_path=}")
        print(e)
        rp = join(result_path, f"{service}_{metric}_{case}_failed.json")
        with open(rp, "w") as f:
            json.dump({"error": str(e)}, f)


start_time = datetime.now()

for data_path in tqdm(sorted(data_paths)):
    process(data_path)

end_time = datetime.now()
time_taken = end_time - start_time
avg_speed = round(time_taken.total_seconds() / len(data_paths), 2)


# ======== EVALUTION ===========
rps = glob.glob(join(result_path, "*.json"))
services = sorted(list(set([basename(x).split("_")[0] for x in rps])))
faults = sorted(list(set([basename(x).split("_")[1] for x in rps])))

eval_data = {
    "service-fault": [],
    "top_1_service": [],
    "top_3_service": [],
    "top_5_service": [],
    "avg@5_service": [],
    "top_1_metric": [],
    "top_3_metric": [],
    "top_5_metric": [],
    "avg@5_metric": [],
}

s_evaluator_all = Evaluator()
f_evaluator_all = Evaluator()
s_evaluator_cpu = Evaluator()
f_evaluator_cpu = Evaluator()
s_evaluator_mem = Evaluator()
f_evaluator_mem = Evaluator()
s_evaluator_lat = Evaluator()
f_evaluator_lat = Evaluator()
s_evaluator_loss = Evaluator()
f_evaluator_loss = Evaluator()
s_evaluator_io = Evaluator()
f_evaluator_io = Evaluator()
s_evaluator_socket = Evaluator()
f_evaluator_socket = Evaluator()

for service in services:
    for fault in faults:
        s_evaluator = Evaluator()
        f_evaluator = Evaluator()

        for rp in rps:
            s, m = basename(rp).split("_")[:2]
            if s != service or m != fault:
                continue  # ignore

            data = load_json(rp)
            if "error" in data:
                continue  # ignore

            for i, ranks in data.items():
                s_ranks = [
                    Node(x.split("_")[0].replace("-db", ""), "unknown") for x in ranks
                ]
                # remove duplication
                old_s_ranks = s_ranks.copy()
                s_ranks = (
                    [old_s_ranks[0]]
                    + [
                        old_s_ranks[i]
                        for i in range(1, len(old_s_ranks))
                        if old_s_ranks[i] not in old_s_ranks[:i]
                    ]
                    if old_s_ranks
                    else []
                )

                f_ranks = []
                for x in ranks:
                    try:
                        f_ranks.append(Node(x.split("_")[0], x.split("_")[1]))
                    except:
                        print(x)
                        continue

                s_evaluator.add_case(ranks=s_ranks, answer=Node(service, "unknown"))
                f_evaluator.add_case(ranks=f_ranks, answer=Node(service, fault))

                if fault == "cpu":
                    s_evaluator_cpu.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_cpu.add_case(ranks=f_ranks, answer=Node(service, fault))

                    s_evaluator_all.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_all.add_case(ranks=f_ranks, answer=Node(service, fault))

                elif fault == "mem":
                    s_evaluator_mem.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_mem.add_case(ranks=f_ranks, answer=Node(service, fault))

                    s_evaluator_all.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_all.add_case(ranks=f_ranks, answer=Node(service, fault))

                elif fault == "delay":
                    s_evaluator_lat.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_lat.add_case(
                        ranks=f_ranks, answer=Node(service, "latency")
                    )

                    s_evaluator_all.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_all.add_case(
                        ranks=f_ranks, answer=Node(service, "latency")
                    )

                elif fault == "loss":
                    s_evaluator_loss.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_loss.add_case(
                        ranks=f_ranks, answer=Node(service, "latency")
                    )

                    s_evaluator_all.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_all.add_case(
                        ranks=f_ranks, answer=Node(service, "latency")
                    )

                elif fault == "disk":
                    s_evaluator_io.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_io.add_case(
                        ranks=f_ranks, answer=Node(service, "diskio")
                    )

                    s_evaluator_all.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_all.add_case(
                        ranks=f_ranks, answer=Node(service, "diskio")
                    )
                elif fault == "socket":
                    s_evaluator_socket.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_socket.add_case(
                        ranks=f_ranks, answer=Node(service, "socket")
                    )

                    s_evaluator_all.add_case(
                        ranks=s_ranks, answer=Node(service, "unknown")
                    )
                    f_evaluator_all.add_case(
                        ranks=f_ranks, answer=Node(service, "socket")
                    )

        eval_data["service-fault"].append(f"{service}_{fault}")
        eval_data["top_1_service"].append(s_evaluator.accuracy(1))
        eval_data["top_3_service"].append(s_evaluator.accuracy(3))
        eval_data["top_5_service"].append(s_evaluator.accuracy(5))
        eval_data["avg@5_service"].append(s_evaluator.average(5))
        eval_data["top_1_metric"].append(f_evaluator.accuracy(1))
        eval_data["top_3_metric"].append(f_evaluator.accuracy(3))
        eval_data["top_5_metric"].append(f_evaluator.accuracy(5))
        eval_data["avg@5_metric"].append(f_evaluator.average(5))


print("--- Evaluation results ---")
for name, s_evaluator, f_evaluator in [
    ("cpu", s_evaluator_cpu, f_evaluator_cpu),
    ("mem", s_evaluator_mem, f_evaluator_mem),
    ("io", s_evaluator_io, f_evaluator_io),
    ("socket", s_evaluator_socket, f_evaluator_socket),
    ("delay", s_evaluator_lat, f_evaluator_lat),
    ("loss", s_evaluator_loss, f_evaluator_loss),
]:
    eval_data["service-fault"].append(f"overall_{name}")
    eval_data["top_1_service"].append(s_evaluator.accuracy(1))
    eval_data["top_3_service"].append(s_evaluator.accuracy(3))
    eval_data["top_5_service"].append(s_evaluator.accuracy(5))
    eval_data["avg@5_service"].append(s_evaluator.average(5))
    eval_data["top_1_metric"].append(f_evaluator.accuracy(1))
    eval_data["top_3_metric"].append(f_evaluator.accuracy(3))
    eval_data["top_5_metric"].append(f_evaluator.accuracy(5))
    eval_data["avg@5_metric"].append(f_evaluator.average(5))

    if name == "io":
        name = "disk"

    if s_evaluator.average(5) is not None:
        print(f"Avg@5-{name.upper()}:".ljust(12), round(s_evaluator.average(5), 2))


print("---")
print("Avg speed:", avg_speed)
