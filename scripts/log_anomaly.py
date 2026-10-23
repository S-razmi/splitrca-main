"""Simple log anomaly indexes per time bin for RE2, rcabench and MicroCERL.

Every case is turned into one frame [t, service, level, message], binned at BIN_SEC
relative to the injection time t0, and these indexes are computed per bin, for all
services together and for the root-cause service:

    volume            log lines
    above_info        lines with level WARN or higher
    above_info_ratio  above_info / volume
    n_templates       distinct Drain templates
    template_entropy  Shannon entropy (bits) of the template distribution
    new_templates     lines whose template never occurs in the training normal data
    template_jsd      Jensen-Shannon distance to the training normal template distribution
    embed_dist        mean cosine distance of N_PER_BIN random lines to their nearest
                      training normal line (MiniLM sentence embeddings)

Training normal data: pre-injection logs of N_TRAIN_RUNS random runs of the train partition
of a cross-validation fold (same partitions as main.py: cv_partitions over processed_data).
Analysed cases are sampled from the test partition of the same fold.

Windows (relative to t0, L = seconds of logs before t0, H = min(L/2, seconds of logs after t0)):
    reference R = [-L, -H)   "normal" bins of the case
    control   C = [-H, 0)    fault-free test (false-alarm control)
    fault     F = [0, H)     faulty test
Anomaly of a window = 2*|AUROC(window bins vs R bins) - 0.5| in [0, 1].

Usage (transformers needs huggingface_hub<1.0 on PYTHONPATH in the ml env):
    PYTHONPATH=<dir with huggingface_hub<1.0> HF_HUB_OFFLINE=1 python scripts/log_anomaly.py --n-cases 5
"""
import argparse
import copy
import json
import pickle
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from plotly.subplots import make_subplots
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy, mannwhitneyu
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from preprocess.microcerl import find_cases as find_microcerl_cases, pod_node  # noqa: E402
from preprocess.misc import CV_NUM_PARTITIONS, cv_partitions  # noqa: E402
from preprocess.rcabench import load_case as load_rcabench_case  # noqa: E402

DATA = REPO / "data"
BIN_SEC = 10
# dataset -> processed dir whose <fault>/<run> listing defines the runs and CV partitions
PROCESSED = {
    "RE2-OB": REPO / "processed_data" / "RE2" / "RE2-OB",
    "RE2-TT": REPO / "processed_data" / "RE2" / "RE2-TT",
    "RE2-SS": REPO / "processed_data" / "RE2" / "RE2-SS",
    "RCABENCH": REPO / "processed_data" / "RCABENCH" / "RCABENCH",
    "MICROCERL-HIPSTER": REPO / "processed_data" / "MICROCERL" / "MICROCERL-HIPSTER",
    "MICROCERL-SOCKSHOP": REPO / "processed_data" / "MICROCERL" / "MICROCERL-SOCKSHOP",
}
MICROCERL_SYSTEMS = {"MICROCERL-HIPSTER": "hipster_chaos", "MICROCERL-SOCKSHOP": "sock_shop_chaos"}
INDEXES = ["volume", "above_info", "above_info_ratio", "n_templates",
           "template_entropy", "new_templates", "template_jsd", "embed_dist"]

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
N_TRAIN_RUNS = 20  # random train runs whose pre-injection logs form the normal data
N_NORMAL_PER_SERVICE = 50  # random normal lines per (train run, service) for the embedding set
N_PER_BIN = 50  # random lines per bin scored against the embedding set

# Level taken from the level field when filled, otherwise from the first level token in the message.
LEVEL_ALIASES = {"WARNING": "WARN", "CRITICAL": "FATAL"}
ABOVE_INFO = {"WARN", "ERROR", "SEVERE", "FATAL"}
LEVEL_RE = re.compile(r"\b(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|SEVERE|FATAL|CRITICAL)\b")

MASKS = [
    (re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b(?=[0-9a-zA-Z]*\d)[0-9a-zA-Z]{8,}\b"), "<ID>"),
    (re.compile(r"\d+(?:\.\d+)?"), "<NUM>"),
]
# Drain splits on whitespace and keys templates on token count: JSON/key=value punctuation
# becomes whitespace, and only the first MAX_TOKENS tokens (the message head) define the template.
DELIMITERS = re.compile(r'[{}\[\]()",=]')
MAX_TOKENS = 20


# --- Loading: every loader returns (frame [t, service, level_field, message], meta) ---


def load_re2(run_dir):
    fault_dir = run_dir.parent.name
    root_cause, fault = fault_dir.rsplit("_", 1)
    t0 = int((run_dir / "inject_time.txt").read_text().strip())
    df = pd.read_csv(run_dir / "logs.csv", usecols=["timestamp", "container_name", "message", "level"])
    frame = pd.DataFrame({"t": df["timestamp"] / 1e9, "service": df["container_name"],
                          "level_field": df["level"], "message": df["message"]})
    meta = {"case": f"{fault_dir}/{run_dir.name}", "root_cause": root_cause, "fault": fault,
            "t0": t0, "t_recover": None}
    return frame, meta


def load_rcabench(case_dir):
    case = load_rcabench_case(case_dir)
    df = pd.concat([pd.read_parquet(case_dir / f"{p}_logs.parquet", columns=["time", "service_name", "level", "message"])
                    for p in ("normal", "abnormal")], ignore_index=True)
    frame = pd.DataFrame({"t": df["time"].astype("int64") / 1e9, "service": df["service_name"],
                          "level_field": df["level"], "message": df["message"]})
    meta = {"case": case.case_id, "root_cause": case.root_cause, "fault": case.fault_type,
            "t0": case.inject_time, "t_recover": None}
    return frame, meta


def load_microcerl(case):
    rows = []
    for path in sorted((case.run_dir / case.namespace / "log").glob("*.pkl")):
        with open(path, "rb") as f:
            records = pickle.load(f)
        if records is None:  # a None file holds no log records
            continue
        service = pod_node(re.sub(r"(_full)?\.pkl$", "", path.name), case.system)
        rows += [(r["timestampUnix"] / 1e3, service, r["severity"], r["message"]) for r in records]
    if not rows:
        raise ValueError(f"{case.case_id}: no log records")
    frame = pd.DataFrame(rows, columns=["t", "service", "level_field", "message"])
    meta = {"case": case.case_id, "root_cause": case.root_cause, "fault": case.fault_type,
            "t0": case.inject_time, "t_recover": case.recover_time}
    return frame, meta


def run_loaders(dataset, keys):
    """{(fault dir, run) of processed_data: loader thunk} for the keys whose raw run holds log files."""
    if dataset.startswith("RE2-"):
        dirs = {k: DATA / dataset / k[0] / k[1] for k in keys}
        return {k: (lambda d=d: load_re2(d)) for k, d in dirs.items() if (d / "logs.csv").exists()}
    if dataset == "RCABENCH":
        dirs = {k: DATA / "rcabench" / k[1] for k in keys}
        return {k: (lambda d=d: load_rcabench(d)) for k, d in dirs.items() if (d / "normal_logs.parquet").exists()}
    if dataset in MICROCERL_SYSTEMS:
        cases = {(f"{c.service_folder}_{c.fault}", str(c.num)): c
                 for c in find_microcerl_cases(DATA / "microcerl" / MICROCERL_SYSTEMS[dataset], [])}
        return {k: (lambda c=cases[k]: load_microcerl(c)) for k in keys
                if k in cases and any((cases[k].run_dir / cases[k].namespace / "log").glob("*.pkl"))}
    raise ValueError(f"unknown dataset {dataset!r}")


def split_runs(dataset, seed, fold):
    """(train runs, test runs) of a CV fold, with the partitions main.py builds from processed_data."""
    faults = sorted((p for p in PROCESSED[dataset].iterdir() if p.is_dir() and not p.name.startswith("_")),
                    key=lambda p: p.name)
    runs = [(fault.name, run.name) for fault in faults
            for run in sorted((p for p in fault.iterdir() if p.is_dir()), key=lambda p: p.name)]
    partitions = cv_partitions(SimpleNamespace(fault_ids=[f for f, _ in runs]), seed)
    train, test = partitions[fold % CV_NUM_PARTITIONS], partitions[(fold + 2) % CV_NUM_PARTITIONS]
    return [runs[i] for i in train], [runs[i] for i in test]


# --- Levels, templates, embeddings ------------------------------------------


def resolve_levels(frame):
    """Level field (upper-cased) when filled, else the first level token in the message, else UNKNOWN."""
    field = frame["level_field"].fillna("").astype(str).str.strip().str.upper()
    parsed = frame["message"].astype(str).str.extract(LEVEL_RE, expand=False).fillna("UNKNOWN")
    level = field.where(field != "", parsed)
    return level.replace(LEVEL_ALIASES)


def mask(message):
    """Masked message with JSON/key=value punctuation as whitespace (input of Drain and the embedder)."""
    for pattern, repl in MASKS:
        message = pattern.sub(repl, message)
    return " ".join(DELIMITERS.sub(" ", message).split())


def new_miner():
    config = TemplateMinerConfig()
    config.drain_depth = 4
    config.drain_sim_th = 0.4
    config.max_children = 100
    return TemplateMiner(config=config)


def template_ids(texts, miner):
    """Drain3 template id per masked text; each distinct message head is fed to the miner once, in time order."""
    heads = texts.map(lambda t: " ".join(t.split()[:MAX_TOKENS]))
    ids = {h: miner.add_log_message(h)["cluster_id"] for h in heads.unique()}
    return heads.map(ids)


class Embedder:
    """MiniLM mean-pooled, L2-normalised sentence embeddings, cached per text."""

    def __init__(self, device):
        self.tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
        self.model = AutoModel.from_pretrained(EMBED_MODEL).to(device).eval()
        self.device = device
        self.cache = {}

    @torch.no_grad()
    def __call__(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(missing), 256):
            batch = missing[i:i + 256]
            x = self.tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
            m = x["attention_mask"].unsqueeze(-1).float()
            pooled = (self.model(**x).last_hidden_state * m).sum(1) / m.sum(1)
            self.cache.update(zip(batch, torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()))
        return np.stack([self.cache[t] for t in texts])


def prepare(frame, meta, miner):
    frame["rel"] = frame["t"] - meta["t0"]
    frame["level"] = resolve_levels(frame)
    frame["above_info"] = frame["level"].isin(ABOVE_INFO)
    frame["text"] = frame["message"].astype(str).map(mask)
    frame["template"] = template_ids(frame["text"], miner)
    return frame


def build_normal(loaders, train_runs, embed, rng):
    """Training normal data: Drain miner, (service, template) counts and embedded lines of pre-injection logs."""
    if len(train_runs) < N_TRAIN_RUNS:
        raise ValueError(f"train partition has {len(train_runs)} runs, fewer than N_TRAIN_RUNS={N_TRAIN_RUNS}")
    miner, counts, lines = new_miner(), [], []
    for key in rng.sample(sorted(train_runs), N_TRAIN_RUNS):
        frame, meta = loaders[key]()
        frame = prepare(frame[frame["t"] < meta["t0"]].copy(), meta, miner)
        counts.append(frame.groupby(["service", "template"]).size())
        lines.append(frame.groupby("service", group_keys=False)[["service", "text"]].apply(
            lambda g: g.sample(min(len(g), N_NORMAL_PER_SERVICE), random_state=0)))
    lines = pd.concat(lines, ignore_index=True)
    print(f"  normal data: {N_TRAIN_RUNS} train runs, {len(miner.drain.clusters)} templates, "
          f"{len(lines)} embedded lines over {lines['service'].nunique()} services")
    return {"miner": miner, "counts": pd.concat(counts).groupby(level=[0, 1]).sum(),
            "services": lines["service"].to_numpy(), "vecs": embed(lines["text"].tolist())}


# --- Indexes ----------------------------------------------------------------


def windows(rel):
    """Bin edges and the reference/control/fault windows from the relative log times."""
    lo, hi = np.ceil(rel.min() / BIN_SEC) * BIN_SEC, np.floor(rel.max() / BIN_SEC) * BIN_SEC
    half = np.floor(min(-lo / 2, hi) / BIN_SEC) * BIN_SEC
    if half < 3 * BIN_SEC:
        raise ValueError(f"too little log around the injection: full bins span [{lo:.0f}, {hi:.0f}) s")
    edges = np.arange(lo, hi + BIN_SEC, BIN_SEC)
    return edges, {"reference": (lo, -half), "control": (-half, 0), "fault": (0, half)}


def bin_indexes(df, edges, normal_counts, normal_vecs, embed):
    """Per-bin indexes of one scope; normal_counts (template -> lines) and normal_vecs are that scope's normal data."""
    n_bins = len(edges) - 1
    bins = np.floor((df["rel"].to_numpy() - edges[0]) / BIN_SEC).astype(int)
    df = df.assign(bin=bins)[(bins >= 0) & (bins < n_bins)]
    rng = np.random.default_rng(0)
    out = pd.DataFrame(np.nan, index=range(n_bins), columns=INDEXES)
    out[["volume", "above_info", "n_templates", "new_templates"]] = 0.0
    for b, g in df.groupby("bin"):
        counts = g["template"].value_counts()
        out.loc[b, "volume"] = len(g)
        out.loc[b, "above_info"] = g["above_info"].sum()
        out.loc[b, "above_info_ratio"] = g["above_info"].mean()
        out.loc[b, "n_templates"] = len(counts)
        out.loc[b, "template_entropy"] = entropy(counts.to_numpy(), base=2)
        out.loc[b, "new_templates"] = counts[~counts.index.isin(normal_counts.index)].sum()
        if len(normal_counts):
            union = normal_counts.index.union(counts.index)
            out.loc[b, "template_jsd"] = jensenshannon(normal_counts.reindex(union, fill_value=0),
                                                       counts.reindex(union, fill_value=0), base=2)
        if len(normal_vecs):
            lines = embed(g["text"].sample(min(N_PER_BIN, len(g)), random_state=rng).tolist())
            out.loc[b, "embed_dist"] = np.mean(1 - (lines @ normal_vecs.T).max(axis=1))
    out.insert(0, "t", edges[:-1])
    return out


def shift(series, t, window, ref_window):
    """2*|AUROC(window bins vs reference bins) - 0.5|; NaN when a window has no defined bins."""
    test = series[(t >= window[0]) & (t < window[1])].dropna().to_numpy()
    ref = series[(t >= ref_window[0]) & (t < ref_window[1])].dropna().to_numpy()
    if len(test) == 0 or len(ref) == 0:
        return np.nan
    auroc = mannwhitneyu(test, ref, alternative="two-sided").statistic / (len(test) * len(ref))
    return 2 * abs(auroc - 0.5)


# --- Plot -------------------------------------------------------------------


def plot_case(scopes, meta, wins, path):
    """One subplot per index; all services vs root cause, fault injection marked as in plot_node_prediction."""
    fig = make_subplots(rows=len(INDEXES), cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        subplot_titles=INDEXES)
    colors = {"all services": "#1f77b4", f"root cause: {meta['root_cause']}": "#d62728"}
    for (name, table), color in zip(scopes.items(), colors.values()):
        for row, index in enumerate(INDEXES, start=1):
            fig.add_trace(go.Scatter(x=table["t"], y=table[index], mode="lines", name=name,
                                     line=dict(width=2, color=color), legendgroup=name,
                                     showlegend=row == 1), row=row, col=1)
    fig.add_vrect(x0=wins["reference"][0], x1=wins["reference"][1], fillcolor="gray", opacity=0.12,
                  line_width=0, annotation_text="reference", annotation_position="top left")
    fig.add_vline(x=0, line=dict(color="black", width=2, dash="dot"),
                  annotation_text="fault injected", annotation_position="top left")
    if meta["t_recover"] is not None:
        fig.add_vline(x=meta["t_recover"] - meta["t0"], line=dict(color="green", width=2, dash="dash"),
                      annotation_text="fault removed", annotation_font_color="green")
    fig.update_xaxes(title_text="Seconds relative to injection", row=len(INDEXES), col=1)
    fig.update_layout(title=f"{meta['dataset']} — {meta['case']} (fault: {meta['fault']}, root cause: {meta['root_cause']})",
                      template="plotly_white", hovermode="x unified", height=220 * len(INDEXES))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path)


# --- Main -------------------------------------------------------------------


def analyse_case(loader, dataset, normal, out_dir, embed):
    frame, meta = loader()
    meta["dataset"] = dataset
    frame = prepare(frame, meta, copy.deepcopy(normal["miner"]))
    edges, wins = windows(frame["rel"])
    rc = meta["root_cause"]
    counts = normal["counts"]
    rc_counts = counts[counts.index.get_level_values(0) == rc].droplevel(0)
    scopes = {"all services": bin_indexes(frame, edges, counts.groupby(level=1).sum(), normal["vecs"], embed),
              f"root cause: {rc}": bin_indexes(frame[frame["service"] == rc], edges, rc_counts,
                                               normal["vecs"][normal["services"] == rc], embed)}
    plot_case(scopes, meta, wins, out_dir / dataset / f"{meta['case'].replace('/', '__')}.html")
    rows = []
    for scope, table in zip(["all", "root_cause"], scopes.values()):
        for index in INDEXES:
            rows.append({"dataset": dataset, "case": meta["case"], "fault": meta["fault"],
                         "root_cause": rc, "scope": scope, "index": index,
                         "shift_control": shift(table[index], table["t"], wins["control"], wins["reference"]),
                         "shift_fault": shift(table[index], table["t"], wins["fault"], wins["reference"])})
    print(f"  {meta['case']}: {len(frame)} lines, {frame['template'].nunique()} templates, "
          f"rc lines={int((frame['service'] == rc).sum())}, rc normal lines={int(rc_counts.sum())}, "
          f"window={wins}, levels={frame['level'].value_counts().to_dict()}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=list(PROCESSED),
                        default=["RE2-OB", "RE2-TT", "RCABENCH", "MICROCERL-HIPSTER", "MICROCERL-SOCKSHOP"])
    parser.add_argument("--n-cases", type=int, default=3, help="random test cases per dataset")
    parser.add_argument("--seed", type=int, default=0, help="seed of the case and train-run sampling")
    parser.add_argument("--split-seed", type=int, default=123, help="seed of the CV partitions (configs/*.yaml seed)")
    parser.add_argument("--fold", type=int, default=0, choices=range(CV_NUM_PARTITIONS))
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "log_anomaly")
    parser.add_argument("--device", default="cuda", help="torch device of the embedder")
    args = parser.parse_args()
    embedder = Embedder(args.device)

    rows = []
    for dataset in args.datasets:
        print(f"== {dataset}")
        rng = random.Random(args.seed)
        train, test = split_runs(dataset, args.split_seed, args.fold)
        loaders = run_loaders(dataset, train + test)
        missing = [k for k in train + test if k not in loaders]
        if missing:
            print(f"  {len(missing)} processed runs have no raw logs and are left out: {missing[:5]}")
        normal = build_normal(loaders, [k for k in train if k in loaders], embedder, rng)
        for key in rng.sample(sorted(k for k in test if k in loaders), args.n_cases):
            rows += analyse_case(loaders[key], dataset, normal, args.out, embedder)
    result = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "shifts.csv", index=False)
    with open(args.out / "run_args.json", "w") as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)

    result["fault_gt_control"] = result["shift_fault"] > result["shift_control"]
    summary = result.groupby(["dataset", "scope", "index"]).agg(
        shift_control_med=("shift_control", "median"), shift_fault_med=("shift_fault", "median"),
        frac_fault_gt_control=("fault_gt_control", "mean"), n_cases=("case", "nunique"))
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string())
    print(f"\nplots + shifts.csv in {args.out}")
