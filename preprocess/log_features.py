"""Log features shared by the RE2, RCABench and MicroCERL preprocessors.

Every dataset gets the same five features per step and node:
    log_template_entropy  Shannon entropy (bits) of the step's template distribution
    log_n_templates       distinct templates in the step
    log_above_info_ratio  share of the step's lines with level WARN or higher
    log_template_jsd      Jensen-Shannon distance to the node's normal template distribution
    log_new_templates     lines whose template never occurs in the node's normal data
The first three are computed in preprocessing. The last two depend on the CV fold (normal
data = label-0 steps of the fold's train runs): preprocessing writes zeros plus the per-step
template counts (TEMPLATE_COUNTS_FILE), and fill_fold_log_features fills them after the split.
Templates come from one Drain miner per dataset (TEMPLATE_MAP_FILE), so template ids are
shared by all runs of a dataset. A step without log lines has all features 0.
Node mask (all five features): the node logs at least one line in the run window.
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

LOG_FEATURES = (
    "log_template_entropy",
    "log_n_templates",
    "log_above_info_ratio",
    "log_template_jsd",
    "log_new_templates",
)
FOLD_LOG_FEATURES = ("log_template_jsd", "log_new_templates")
TEMPLATE_MAP_FILE = "log_template_map.parquet"  # dataset root: head -> template id
TEMPLATE_COUNTS_FILE = "log_templates.parquet"  # run dir: step, node, template, count

# Level taken from the level field when filled, otherwise from the first level token in the message.
LEVEL_ALIASES = {"WARNING": "WARN", "CRITICAL": "FATAL"}
ABOVE_INFO = frozenset({"WARN", "ERROR", "SEVERE", "FATAL"})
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


def log_level(level_field: pd.Series, message: pd.Series) -> pd.Series:
    """Level field (upper-cased) when filled, else the first level token in the message, else UNKNOWN."""
    field = level_field.fillna("").astype(str).str.strip().str.upper()
    parsed = message.astype(str).str.extract(LEVEL_RE, expand=False).fillna("UNKNOWN")
    return field.where(field != "", parsed).replace(LEVEL_ALIASES)


def is_above_info(level_field: pd.Series, message: pd.Series) -> pd.Series:
    return log_level(level_field, message).isin(ABOVE_INFO)


def mask_message(message: str) -> str:
    """Message with IDs/numbers masked and JSON/key=value punctuation as whitespace."""
    for pattern, repl in MASKS:
        message = pattern.sub(repl, message)
    return " ".join(DELIMITERS.sub(" ", message).split())


def message_heads(messages: pd.Series) -> pd.Series:
    """Drain input of every line: its first MAX_TOKENS masked tokens (each distinct message masked once)."""
    messages = messages.astype(str)
    heads = {m: " ".join(mask_message(m).split()[:MAX_TOKENS]) for m in messages.unique()}
    return messages.map(heads)


def fit_template_map(head_lists, path: Path):
    """One Drain miner over the distinct heads of all runs, fed in the given order; saves head -> template id."""
    config = TemplateMinerConfig()
    config.drain_depth = 4
    config.drain_sim_th = 0.4
    config.max_children = 100
    miner = TemplateMiner(config=config)
    ids = {}
    for heads in head_lists:
        for head in heads:
            if head not in ids:
                ids[head] = miner.add_log_message(head)["cluster_id"]
    tmp = path.with_suffix(".tmp")
    pd.DataFrame({"head": list(ids), "template": list(ids.values())}).to_parquet(tmp, index=False)
    tmp.replace(path)
    print(f"Fitted {len(miner.drain.clusters)} log templates over {len(ids)} message heads -> {path}")


@lru_cache(maxsize=4)
def load_template_map(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Log template map not found: {path}")
    df = pd.read_parquet(path)
    return dict(zip(df["head"], df["template"]))


def log_tensor(lines: pd.DataFrame, nodes: list, n_steps: int, template_map: dict):
    """lines [step, node, head, above_info] -> x [T, N, len(LOG_FEATURES)] (fold features 0), mask [N, F],
    template counts [step, node, template, count]. Lines outside [0, n_steps) or of other nodes are dropped."""
    lines = lines[(lines["step"] >= 0) & (lines["step"] < n_steps) & lines["node"].isin(nodes)]
    template = lines["head"].map(template_map)
    if template.isna().any():
        raise ValueError(f"{int(template.isna().sum())} log lines have a message head missing from the template map")
    lines = lines.assign(template=template.astype(np.int64))
    counts = lines.groupby(["step", "node", "template"]).size().rename("count").reset_index()

    x = np.zeros((n_steps, len(nodes), len(LOG_FEATURES)), dtype=np.float32)
    mask = np.zeros((len(nodes), len(LOG_FEATURES)), dtype=bool)
    if counts.empty:  # no log line in the window: all features 0 and masked
        return x, mask, counts
    node_idx = {n: i for i, n in enumerate(nodes)}
    p = counts["count"] / counts.groupby(["step", "node"])["count"].transform("sum")
    per_step = counts.assign(plogp=-p * np.log2(p)).groupby(["step", "node"]).agg(
        entropy=("plogp", "sum"), n_templates=("template", "size"))
    per_step["above_info_ratio"] = lines.groupby(["step", "node"])["above_info"].mean()
    s = per_step.index.get_level_values("step").to_numpy()
    n = per_step.index.get_level_values("node").map(node_idx).to_numpy()
    x[s, n, LOG_FEATURES.index("log_template_entropy")] = per_step["entropy"].to_numpy()
    x[s, n, LOG_FEATURES.index("log_n_templates")] = per_step["n_templates"].to_numpy()
    x[s, n, LOG_FEATURES.index("log_above_info_ratio")] = per_step["above_info_ratio"].to_numpy()

    mask[[node_idx[v] for v in counts["node"].unique()], :] = True
    return x, mask, counts


def write_template_counts(counts: pd.DataFrame, run_dir: Path):
    tmp = run_dir / (TEMPLATE_COUNTS_FILE + ".tmp")
    counts.astype({"step": np.int32, "template": np.int32, "count": np.int32}).to_parquet(tmp, index=False)
    tmp.replace(run_dir / TEMPLATE_COUNTS_FILE)


# --- Fold-dependent features (training time) --------------------------------


def _samples(subset):
    return [subset.dataset[i] for i in subset.indices]


def _dense(counts, node_names, n_templates):
    """counts of one run -> {node: [T_rows, K] block}; rows = (step, node) groups."""
    out = {}
    for node, g in counts[counts["node"].isin(node_names)].groupby("node"):
        steps = np.sort(g["step"].unique())
        block = np.zeros((len(steps), n_templates))
        block[np.searchsorted(steps, g["step"].to_numpy()), g["template"].to_numpy()] = g["count"].to_numpy()
        out[node] = (steps, block)
    return out


def _js_distance(p_counts, q_counts):
    """Row-wise Jensen-Shannon distance (base 2) between count rows of P [R, K] and Q [R, K]."""
    p = p_counts / p_counts.sum(axis=1, keepdims=True)
    q = q_counts / q_counts.sum(axis=1, keepdims=True)
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(p > 0, p * np.log2(p / m), 0.0).sum(axis=1)
        kl_q = np.where(q > 0, q * np.log2(q / m), 0.0).sum(axis=1)
    return np.sqrt(np.clip((kl_p + kl_q) / 2, 0.0, 1.0))


def fill_fold_log_features(train_ds, other_ds: list):
    """Fill FOLD_LOG_FEATURES of every sample in place. Normal data of a node = its template counts over
    the label-0 steps of the train runs; a train run is compared without its own counts (leave-one-out).
    A node without normal data has every template new: jsd 1, new_templates = all its lines."""
    samples = _samples(train_ds) + [s for ds in other_ds for s in _samples(ds)]
    names = samples[0].feature_names
    present = [f for f in FOLD_LOG_FEATURES if f in names]
    if not present:
        return
    counts = [pd.read_parquet(Path(s.artifact_dir) / TEMPLATE_COUNTS_FILE) for s in samples]
    if all(len(c) == 0 for c in counts):
        return  # the dataset has no log lines (e.g. MicroCERL bookinfo): features stay 0 and masked
    n_templates = 1 + max(int(c["template"].max()) for c in counts if len(c))
    blocks = [_dense(c, set(s.node_info), n_templates) for s, c in zip(samples, counts)]

    def normal_counts(sample, block):
        normal_steps = np.flatnonzero(sample.y.cpu().numpy() == 0)
        return {node: b[np.isin(steps, normal_steps)].sum(axis=0) for node, (steps, b) in block.items()}

    n_train = len(train_ds.indices)
    own = [normal_counts(s, b) for s, b in zip(samples[:n_train], blocks[:n_train])]
    reference = {}
    for run in own:
        for node, c in run.items():
            reference[node] = reference.get(node, 0) + c

    for i, (sample, block) in enumerate(zip(samples, blocks)):
        if sample.feature_names != names:
            raise ValueError(f"{sample.run}: feature names differ from the first sample")
        x = sample.x.numpy()
        for node, (steps, b) in block.items():
            ref = reference.get(node, np.zeros(n_templates))
            if i < n_train:
                ref = ref - own[i].get(node, 0)
            n = sample.node_info[node][0]
            if ref.sum() > 0:
                jsd = _js_distance(b, np.broadcast_to(ref, b.shape))
            else:
                jsd = np.ones(len(steps))
            new = b[:, ref == 0].sum(axis=1)
            if "log_template_jsd" in present:
                x[steps, n, names.index("log_template_jsd")] = jsd
            if "log_new_templates" in present:
                x[steps, n, names.index("log_new_templates")] = new
        sample.x = torch.from_numpy(x)
