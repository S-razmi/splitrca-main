import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import Any
from preprocess.extract_samples import extract_samples
from utils.h5_io import load_sequence_h5
from preprocess.call_features import NAMES as CALL_FEATURES, load_call_features
from preprocess.misc import (
    get_original_path,
    TRACE_FEATURE_PREFIX,
    LOG_FEATURE_PREFIXES,
)
from pathlib import Path


@dataclass
class Data:
    x: torch.Tensor
    y: torch.Tensor
    fault_type: str
    root_cause: str
    run: str
    node_info: Any
    feature_names: Any
    artifact_dir: str
    node_feature_mask: Any = (
        None  # [N, F_total] bool tensor — which features each node actually has
    )

    def to(self, device):
        self.x = self.x.to(device)
        self.y = self.y.to(device)
        if self.node_feature_mask is not None:
            self.node_feature_mask = self.node_feature_mask.to(device)
        return self

    def clone(self):
        return Data(
            x=self.x.clone(),
            y=self.y.clone(),
            fault_type=self.fault_type,
            root_cause=self.root_cause,
            run=self.run,
            node_info=self.node_info,
            feature_names=self.feature_names,
            artifact_dir=self.artifact_dir,
            node_feature_mask=(
                self.node_feature_mask.clone()
                if self.node_feature_mask is not None
                else None
            ),
        )

    def get(self, key, default=None):
        return getattr(self, key, default)


def run_names(root, excluded_runs):
    """Every run of a dataset as "fault/run", in the order FaultsDataset loads them."""
    faults = sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")), key=lambda p: p.name)
    names = [f"{fault.name}/{path.name}" for fault in faults for path in sorted(fault.iterdir(), key=lambda p: p.name)]
    return [name for name in names if name not in excluded_runs]


class FaultsDataset(Dataset):
    def __init__(
        self,
        root,
        from_cache,
        input_freq,
        exclude_features,
        use_logs,
        use_traces,
        use_metrics,
        excluded_runs,
        call_features,
        only_runs=None,  # set of "fault/run": load only these runs (None = all)
    ):
        if call_features not in ("none", "add", "only"):
            raise ValueError(f"call_features must be none, add or only, got {call_features!r}")
        self.samples = []
        self.fault_ids = []
        self.run_ids = []
        faults_dir = sorted(
            (
                p
                for p in root.iterdir()
                if p.is_dir() and not p.name.startswith("_")
            ),
            key=lambda p: p.name,
        )

        found_excluded = set()
        for fault in faults_dir:
            # list of 15 graphs
            for path in sorted(fault.iterdir(), key=lambda p: p.name):
                if f"{fault.name}/{path.name}" in excluded_runs:
                    print(f"Excluding run {fault.name}/{path.name} (excluded_runs)")
                    found_excluded.add(f"{fault.name}/{path.name}")
                    continue
                if only_runs is not None and f"{fault.name}/{path.name}" not in only_runs:
                    continue
                if from_cache:
                    seq_path = path / "sequence.h5"
                    if seq_path.exists():
                        sequence = load_sequence_h5(seq_path)
                    else:
                        print(f"Sequence not found for {path}, extracting...")
                        fault_folder = get_original_path(
                            processed_path=path, original_root=Path("data")
                        )
                        sequence = extract_samples(
                            fault_folder=fault_folder,
                            traces_path=fault_folder,
                            metrics_path=fault_folder,
                            save=True,
                            input_freq=input_freq,
                        )
                else:
                    print(f"extracting graph for {path}...")
                    fault_folder = get_original_path(
                        processed_path=path, original_root=Path("data")
                    )
                    sequence = extract_samples(
                        fault_folder=fault_folder,
                        traces_path=fault_folder,
                        metrics_path=fault_folder,
                        save=True,
                        input_freq=input_freq,
                    )
                if call_features != "none":  # the pods' outgoing-call features (preprocess/call_features.py), as more columns
                    cx, cmask, cnames = load_call_features(path)
                    mask = sequence["node_feature_mask"]
                    sequence["x"] = torch.cat([sequence["x"], torch.from_numpy(cx)], dim=2)
                    sequence["node_feature_mask"] = torch.cat([mask, torch.from_numpy(cmask).to(mask.dtype)], dim=1)
                    sequence["feature_names"] = list(sequence["feature_names"]) + cnames
                service_names = [
                    n for n, v in sequence["node_info"].items() if v[1] == 1
                ]
                node_filter_idx = [
                    sequence["node_info"][n][0] for n in service_names
                ]
                x = sequence["x"][:, node_filter_idx, :]
                node_info = {
                    n: [new_idx, 1.0] for new_idx, n in enumerate(service_names)
                }

                feature_names = sequence["feature_names"]
                node_feature_mask = sequence["node_feature_mask"][node_filter_idx, :]

                # Keep a feature unless it matches an explicit exclusion pattern, or
                # belongs to a signal category (trace / log / metric) disabled via
                # use_traces / use_logs / use_metrics. Trace and log features are
                # identified by name prefix; anything left over is a metric.
                keep_indices = [
                    i
                    for i, name in enumerate(feature_names)
                    if not (exclude_features and any(p in name for p in exclude_features))
                    and not (name.startswith(TRACE_FEATURE_PREFIX) and not use_traces)
                    and not (call_features == "only" and name.startswith(TRACE_FEATURE_PREFIX) and name not in CALL_FEATURES)
                    and not (name.startswith(LOG_FEATURE_PREFIXES) and not use_logs)
                    and not (
                        not name.startswith(TRACE_FEATURE_PREFIX)
                        and not name.startswith(LOG_FEATURE_PREFIXES)
                        and not use_metrics
                    )
                ]
                if len(keep_indices) != len(feature_names):
                    x = x[:, :, keep_indices]
                    feature_names = [feature_names[i] for i in keep_indices]
                    node_feature_mask = node_feature_mask[:, keep_indices]

                data = Data(
                    x=x,
                    y=torch.as_tensor(sequence["label"]),
                    fault_type=sequence["fault_type"],
                    root_cause=sequence["root_cause"],
                    run=sequence["run"],
                    node_info=node_info,
                    feature_names=feature_names,
                    artifact_dir=str(path.resolve()),
                    node_feature_mask=node_feature_mask,
                )
                self.samples.append(data)
                self.fault_ids.append(fault.name)
                self.run_ids.append(path.name)

        missing = set(excluded_runs) - found_excluded
        if missing:
            raise ValueError(f"{root.name}: excluded_runs not found in the dataset: {sorted(missing)}")

        # Every run must have the same service nodes in the same order (runs are stacked per node).
        for s, fault_id, run_id in zip(self.samples, self.fault_ids, self.run_ids):
            if list(s.node_info) != list(self.samples[0].node_info):
                raise ValueError(
                    f"{root.name}/{fault_id}/{run_id}: service nodes {list(s.node_info)} differ from "
                    f"{self.fault_ids[0]}/{self.run_ids[0]}: {list(self.samples[0].node_info)}"
                )
        print(f"Loaded {len(self.samples)} sequences from {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
