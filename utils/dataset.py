import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import Any
from preprocess.extract_samples import extract_samples
from utils.h5_io import load_sequence_h5
from preprocess.misc import get_original_path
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
            node_feature_mask=(
                self.node_feature_mask.clone()
                if self.node_feature_mask is not None
                else None
            ),
        )

    def get(self, key, default=None):
        return getattr(self, key, default)


class FaultsDataset(Dataset):
    def __init__(
        self, root, from_cache=False, input_freq="1min", exclude_features=None
    ):
        self.samples = []
        self.fault_ids = []
        self.run_ids = []
        faults_dir = [p for p in root.iterdir() if not p.name.startswith("_")]

        for fault in faults_dir:
            # list of 15 graphs
            for path in fault.iterdir():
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
                            logsts_path=path,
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
                        logsts_path=path,
                        traces_path=fault_folder,
                        metrics_path=fault_folder,
                        save=True,
                        input_freq=input_freq,
                    )
                x = sequence["x"]
                feature_names = sequence["feature_names"]
                node_feature_mask = sequence["node_feature_mask"]

                if exclude_features:
                    # Find indices of features that do NOT match any exclusion pattern
                    keep_indices = [
                        i
                        for i, name in enumerate(feature_names)
                        if not any(pattern in name for pattern in exclude_features)
                    ]
                    x = x[:, :, keep_indices]
                    feature_names = [feature_names[i] for i in keep_indices]
                    node_feature_mask = node_feature_mask[:, keep_indices]

                data = Data(
                    x=x,
                    y=torch.tensor([sequence["label"]]),
                    fault_type=sequence["fault_type"],
                    root_cause=sequence["root_cause"],
                    run=sequence["run"],
                    node_info=sequence["node_info"],
                    feature_names=feature_names,
                    node_feature_mask=node_feature_mask,
                )
                self.samples.append(data)
                self.fault_ids.append(fault.name)
                self.run_ids.append(path.name)
        print(f"Loaded {len(self.samples)} sequences from {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
