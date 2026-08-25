import json
from pathlib import Path

import h5py
import numpy as np
import torch


def save_sequence_h5(graph_samples: list, path: Path) -> None:
    """Write a list of per-timestep sample dicts (as produced by extract_samples)
    to a single HDF5 file: x/label/timestamp as [T,...] datasets, node_feature_mask
    as a [N,F] dataset (constant across timesteps), everything else as attributes.
    """
    first = graph_samples[0]
    x_stack = torch.stack([g["x"] for g in graph_samples]).numpy().astype(np.float32)
    labels = np.array([g["label"] for g in graph_samples], dtype=np.int8)
    timestamps = np.array([g["timestamp"] for g in graph_samples], dtype=np.float64)
    node_feature_mask = first["node_feature_mask"]

    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=x_stack, compression="gzip", compression_opts=4, shuffle=True)
        f.create_dataset("label", data=labels)
        f.create_dataset("timestamp", data=timestamps)
        if node_feature_mask is not None:
            f.create_dataset(
                "node_feature_mask",
                data=node_feature_mask.numpy(),
                compression="gzip",
                shuffle=True,
            )
        f.attrs["feature_names"] = json.dumps(first["feature_names"])
        f.attrs["node_info"] = json.dumps(first["node_info"])
        f.attrs["root_cause"] = first["root_cause"]
        f.attrs["fault_type"] = first["fault_type"]
        f.attrs["experiment"] = first["experiment"]
        f.attrs["run"] = first["run"]


def load_sequence_h5(path: Path) -> list:
    """Reconstruct the list-of-per-timestep-dicts shape used by every consumer
    of extract_samples' output, from an HDF5 file written by save_sequence_h5.
    """
    with h5py.File(path, "r") as f:
        x = torch.from_numpy(f["x"][:])
        labels = f["label"][:]
        timestamps = f["timestamp"][:]
        node_feature_mask = (
            torch.from_numpy(f["node_feature_mask"][:]) if "node_feature_mask" in f else None
        )
        feature_names = json.loads(f.attrs["feature_names"])
        node_info = json.loads(f.attrs["node_info"])
        root_cause = f.attrs["root_cause"]
        fault_type = f.attrs["fault_type"]
        experiment = f.attrs["experiment"]
        run = f.attrs["run"]

    return [
        {
            "x": x[i],
            "label": int(labels[i]),
            "timestamp": float(timestamps[i]),
            "root_cause": root_cause,
            "fault_type": fault_type,
            "experiment": experiment,
            "run": run,
            "node_info": node_info,
            "feature_names": feature_names,
            "node_feature_mask": node_feature_mask,
        }
        for i in range(x.shape[0])
    ]
