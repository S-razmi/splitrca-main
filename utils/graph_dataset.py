import pickle
import torch
from torch_geometric.data import InMemoryDataset, Data
from pathlib import Path


class GraphMinuteDataset(InMemoryDataset):
    def __init__(self, root, split="Train"):
        super().__init__(root)
        self.samples = []

        dir = root / split
        faults_dir = [p for p in dir.iterdir()]

        for fault in faults_dir:
            for path in fault.iterdir():
                ab_path = path / "abnormal.pkl"
                nr_path = path / "normal.pkl"
                with open(nr_path, "rb") as f:
                    sequence = pickle.load(f)  # list of 15 graphs
                if split == "Test":
                    with open(ab_path, "rb") as f:
                        sequence.extend(pickle.load(f))  # list of 15 graphs

                graphs = []
                for obj in sequence:
                    data = Data(
                        x=obj["x"],
                        edge_index=obj["edge_index"],
                        y=torch.tensor([obj["label"]], dtype=torch.long),
                    )
                    graphs.append(data)
                self.samples.append(graphs)

        print(f"Loaded {len(self.samples)} {split} sequences from {root}")

    def len(self):
        return len(self.samples)

    def get(self, idx):
        return self.samples[idx]
