from torch_geometric.data import InMemoryDataset, Data
import pickle, torch
from pathlib import Path


class GraphMinuteDataset(InMemoryDataset):
    def __init__(self, root, split="train"):
        super().__init__(root)
        self.samples = []
        target_dir = Path(root) / ("normal" if split == "train" else "abnormal")
        for pkl in target_dir.rglob("*.pkl"):
            with open(pkl, "rb") as f:
                obj = pickle.load(f)
            data = Data(
                x=obj["x"],
                edge_index=obj["edge_index"],
                y=torch.tensor([obj["label"]], dtype=torch.long),
            )
            self.samples.append(data)

    def len(self):
        return len(self.samples)

    def get(self, idx):
        return self.samples[idx]
