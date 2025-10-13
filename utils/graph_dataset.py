import pickle
import torch
from torch_geometric.data import InMemoryDataset, Data
from pathlib import Path


class GraphMinuteDataset(InMemoryDataset):
    def __init__(self, root, split="train"):
        super().__init__(root)
        self.samples = []

        target_keyword = "normal" if split == "train" else "abnormal"

        for pkl_path in Path(root).rglob("*.pkl"):
            if target_keyword in pkl_path.stem.lower():
                with open(pkl_path, "rb") as f:
                    sequence = pickle.load(f)  # list of 15 graphs

                graphs = []
                for obj in sequence:
                    data = Data(
                        x=torch.tensor(obj["x"], dtype=torch.float),
                        edge_index=torch.tensor(obj["edge_index"], dtype=torch.long),
                        y=torch.tensor([obj["label"]], dtype=torch.long),
                    )
                    graphs.append(data)
                self.samples.append(graphs)

        print(f"Loaded {len(self.samples)} {target_keyword} sequences from {root}")

    def len(self):
        return len(self.samples)

    def get(self, idx):
        return self.samples[idx]
