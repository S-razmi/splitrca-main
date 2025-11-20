import pickle
import torch
from torch_geometric.data import InMemoryDataset, Data


class GraphMinuteDataset(InMemoryDataset):
    def __init__(self, root):
        super().__init__(root)
        self.samples = []
        self.fault_ids = []
        self.run_ids = []
        faults_dir = [p for p in root.iterdir()]

        for fault in faults_dir:
            for path in fault.iterdir():
                root_cause = fault.name.split("_")[0]
                fault_type = fault.name.split("_")[1]
                ab_path = path / "abnormal.pkl"
                nr_path = path / "normal.pkl"
                with open(nr_path, "rb") as f:
                    sequence = pickle.load(f)  # list of 15 graphs
                with open(ab_path, "rb") as f:
                    sequence.extend(pickle.load(f))  # list of 15 graphs

                graphs = []
                for obj in sequence:
                    data = Data(
                        x=obj["x"],
                        edge_index=obj["edge_index"],
                        y=torch.tensor([obj["label"]], dtype=torch.long),
                        fault_type=fault_type,
                        root_cause=root_cause,
                    )
                    graphs.append(data)
                self.samples.append(graphs)
                self.fault_ids.append(fault.name)
                self.run_ids.append(path.name)
        print(f"Loaded {len(self.samples)} sequences from {root}")

    def len(self):
        return len(self.samples)

    def get(self, idx):
        return self.samples[idx]
