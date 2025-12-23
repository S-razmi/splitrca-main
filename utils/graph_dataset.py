import pickle
import torch
from torch_geometric.data import InMemoryDataset, Data
from utils.extract_graph_samples import extract_graph_samples

# class GraphMinuteDataset(InMemoryDataset):
#     def __init__(self, root):
#         super().__init__(root)
#         self.samples = []
#         self.fault_ids = []
#         self.run_ids = []
#         faults_dir = [p for p in root.iterdir()]

#         for fault in faults_dir:
#             for path in fault.iterdir():
#                 seq_path = path / "sequence.pkl"
#                 with open(seq_path, "rb") as f:
#                     sequence = pickle.load(f)  # list of 15 graphs

#                 graphs = []
#                 for obj in sequence:
#                     data = Data(
#                         x=obj["x"],
#                         edge_index=obj["edge_index"],
#                         y=torch.tensor([obj["label"]], dtype=torch.long),
#                         fault_type=obj["fault_type"],
#                         root_cause=obj["root_cause"],
#                         run=obj["run"],
#                         node_names=obj["node_names"],
#                     )
#                     graphs.append(data)
#                 self.samples.append(graphs)
#                 self.fault_ids.append(fault.name)
#                 self.run_ids.append(path.name)
#         print(f"Loaded {len(self.samples)} sequences from {root}")

#     def len(self):
#         return len(self.samples)

#     def get(self, idx):
#         return self.samples[idx]

class GraphMinuteDataset(InMemoryDataset):
    def __init__(self, root, from_cache=False):
        super().__init__(root)
        self.samples = []
        self.fault_ids = []
        self.run_ids = []
        faults_dir = [p for p in root.iterdir()]

        for fault in faults_dir:
            # list of 15 graphs
            for path in fault.iterdir():
                if from_cache:
                    seq_path = path / "sequence.pkl"
                    with open(seq_path, "rb") as f:
                        sequence = pickle.load(f)
                else:
                    sequence = extract_graph_samples(
                        fault_folder=path,
                        delta_minutes=0,
                        save=True,
                        save_root=root,
                    )
                graphs = []
                for obj in sequence:
                    data = Data(
                        x=obj["x"],
                        edge_index=obj["edge_index"],
                        y=torch.tensor([obj["label"]], dtype=torch.long),
                        fault_type=obj["fault_type"],
                        root_cause=obj["root_cause"],
                        run=obj["run"],
                        node_names=obj["node_names"],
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
