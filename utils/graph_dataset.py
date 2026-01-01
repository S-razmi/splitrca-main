import pickle
import torch
from torch_geometric.data import InMemoryDataset, Data
from utils.extract_graph_samples import extract_graph_samples
from utils.misc import get_original_path
from pathlib import Path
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
                    try:
                        seq_path = path / "sequence.pkl"
                        with open(seq_path, "rb") as f:
                            sequence = pickle.load(f)
                    except FileNotFoundError:
                        print(f"Sequence not found for {path}, extracting...")
                        fault_folder = get_original_path(processed_path=path,original_root=Path("data"))
                        sequence = extract_graph_samples(
                            fault_folder=fault_folder,
                            logsts_path=path,
                            traces_path=fault_folder,
                            metrics_path=fault_folder,
                            save=True,
                        )
                else:
                    print(f"extracting graph for {path}...")
                    fault_folder = get_original_path(processed_path=path,original_root=Path("data"))
                    sequence = extract_graph_samples(
                        fault_folder=fault_folder,
                        logsts_path=path,
                        traces_path=fault_folder,
                        metrics_path=fault_folder,
                        save=True,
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
                        node_masks=obj["node_masks"]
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
