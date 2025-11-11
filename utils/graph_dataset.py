import pickle
import torch
from torch_geometric.data import InMemoryDataset, Data
from pathlib import Path


class GraphMinuteDataset(InMemoryDataset):
    def __init__(self, root):
        """
        Load all runs (one per fault) from a testbed directory (e.g., ./data/RE2-OB).
        Each sequence (normal + abnormal) is flattened into per-minute graph samples.
        Adds fault type and root cause to each graph.
        """
        super().__init__(root)
        self.samples = []

        root_cause = root.name.split("_")[0]
        fault_label = root.name.split("_")[1]
        run_dirs = [r for r in root.iterdir() if r.is_dir()]
        if not run_dirs:
            print(f"⚠️ No runs found in {root}, skipping")
            return

        # ✅ Only use the *first run* per fault type
        run_dir = run_dirs[0]

        nr_path = run_dir / "normal.pkl"
        ab_path = run_dir / "abnormal.pkl"

        if not nr_path.exists() or not ab_path.exists():
            print(f"⚠️ Missing files in {run_dir}, skipping")
            return

        try:
            with open(nr_path, "rb") as f:
                normal_seq = pickle.load(f)
            with open(ab_path, "rb") as f:
                abnormal_seq = pickle.load(f)
        except Exception as e:
            print(f"❌ Failed loading from {run_dir}: {e}")
            return

        # ✅ Concatenate normal + abnormal sequences
        full_sequence = normal_seq + abnormal_seq

        # ✅ Convert to graph samples with metadata
        for obj in full_sequence:
            label = int(obj.get("label", 0))

            data = Data(
                x=obj["x"],
                edge_index=obj["edge_index"],
                y=torch.tensor([label], dtype=torch.long),
            )

            # Attach metadata
            data.fault_type = fault_label
            data.root_cause = root_cause
            data.run = run_dir.name
            data.timestamp = obj.get("timestamp", None)

            self.samples.append(data)

        print(f"✅ Loaded {len(self.samples)} total graph samples from {root}")

    def len(self):
        return len(self.samples)

    def get(self, idx):
        return self.samples[idx]
