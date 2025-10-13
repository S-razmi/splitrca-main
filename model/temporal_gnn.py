import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
import torch_scatter


class TemporalGNN(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes):
        super().__init__()
        self.gnn = GCNConv(in_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, sequence):
        # sequence: list of Batched graphs (length T)
        embeddings = []
        for batch in sequence:
            x = self.gnn(batch.x, batch.edge_index)
            x = torch.relu(x)
            # global pooling per graph (mean over nodes)
            pooled = torch_scatter.scatter_mean(x, batch.batch, dim=0)
            embeddings.append(pooled)

        # shape: [B, T, hidden_dim]
        seq_tensor = torch.stack(embeddings, dim=1)

        # Temporal modeling with GRU
        out, _ = self.gru(seq_tensor)
        final = out[:, -1, :]  # last timestep
        return self.fc(final)
