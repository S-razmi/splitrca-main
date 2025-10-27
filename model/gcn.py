# model/gcn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNEncoder(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, emb_dim: int, dropout: float = 0.0
    ):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim, normalize=True)
        self.conv2 = GCNConv(hidden_dim, emb_dim, normalize=True)
        self.dropout = dropout

    def forward(self, x, edge_index):
        # x: [N, F], edge_index: [2, E]
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        if self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        z = self.conv2(h, edge_index)
        return z
