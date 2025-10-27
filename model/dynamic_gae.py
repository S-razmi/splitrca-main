# model/dynamic_gae.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class DynamicGraphAutoencoder(nn.Module):
    """
    Inputs: a sequence (list) of PyG Batch graphs of length T
      - each Batch has: x: [sum_N, F], edge_index, batch: [sum_N]
    Assumptions:
      - same node ordering & count per graph within a batch across the sequence (your pipeline does this)
    Outputs:
      - x_recon: reconstruction of last timestep node features, shape [sum_N, F]
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, emb_dim: int = 32):
        super().__init__()
        # per-timestep encoder (GCN → node embeddings)
        self.gnn1 = GCNConv(in_dim, hidden_dim, normalize=True)
        self.gnn2 = GCNConv(hidden_dim, emb_dim, normalize=True)

        # temporal encoder across time (per-node GRU)
        self.gru = nn.GRU(input_size=emb_dim, hidden_size=emb_dim, batch_first=True)

        # decoder back to feature space
        self.decoder = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode_timestep(self, batch):
        h = self.gnn1(batch.x, batch.edge_index)
        h = F.leaky_relu(h, 0.1)
        z = self.gnn2(h, batch.edge_index)
        return z  # [sum_N, emb_dim]

    def forward(self, sequence):
        """
        sequence: list of Batch graphs [B_t], t=1..T (same batching each t)
        Returns:
          x_recon: [sum_N, in_dim] reconstruction of last timestep's node features
          last_batch: the last Batch (for reading .x, .batch, etc.)
          z_last: latent node embeddings after GRU (for optional use)
        """
        T = len(sequence)
        # if T < 2:
        #     raise ValueError("Need a window length >= 2 (past -> reconstruct last).")

        # 1) GCN on each timestep → collect per-node embeddings
        Z = []
        base_nodes = sequence[0].x.size(0)
        for t in range(T):
            z_t = self.encode_timestep(sequence[t])  # [sum_N, emb_dim]
            # sanity: keep same node count across timesteps
            if z_t.size(0) != base_nodes:
                raise RuntimeError(
                    "Mismatch in node counts across timesteps in the batch."
                )
            Z.append(z_t)

        # 2) Stack into [sum_N, T, emb_dim] as GRU input (per-node temporal modeling)
        Z = torch.stack(
            Z, dim=1
        )  # [sum_N, T, emb_dim] because default stack dim=1 after manual swap
        # The above gives [sum_N, T, emb_dim] if we collected [sum_N, emb_dim] per t and stacked on dim=1.

        # 3) GRU over time (batch_first=True expects [B, T, F]). Here B=sum_N (nodes-as-batch).
        out, h_n = self.gru(Z)  # out: [sum_N, T, emb_dim], h_n: [1, sum_N, emb_dim]
        z_last = out[:, -1, :]  # [sum_N, emb_dim] representation for last timestep

        # 4) Decode per-node → feature reconstruction of last timestep
        x_recon = self.decoder(z_last)  # [sum_N, in_dim]
        last_batch = sequence[-1]
        return x_recon, last_batch, z_last

    @staticmethod
    def reconstruction_loss(x_recon, last_batch, reduction="mean"):
        """
        MSE between recon and the true last-timestep features.
        Returns:
          loss, node_errors (per node), graph_errors (per graph in batch)
        """
        x_true = last_batch.x  # [sum_N, F]
        mse_per_node = ((x_recon - x_true) ** 2).mean(dim=1)  # [sum_N]
        if reduction == "mean":
            loss = mse_per_node.mean()
        elif reduction == "sum":
            loss = mse_per_node.sum()
        else:
            loss = mse_per_node.mean()

        # aggregate per-graph errors for scoring
        batch_idx = last_batch.batch  # [sum_N] graph ids
        # use torch_scatter if available; fallback to manual (slower) if needed
        try:
            import torch_scatter

            graph_errors = torch_scatter.scatter_mean(mse_per_node, batch_idx, dim=0)
        except Exception:
            # fallback: per-graph mean via loop (avoid if big)
            num_graphs = int(batch_idx.max().item()) + 1
            graph_errors = []
            for gid in range(num_graphs):
                mask = batch_idx == gid
                graph_errors.append(
                    mse_per_node[mask].mean()
                    if mask.any()
                    else torch.tensor(0.0, device=x_true.device)
                )
            graph_errors = torch.stack(graph_errors, dim=0)

        return loss, mse_per_node.detach(), graph_errors.detach()
