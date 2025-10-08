# model/dyn_gae.py
import torch
import torch.nn as nn
from .gcn import GCNEncoder


class DynamicGraphAutoencoder(nn.Module):
    """
    Snapshot-wise GCN encoder + MLP decoder with temporal-smoothness regularization.
    - Reconstruction head targets node features X_t.
    - Temporal smoothness: ||Z_t - Z_{t-1}||^2
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        emb_dim: int,
        dec_hidden: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = GCNEncoder(in_dim, hidden_dim, emb_dim, dropout=dropout)
        self.decoder = nn.Sequential(
            nn.Linear(emb_dim, dec_hidden), nn.ReLU(), nn.Linear(dec_hidden, in_dim)
        )

    def forward(self, x_t, edge_index_t, z_prev=None, lambda_smooth: float = 0.0):
        """
        Returns:
          z_t: [N, D]
          x_hat_t: [N, F]
          loss_recon: scalar
          loss_smooth: scalar
        """
        z_t = self.encoder(x_t, edge_index_t)
        x_hat_t = self.decoder(z_t)

        loss_recon = torch.mean((x_t - x_hat_t) ** 2)

        loss_smooth = torch.tensor(0.0, device=x_t.device)
        if z_prev is not None and lambda_smooth > 0:
            loss_smooth = torch.mean((z_t - z_prev) ** 2)

        return z_t, x_hat_t, loss_recon, loss_smooth
