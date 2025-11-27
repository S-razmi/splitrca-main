import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv


class AttentionPooling(nn.Module):
    """
    Aggregates variable length sequence [Batch, T, Hidden] -> [Batch, Hidden]
    invariant to the length T.
    """

    def __init__(self, hidden_dim, attn_dim=1):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.attn_dim = attn_dim

    def forward(self, x):
        # x: [Batch, T, Hidden]
        weights = F.softmax(self.attn(x), dim=self.attn_dim)  # [Batch, T, 1]
        out = torch.sum(x * weights, dim=self.attn_dim)  # [Batch, Hidden]
        return out, weights


class GlobalFedRCA(nn.Module):
    def __init__(self, num_node_features=830, hidden_dim=64):
        super().__init__()

        # === SHARED (Uploaded to Server) ===
        self.pub_gnn = GATv2Conv(
            num_node_features, hidden_dim, heads=4, concat=False
        )  # heads=4 -> hidden_dim
        self.pub_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.pub_pool = AttentionPooling(hidden_dim, attn_dim=1)

        # Shared decoder body (critical for latent space alignment!)
        self.pub_shared_decoder_body = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )


class LocalFedRCA(nn.Module):
    def __init__(self, num_node_features=830, hidden_dim=64):
        super().__init__()

        # === SHARED (Uploaded to Server) ===
        self.pub_gnn = GATv2Conv(
            num_node_features, hidden_dim, heads=4, concat=False
        )  # heads=4 -> hidden_dim
        self.pub_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.pub_pool = AttentionPooling(hidden_dim)

        # Shared decoder body (critical for latent space alignment!)
        self.pub_shared_decoder_body = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # === PRIVATE (Never Leaves Client) ===
        self.priv_gnn = GCNConv(num_node_features, hidden_dim)
        self.priv_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.priv_pool = AttentionPooling(hidden_dim)

        # Private reconstruction head (adapts to local distribution)
        self.priv_recon_head = nn.Linear(hidden_dim, num_node_features)

    def forward(self, snapshot_sequence):
        """
        snapshot_sequence: List[Data] of length T (sliding window)
        Each Data has: x, edge_index, batch
        """
        pub_node_embeds = []
        priv_node_embeds = []

        # 1. Per-snapshot GNN encoding (node-level)
        for data in snapshot_sequence:
            x, edge_index = data.x, data.edge_index

            # Public branch: shared semantics
            pub_h = F.elu(self.pub_gnn(x, edge_index))
            pub_node_embeds.append(pub_h)

            # Private branch: local topology
            priv_h = F.elu(self.priv_gnn(x, edge_index))
            priv_node_embeds.append(priv_h)

        # 2. Temporal modeling on node sequences
        pub_seq = torch.stack(pub_node_embeds, dim=1)  # [Nodes, T, D]
        priv_seq = torch.stack(priv_node_embeds, dim=1)

        pub_temp, _ = self.pub_gru(pub_seq)
        priv_temp, _ = self.priv_gru(priv_seq)

        # 3. Temporal pooling → one vector per graph sequence
        z_pub, pub_attn = self.pub_pool(pub_temp)  # [1, hidden_dim]
        z_priv, _ = self.priv_pool(priv_temp)

        # === Reconstruction Path (Using Split Decoder) ===
        combined = torch.cat([z_pub, z_priv], dim=1)
        intermediate = self.pub_shared_decoder_body(combined)  # Shared
        reconstructed_features = self.priv_recon_head(intermediate)  # Private head

        # === CRITICAL: Generate Fixed-Size Fingerprint ===
        graph_embedding = torch.mean(z_pub, dim=0)  # [Hidden]

        # 2. Optional: L2 normalization (still no parameters)
        fingerprint = F.normalize(graph_embedding, p=2, dim=-1)  # L2 normalize

        return (
            reconstructed_features,
            fingerprint,
            z_pub,
            z_priv,
            pub_attn,
        )

    def get_orthogonality_loss(self, z_pub, z_priv):
        # Center first
        z_pub = z_pub - z_pub.mean(dim=0, keepdim=True)
        z_priv = z_priv - z_priv.mean(dim=0, keepdim=True)
        corr = torch.mm(z_pub.t(), z_priv) / (z_pub.shape[0])
        return torch.norm(corr, p="fro") ** 2
