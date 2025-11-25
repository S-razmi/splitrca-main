import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, GATv2Conv, GCNConv, global_mean_pool
from torch_geometric.utils import add_self_loops
import torch_scatter


class serverGIN(torch.nn.Module):
    """
    Unchanged server-side GIN used for aggregating graph conv parameters.
    You can still use this later for federated aggregation of the invariant encoder.
    """

    def __init__(self, nlayer, nhid):
        super(serverGIN, self).__init__()
        self.graph_convs = torch.nn.ModuleList()
        self.nn1 = torch.nn.Sequential(
            torch.nn.Linear(nhid, nhid),
            torch.nn.ReLU(),
            torch.nn.Linear(nhid, nhid),
        )
        self.graph_convs.append(WeightedGINConv(self.nn1))
        for l in range(nlayer - 1):
            self.nnk = torch.nn.Sequential(
                torch.nn.Linear(nhid, nhid),
                torch.nn.ReLU(),
                torch.nn.Linear(nhid, nhid),
            )
            self.graph_convs.append(WeightedGINConv(self.nnk))

        # invariant generator branch
        self.inv_generator = torch.nn.Sequential(torch.nn.Linear(nhid, nhid))
        self.graph_convs3 = torch.nn.ModuleList()
        self.nn1_3 = torch.nn.Sequential(
            torch.nn.Linear(nhid, nhid),
            torch.nn.ReLU(),
            torch.nn.Linear(nhid, nhid),
        )
        self.graph_convs3.append(WeightedGINConv(self.nn1_3))
        for l in range(nlayer - 1):
            self.nnk_3 = torch.nn.Sequential(
                torch.nn.Linear(nhid, nhid),
                torch.nn.ReLU(),
                torch.nn.Linear(nhid, nhid),
            )
            self.graph_convs3.append(WeightedGINConv(self.nnk_3))


class WeightedGINConv(MessagePassing):
    def __init__(self, nn, eps=0, train_eps=False, **kwargs):
        super(WeightedGINConv, self).__init__(aggr="add", **kwargs)
        self.nn = nn
        self.initial_eps = eps
        if train_eps:
            self.eps = torch.nn.Parameter(torch.Tensor([eps]))
        else:
            self.register_buffer("eps", torch.Tensor([eps]))

    def forward(self, x, edge_index, edge_weight=None):
        if edge_weight is None:
            edge_weight = torch.ones(
                (edge_index.size(1),), dtype=x.dtype, device=x.device
            )

        edge_index, edge_weight = add_self_loops(
            edge_index,
            edge_attr=edge_weight,
            fill_value=1,
            num_nodes=x.size(self.node_dim),
        )

        x = x.unsqueeze(-1) if x.dim() == 1 else x
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        out += (1 + self.eps) * x
        return self.nn(out)

    def message(self, x_j, edge_weight):
        return edge_weight.view(-1, 1) * x_j

    def update(self, aggr_out):
        return aggr_out


class GIN(torch.nn.Module):
    """
    Reconstruction-only temporal GIN.

    Responsibilities:
    - Encode current graph with invariant + variant branches.
    - Use (optionally) previous node memory in similarity computation for invariant/variant split.
    - Update node memory ONCE per timestep via GRUCell from fused embeddings.
    - Reconstruct next-step node features from updated memory.
    """

    def __init__(self, nfeat, nhid, nlayer, dropout, subgraph_ratio, alpha_sim=None):
        """
        nfeat: number of input node features
        nhid:  hidden dim
        nclass: kept for API compatibility, not used here
        nlayer: number of GIN layers per branch
        dropout: dropout rate
        args: must have args.subgraph_ratio; may also have args.alpha_sim (optional)
        """
        super(GIN, self).__init__()
        self.num_layers = nlayer
        self.dropout = dropout

        # how much to mix current embedding vs memory in similarity
        self.alpha_sim = 0.5 if alpha_sim == None else alpha_sim
        self.subgraph_ratio = subgraph_ratio

        # 1) pre-projection of node features
        self.pre = torch.nn.Sequential(torch.nn.Linear(nfeat, nhid))

        # 2) invariant / variant generator branches (same as original)
        self.inv_generator = torch.nn.Sequential(torch.nn.Linear(nhid, nhid))

        # invariant conv stack (used to compute similarity embeddings)
        self.graph_convs3 = torch.nn.ModuleList()
        self.nn1_3 = torch.nn.Sequential(
            torch.nn.Linear(nhid, nhid),
            torch.nn.ReLU(),
            torch.nn.Linear(nhid, nhid),
        )
        self.graph_convs3.append(WeightedGINConv(self.nn1_3))
        for _ in range(nlayer - 1):
            self.nnk_3 = torch.nn.Sequential(
                torch.nn.Linear(nhid, nhid),
                torch.nn.ReLU(),
                torch.nn.Linear(nhid, nhid),
            )
            self.graph_convs3.append(WeightedGINConv(self.nnk_3))

        # invariant branch (shared encoder across clients)
        self.graph_convs = torch.nn.ModuleList()
        self.nn1 = torch.nn.Sequential(
            torch.nn.Linear(nhid, nhid),
            torch.nn.ReLU(),
            torch.nn.Linear(nhid, nhid),
        )
        self.graph_convs.append(WeightedGINConv(self.nn1))
        for _ in range(nlayer - 1):
            self.nnk = torch.nn.Sequential(
                torch.nn.Linear(nhid, nhid),
                torch.nn.ReLU(),
                torch.nn.Linear(nhid, nhid),
            )
            self.graph_convs.append(WeightedGINConv(self.nnk))

        # variant branch (kept local per client)
        self.graph_convs4 = torch.nn.ModuleList()
        self.nn1_4 = torch.nn.Sequential(
            torch.nn.Linear(nhid, nhid),
            torch.nn.ReLU(),
            torch.nn.Linear(nhid, nhid),
        )
        self.graph_convs4.append(WeightedGINConv(self.nn1_4))
        for _ in range(nlayer - 1):
            self.nnk_4 = torch.nn.Sequential(
                torch.nn.Linear(nhid, nhid),
                torch.nn.ReLU(),
                torch.nn.Linear(nhid, nhid),
            )
            self.graph_convs4.append(WeightedGINConv(self.nnk_4))

        # fuse invariant + variant node embeddings → single representation per node
        self.fuse = torch.nn.Linear(2 * nhid, nhid)

        # temporal memory per node: ONE GRUCell, updated once per timestep
        self.gru_cell = torch.nn.GRUCell(nhid, nhid)

        # decoder: reconstruct next-step node features from memory
        self.recon_mlp = torch.nn.Sequential(
            torch.nn.Linear(nhid, nhid),
            torch.nn.ReLU(),
            torch.nn.Linear(nhid, nfeat),
        )

    # ------------------------------------------------------------------
    # Helper: run invariant-similarity branch and compute temporal edge weights
    # ------------------------------------------------------------------
    def _compute_temporal_edge_weights(
        self, x, edge_index, memory_prev=None, prev_edge_weight=None, beta=0.9
    ):
        """
        x:            [N, nhid] current node features after self.pre()
        edge_index:   [2, E]
        memory_prev:  [N, nhid] or None; node memory from previous step
        prev_edge_weight: [E] or None; previous smoothed edge weights
        beta:         EMA factor for edge weights

        Returns:
        - EI, wI: invariant edge_index and weights
        - EV, wV: variant edge_index and weights
        - edge_weight_smooth: [E] smoothed temporal weights
        """
        # 1) run similarity encoder (graph_convs3) to get inv_x
        inv_x = x
        for conv in self.graph_convs3:
            inv_x = conv(inv_x, edge_index)
            inv_x = F.relu(inv_x)
            inv_x = F.dropout(inv_x, self.dropout, training=self.training)

        # 2) build temporal embedding u using memory if available
        if memory_prev is not None:
            # u = α * inv_x + (1-α) * memory_prev
            u = self.alpha_sim * inv_x + (1.0 - self.alpha_sim) * memory_prev
        else:
            u = inv_x

        # 3) compute similarity matrix m = u u^T and edge scores
        # NOTE: O(N^2); for now kept as in original, later can be sparsified
        m = u @ u.T  # [N, N]
        row, col = edge_index
        edge_weight = m[row, col]  # [E]

        # # 4) temporal smoothing of edge weights (EMA) if previous weights exist
        # if prev_edge_weight is not None:
        #     edge_weight = beta * prev_edge_weight + (1.0 - beta) * edge_weight

        # 5) top-k selection for invariant edges
        num_edges = edge_weight.size(0)
        num_top_edges = int(self.subgraph_ratio * num_edges)
        edge_weight = edge_weight.softmax(0)
        if num_top_edges <= 0:
            # degenerate case: treat all as variant
            EI = edge_index[:, :0]
            wI = edge_weight[:0]
            EV = edge_index
            wV = edge_weight
            return EI, wI, EV, wV, edge_weight

        top_edge_indices = torch.topk(edge_weight, num_top_edges)[1]

        top_mask = torch.zeros(num_edges, dtype=torch.bool, device=edge_index.device)
        top_mask[top_edge_indices] = True
        remaining_mask = ~top_mask

        top_row = row[top_mask]
        top_col = col[top_mask]
        EI = torch.stack((top_row, top_col), dim=0)
        wI = edge_weight[top_mask]

        rem_row = row[remaining_mask]
        rem_col = col[remaining_mask]
        EV = torch.stack((rem_row, rem_col), dim=0)
        wV = edge_weight[remaining_mask]

        return EI, wI, EV, wV, edge_weight

    # ------------------------------------------------------------------
    # Public: encode one graph, update memory, reconstruct next features
    # ------------------------------------------------------------------

    def forward_1reconstruct(
        self,
        data_t,
        memory_prev=None,
        prev_edge_weight=None,
        target_x_next=None,
        beta=0.9,
    ):
        x_emb = self.pre(data_t.x)
        x_hat = self.recon_mlp(x_emb)
        loss = F.mse_loss(x_hat, target_x_next)
        return x_hat, x_emb, None, loss, {}

    def forward_reconstruct(
        self,
        data_t,
        memory_prev=None,
        prev_edge_weight=None,
        target_x_next=None,
        beta=0.9,
    ):
        """
        One-step temporal reconstruction forward.

        Args:
            data_t:          PyG Data at time t (x, edge_index, batch)
            memory_prev:     [N, nhid] or None; node memory from t-1
            prev_edge_weight:[E] or None; smoothed edge weights from t-1
            target_x_next:   [N_next, F] or None; node features at t+1 (for loss)
                             (you must ensure node alignment yourself; for now
                              we assume N_next == N and same node ordering)
            beta:            EMA factor for edge-weight smoothing (0..1)

        Returns:
            x_hat_next:      [N, F] reconstructed features for next step
            memory_new:      [N, nhid] updated memory for time t
            edge_weight_new: [E] smoothed weights for this step (for next call)
            recon_loss:      scalar, or None if target_x_next is None
            aux:             dict with extra tensors (x_inv, x_var, fused, etc.)
        """
        x, edge_index, batch = data_t.x, data_t.edge_index, data_t.batch

        # Pre-projection
        x_emb = self.pre(x)  # [N, nhid]

        # Split into invariant/variant edges with temporal similarity
        EI, wI, EV, wV, edge_weight_new = self._compute_temporal_edge_weights(
            x_emb,
            edge_index,
            memory_prev=memory_prev,
            prev_edge_weight=prev_edge_weight,
            beta=beta,
        )

        # Invariant branch
        x_inv = x_emb
        for conv in self.graph_convs:
            x_inv = conv(x_inv, EI, wI)
            x_inv = F.relu(x_inv)
            x_inv = F.dropout(x_inv, self.dropout, training=self.training)

        # Variant branch
        x_var = x_emb
        for conv in self.graph_convs4:
            x_var = conv(x_var, EV, wV)
            x_var = F.relu(x_var)
            x_var = F.dropout(x_var, self.dropout, training=self.training)

        # Fuse invariant + variant node embeddings
        fused = torch.cat([x_inv, x_var], dim=-1)  # [N, 2*nhid]
        fused = self.fuse(fused)  # [N, nhid]

        # Update memory ONCE per timestep
        if memory_prev is None:
            # initialize memory as zeros
            memory_prev = torch.zeros_like(fused)
        memory_new = self.gru_cell(fused, memory_prev)  # [N, nhid]

        # Reconstruct next-step node features from memory
        x_hat_next = self.recon_mlp(memory_new)  # [N, nfeat]

        recon_loss = None
        if target_x_next is not None:
            # for now we assume same N and aligned nodes
            recon_loss = F.mse_loss(x_hat_next, target_x_next)

        aux = {
            "x_emb": x_emb,
            "x_inv": x_inv,
            "x_var": x_var,
            "fused": fused,
            "batch": batch,
            "EI": EI,
            "wI": wI,
            "EV": EV,
            "wV": wV,
        }

        return x_hat_next, memory_new, edge_weight_new, recon_loss, aux


class ServerDGAE(nn.Module):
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

    def forward_reconstruct(self, sequence):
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
        # last_batch = sequence[-1]
        return x_recon, None, z_last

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
        # === Fingerprint Projection Head (Critical!) ===
        # This is the key: we project z_pub to a fixed, stable space
        self.pub_fingerprint_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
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

        # === Fingerprint Projection Head (Critical!) ===
        # This is the key: we project z_pub to a fixed, stable space
        self.pub_fingerprint_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pub_fingerprint_pool = AttentionPooling(hidden_dim=hidden_dim, attn_dim=0)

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
