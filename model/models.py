import torch
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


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

    def forward_reconstruct(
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

    def forward_1reconstruct(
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
