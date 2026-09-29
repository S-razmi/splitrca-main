import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

# =============================================================================
# TCN BUILDING BLOCKS
# =============================================================================


class _CausalConv1d(nn.Module):
    """
    Causal convolution: future timesteps are never visible.
    Pads (kernel_size - 1) * dilation on the LEFT only.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        # Weight-norm Conv1d (standard TCN practice)
        self.conv = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=0, dilation=dilation)
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(1, out_ch)  # LayerNorm equivalent for 1-D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        x = F.pad(x, (self.pad, 0))
        return self.dropout(F.gelu(self.norm(self.conv(x))))


class _TCNBlock(nn.Module):
    """
    Two-layer residual TCN block with doubling dilation.
    If in_ch != out_ch a 1×1 conv aligns the residual.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = _CausalConv1d(in_ch, out_ch, kernel_size, dilation, dropout)
        self.conv2 = _CausalConv1d(out_ch, out_ch, kernel_size, dilation, dropout)
        self.downsample = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.conv2(self.conv1(x)) + self.downsample(x))


class AttentionPooling(nn.Module):
    """
    Weighted sum aggregator: sum( Softmax(Linear(x)) * x )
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
        # x: [Nodes, T, Hidden] (if dim=1) OR [Nodes, Hidden] (if dim=0)
        scores = self.attn(x)
        weights = F.softmax(scores, dim=self.attn_dim)
        out = torch.sum(x * weights, dim=self.attn_dim)
        return out, weights


# =============================================================================
# PER-NODE MODELS
# =============================================================================


class NodeLocalModel(nn.Module):
    """
    Lightweight per-node temporal autoencoder.
    Trained independently on a single node's feature time-series.
    Input / output dimension == num_node_features.
    """

    def __init__(self, num_features: int, hidden_dim: int = 64, horizon: int = 1):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        self.encoder = nn.Linear(num_features, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.temp_pool = AttentionPooling(hidden_dim, attn_dim=1)
        self.adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.recon_head = nn.Linear(hidden_dim, num_features * horizon)

    def forward(self, node_seq: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            node_seq: list of T tensors each of shape [F] — one node's
                      features at every timestep in the input window.
        Returns:
            Tensor of shape [horizon, F] — predicted features for the next
            `horizon` timesteps.
        """
        # [1, T, F]
        x = torch.stack(node_seq, dim=0).unsqueeze(0)
        h = F.elu(self.encoder(x))  # [1, T, H]
        gru_out, _ = self.gru(h)  # [1, T, H]
        z, _ = self.temp_pool(gru_out)  # [1, H]
        z = self.adapter(z)
        out = self.recon_head(z).squeeze(0)  # [F * horizon]
        return out.view(self.horizon, self.num_features)  # [horizon, F]


class NodeTCNModel(nn.Module):
    """
    Per-node next-step value forecaster using a Temporal Convolutional
    Network (TCN). Dilation doubles each level, giving a receptive field of
    ``(kernel_size - 1) * (2^num_levels - 1) + 1`` timesteps without any
    recurrent state.

    Reads out the LAST timestep of the TCN's output (the representation
    immediately preceding the forecast target) rather than pooling over the
    whole window — pooling (e.g. attention-weighted averaging across time)
    predicts a summary of the window's own content, which collapses to a
    near-constant output for a next-step forecasting target since it never
    conditions on recency. This mirrors NodeLSTMModel/NodeProbLSTMModel's
    last-timestep readout.

    Architecture:
        Linear(F → H)  →  TCN blocks (causal, dilated residual)
                       →  last-timestep readout
                       →  Adapter MLP  →  Linear(H → F)
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 64,
        num_levels: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
        horizon: int = 1,
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        # Project raw features into the hidden space
        self.encoder = nn.Linear(num_features, hidden_dim)
        self.encoder_dropout = nn.Dropout(dropout)

        # Stacked causal-dilated TCN blocks (dilation: 1, 2, 4, …)
        blocks = []
        for level in range(num_levels):
            dilation = 2**level
            in_ch = hidden_dim
            blocks.append(_TCNBlock(in_ch, hidden_dim, kernel_size, dilation, dropout))
        self.tcn = nn.Sequential(*blocks)

        self.readout_dropout = nn.Dropout(dropout)

        # Adapter + reconstruction head — same as NodeLocalModel
        self.adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.recon_head = nn.Linear(hidden_dim, num_features * horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, F] — B windows of T timesteps each, F features.
        Returns:
            Tensor of shape [B, horizon, F] — predicted features for the
            next `horizon` timesteps, one prediction trajectory per window.
        """
        h = F.elu(self.encoder(x))  # [B, T, H]
        h = self.encoder_dropout(h)
        h = h.permute(0, 2, 1)  # [B, H, T] — TCN expects channels-first
        h = self.tcn(h)  # [B, H, T]
        h = h.permute(0, 2, 1)  # [B, T, H]
        z = h[:, -1, :]  # [B, H]
        z = self.readout_dropout(z)
        z = self.adapter(z)
        out = self.recon_head(z)  # [B, F * horizon]
        return out.view(
            out.shape[0], self.horizon, self.num_features
        )  # [B, horizon, F]


class NodeGRUModel(nn.Module):
    """
    Per-node next-step value forecaster using a GRU.

    Reads out the LAST timestep of the GRU's output (the state immediately
    preceding the forecast target) rather than pooling over the whole
    window — see NodeTCNModel's docstring for why pooling collapses to a
    near-constant output on this task. Mirrors NodeLSTMModel's readout.

    `dropout` is applied on the encoder output and on the readout
    representation (in addition to nn.GRU's own inter-layer dropout, which
    is a no-op when num_layers == 1) so the argument stays meaningful for
    the common single-layer configuration.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
        horizon: int = 1,
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        self.encoder = nn.Linear(num_features, hidden_dim)
        self.encoder_dropout = nn.Dropout(dropout)

        # Batch first GRU: [B, T, H]
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.readout_dropout = nn.Dropout(dropout)

        self.adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.recon_head = nn.Linear(hidden_dim, num_features * horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, F] — B windows of T timesteps each, F features.
        Returns:
            Tensor of shape [B, horizon, F] — predicted features for the
            next `horizon` timesteps, one prediction trajectory per window.
        """
        h = F.elu(self.encoder(x))  # [B, T, H]
        h = self.encoder_dropout(h)
        gru_out, _ = self.gru(h)  # [B, T, H]
        z = gru_out[:, -1, :]  # [B, H]
        z = self.readout_dropout(z)
        z = self.adapter(z)
        out = self.recon_head(z)  # [B, F * horizon]
        return out.view(
            out.shape[0], self.horizon, self.num_features
        )  # [B, horizon, F]


# class NodeLSTMModel(nn.Module):
#     """
#     Per-node next-step value forecaster using a plain LSTM.
#     Identical interface to NodeGRUModel.

#     Reads out the LSTM's LAST timestep (the state immediately preceding the
#     forecast target) rather than pooling over the whole window — pooling
#     (e.g. attention-weighted averaging across time) predicts a summary of
#     the window's own content, which collapses to a near-constant output for
#     a next-step forecasting target since it never conditions on recency.
#     This mirrors NodeProbLSTMModel's `output[:, -1, :]` readout.

#     `dropout` is applied on the encoder output and on the readout
#     representation (in addition to nn.LSTM's own inter-layer dropout, which
#     is a no-op when num_layers == 1) so the argument stays meaningful for
#     the common single-layer configuration.
#     """

#     def __init__(
#         self,
#         num_features: int,
#         hidden_dim: int = 64,
#         num_layers: int = 1,
#         dropout: float = 0.1,
#         horizon: int = 1,
#     ):
#         super().__init__()
#         self.num_features = num_features
#         self.hidden_dim = hidden_dim
#         self.horizon = horizon

#         self.encoder = nn.Linear(num_features, hidden_dim)
#         self.encoder_dropout = nn.Dropout(dropout)

#         self.lstm = nn.LSTM(
#             hidden_dim,
#             hidden_dim,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0.0,
#         )

#         self.readout_dropout = nn.Dropout(dropout)

#         self.adapter = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.LeakyReLU(0.1),
#             nn.Linear(hidden_dim, hidden_dim),
#         )
#         self.recon_head = nn.Linear(hidden_dim, num_features * horizon)

#     def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
#         """
#         Args:
#             node_seq:  tensors of shape [T, F].
#         Returns:
#             Tensor of shape [B, horizon, F] — predicted features for the
#             next `horizon` timesteps.
#         """
#         h = F.elu(self.encoder(x))
#         h = self.encoder_dropout(h)
#         lstm_out, _ = self.lstm(h)
#         z = lstm_out[:, -1, :]
#         z = self.readout_dropout(z)
#         z = self.adapter(z)
#         out = self.recon_head(z)  # [B, F * horizon]
#         return out.view(
#             out.shape[0], self.horizon, self.num_features
#         )  # [B, horizon, F]


class NodeLSTMModel(nn.Module):
    """
    Per-node next-step forecaster using only an LSTM and a linear output head.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: int = 0.1,
        horizon: int = 1,
    ):
        super().__init__()

        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.readout_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        self.recon_head = nn.Linear(
            hidden_dim,
            num_features * horizon,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, F]

        Returns:
            [B, horizon, F]
        """
        lstm_out, _ = self.lstm(x)

        # Hidden representation at the final timestep
        z = lstm_out[:, -1, :]  # [B, hidden_dim]
        z = self.readout_dropout(z)

        # Direct linear prediction
        out = self.recon_head(z)  # [B, horizon * F]

        return out.view(
            x.shape[0],
            self.horizon,
            self.num_features,
        )


class NodeProbLSTMModel(nn.Module):
    """
    Per-node temporal autoencoder using an LSTM (xLSTM fallback).
    Identical interface to NodeGRUModel.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
        horizon: int = 1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        # self.encoder = nn.Linear(input_dim, hidden_dim)

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.mean_head = nn.Linear(hidden_dim, input_dim * horizon)

        # For d features, a full covariance matrix has
        # d(d+1)/2 unique parameters because Sigma is symmetric.
        #
        # For d=3:
        #   sigma11
        #   sigma21, sigma22
        #   sigma31, sigma32, sigma33
        #
        # These parameters will be used to construct
        # a lower-triangular Cholesky matrix L.
        num_cov_params = input_dim * (input_dim + 1) // 2

        # self.cov_head = nn.Linear(hidden_dim, num_cov_params)
        self.var_head = nn.Linear(hidden_dim, input_dim * horizon)

    def forward(self, x):
        output, _ = self.lstm(x)

        h = output[:, -1, :]

        mu = self.mean_head(h).view(h.shape[0], self.horizon, self.input_dim)

        # cov_params = self.cov_head(h)
        log_var = self.var_head(h).view(h.shape[0], self.horizon, self.input_dim)

        # constrain variance
        log_var = torch.clamp(log_var, -5.0, 3.0)

        var = torch.exp(log_var)

        cov = torch.diag_embed(var)  # [B, horizon, F, F]
        # d = self.input_dim

        # Generate indices of lower triangular matrix
        # row, col = torch.tril_indices(d, d, device=x.device)

        # Create the lower-triangular matrix using scatter
        # L = torch.zeros(x.size(0), d * d, device=x.device, dtype=x.dtype)

        # flat_idx = row * d + col

        # L = L.scatter(1, flat_idx.unsqueeze(0).expand(x.size(0), -1), cov_params)

        # L = L.reshape(x.size(0), d, d)

        # Get diagonal mask
        # diag_mask = torch.eye(d, device=x.device, dtype=torch.bool)

        # Replace diagonal without inplace modification
        # diagonal = torch.diagonal(L, dim1=-2, dim2=-1)
        # eps = 1e-3
        # positive_diagonal = F.softplus(diagonal) + eps
        #
        # L = torch.where(diag_mask, torch.diag_embed(positive_diagonal), L)

        return mu, cov


class NodeTransformerModel(nn.Module):
    """
    Per-node next-step value forecaster using a lightweight Transformer
    encoder. Batched interface identical to NodeGRUModel/NodeTCNModel.

    Reads out the LAST timestep of the transformer's output rather than
    pooling over the whole window — see NodeTCNModel's docstring for why
    pooling collapses to a near-constant output on this task. Self-attention
    runs unmasked (bidirectional) over the input window only; the forecast
    target lies entirely outside that window, so there is no future leakage.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        nhead: int = 4,
        dropout: float = 0.1,
        horizon: int = 1,
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        self.encoder = nn.Linear(num_features, hidden_dim)
        self.encoder_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.readout_dropout = nn.Dropout(dropout)

        self.adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.recon_head = nn.Linear(hidden_dim, num_features * horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, F] — B windows of T timesteps each, F features.
        Returns:
            Tensor of shape [B, horizon, F] — predicted features for the
            next `horizon` timesteps, one prediction trajectory per window.
        """
        h = F.elu(self.encoder(x))  # [B, T, H]
        h = self.encoder_dropout(h)
        trans_out = self.transformer(h)  # [B, T, H]
        z = trans_out[:, -1, :]  # [B, H]
        z = self.readout_dropout(z)
        z = self.adapter(z)
        out = self.recon_head(z)  # [B, F * horizon]
        return out.view(
            out.shape[0], self.horizon, self.num_features
        )  # [B, horizon, F]


class NodeDummyModel(nn.Module):
    """Baseline per-node model that predicts the last observed value."""

    def __init__(self, num_features: int, hidden_dim: int = 64, horizon: int = 1):
        super().__init__()
        self.num_features = num_features
        self.horizon = horizon
        # Dummy parameter so optimizers don't complain
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, node_seq: List[torch.Tensor]) -> torch.Tensor:
        """Returns the last observed feature vector, repeated `horizon` times
        along a new second-to-last axis (naive baseline: predicts no change
        over the forecast window)."""
        last = node_seq[-1].detach()  # [..., F]
        return (
            last.unsqueeze(-2)
            .expand(*([-1] * (last.dim() - 1)), self.horizon, -1)
            .clone()
        )  # [..., horizon, F]


class Globalsplitrca(nn.Module):
    def __init__(self, num_node_features=830, hidden_dim=64, max_window_size=50):
        super().__init__()
        self.pub_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        # Attention Modules
        self.pub_temp_pool = AttentionPooling(hidden_dim, attn_dim=1)  # Time
        self.pub_spat_pool = AttentionPooling(hidden_dim, attn_dim=0)  # Space
        self.pub_encoder = nn.Linear(num_node_features, hidden_dim)

        # self.pub_pos_embedding = nn.Embedding(max_window_size, hidden_dim)


class GlobalTCNsplitrca(nn.Module):
    """
    Server-side global model shell for the TCN variant.

    Mirrors the public layers of ``NodeTCNModel`` using the ``pub_`` prefix
    so that ``Server.aggregate_weights()`` and ``Server.sync_to_client()``
    aggregate and broadcast the right parameters without any changes to the
    server logic.

    Layout (public — federated):
        pub_encoder   Linear(F → H)
        pub_tcn       Sequential of _TCNBlock residual layers
        pub_temp_pool AttentionPooling over time
        pub_adapter   Adapter MLP
    Layout (private — not shared):
        priv_recon_head  Linear(H → F)   reconstruction head
    """

    def __init__(
        self,
        num_node_features: int = 830,
        hidden_dim: int = 64,
        num_levels: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # ── Public (Shared) ────────────────────────────────────────────────
        self.pub_encoder = nn.Linear(num_node_features, hidden_dim)

        pub_blocks = []
        for level in range(num_levels):
            pub_blocks.append(
                _TCNBlock(hidden_dim, hidden_dim, kernel_size, 2**level, dropout)
            )
        self.pub_tcn = nn.Sequential(*pub_blocks)

        self.pub_temp_pool = AttentionPooling(hidden_dim, attn_dim=1)

        self.pub_adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )


class GlobalGRUsplitrca(nn.Module):
    """
    Server-side global model shell for the GRU variant.
    Mirrors the public layers of ``NodeGRUModel``.
    """

    def __init__(
        self,
        num_node_features: int = 830,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.pub_encoder = nn.Linear(num_node_features, hidden_dim)
        self.pub_gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pub_temp_pool = AttentionPooling(hidden_dim, attn_dim=1)
        self.pub_adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )


class GlobalProbLSTMsplitrca(nn.Module):
    """
    Server-side global model shell for the ProbLSTM variant.
    Mirrors the public layers of ``NodeProbLSTMModel``.
    """

    def __init__(
        self,
        input_dim: int = 830,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # self.pub_encoder = nn.Linear(num_node_features, hidden_dim)
        self.pub_lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )


class GlobalLSTMsplitrca(nn.Module):
    """
    Server-side global model shell for the LSTM variant.
    Mirrors the public layers of ``NodeLSTMModel``.
    """

    def __init__(
        self,
        num_node_features: int = 830,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.pub_encoder = nn.Linear(num_node_features, hidden_dim)
        self.pub_lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pub_temp_pool = AttentionPooling(hidden_dim, attn_dim=1)
        self.pub_adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )


class GlobalTransformersplitrca(nn.Module):
    """
    Server-side global model shell for the Transformer variant.
    Mirrors the public layers of ``NodeTransformerModel``.
    """

    def __init__(
        self,
        num_node_features: int = 830,
        hidden_dim: int = 64,
        num_layers: int = 1,
        nhead: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.pub_encoder = nn.Linear(num_node_features, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.pub_transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.pub_temp_pool = AttentionPooling(hidden_dim, attn_dim=1)
        self.pub_adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )


class Localsplitrca(nn.Module):
    def __init__(
        self, num_node_features=830, hidden_dim=64, max_window_size=50, horizon=1
    ):
        super().__init__()
        self.horizon = horizon
        self.num_node_features = num_node_features

        # =====================================================================
        # 1. SHARED LAYERS (Public)
        # =====================================================================
        self.pub_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        # Attention Modules
        self.pub_temp_pool = AttentionPooling(hidden_dim, attn_dim=1)  # Time
        self.pub_spat_pool = AttentionPooling(hidden_dim, attn_dim=0)  # Space

        self.pub_encoder = nn.Linear(num_node_features, hidden_dim)
        # =====================================================================
        # 2. PRIVATE LAYERS (Local)
        # =====================================================================
        self.priv_adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.priv_recon_head = nn.Linear(hidden_dim, num_node_features * horizon)

        # self.pub_pos_embedding = nn.Embedding(max_window_size, hidden_dim)

    def get_sequence_embeddings_gnn(self, snapshot_sequence):
        """
        Extracts spatial embeddings for every graph in the sequence.
        Returns: [Nodes, T, Hidden]
        """
        node_embeds = []
        for data in snapshot_sequence:
            h = F.elu(self.pub_encoder(data.x))
            node_embeds.append(h)
        node_embeds = torch.stack(node_embeds, dim=1)
        # T = node_embeds.size(1)
        # pos_ids = torch.arange(T, device=node_embeds.device)
        # pos_vectors = self.pub_pos_embedding(pos_ids)

        # node_embeds = node_embeds + pos_vectors.unsqueeze(0)
        # Stack time dimension: [Nodes, T, Hidden]
        return node_embeds

    def get_sequence_embeddings(self, snapshot_sequence):
        """
        Extracts embeddings without using graph edges.
        Returns: [Nodes, T, Hidden]
        """
        node_embeds = []
        for data in snapshot_sequence:
            # IGNORE EDGES (data.edge_index) completely
            # Just project raw node features x
            h = F.elu(self.pub_encoder(data.x))
            node_embeds.append(h)

        return torch.stack(node_embeds, dim=1)

    def forward(self, snapshot_sequence):
        """
        TASK: Forecasting (Anomaly Detection)
        Returns: Predicted Node Features for the NEXT timestep.
        """
        # 1. Get raw sequence features [Nodes, T, Hidden]
        seq_embeddings = self.get_sequence_embeddings(snapshot_sequence)

        # 2. Temporal Modeling (GRU)
        # output: [Nodes, T, Hidden]
        gru_out, _ = self.pub_gru(seq_embeddings)

        # 3. Forecast Next Step
        # We take the LAST hidden state as the predictor for T+1
        # z_nodes = gru_out[:, -1, :]  # [Nodes, Hidden]
        z_nodes, _ = self.pub_temp_pool(gru_out)

        # 4. Decode (Private)
        z_adapted = self.priv_adapter(z_nodes)
        reconstruction = self.priv_recon_head(z_adapted)  # [Nodes, F * horizon]

        return reconstruction.view(
            reconstruction.shape[0], self.horizon, self.num_node_features
        )  # [Nodes, horizon, F]

    def get_fingerprint(self, snapshot_sequence):
        """
        TASK: Fingerprinting (Fault Classification)
        Returns: [1, Hidden] normalized vector representing the sequence.
        """
        # 1. Get raw sequence features
        seq_embeddings = self.get_sequence_embeddings(snapshot_sequence)

        # 2. Temporal Modeling (GRU)
        # We re-use GRU to capture trends before pooling
        gru_out, _ = self.pub_gru(seq_embeddings)
        z_nodes = gru_out[:, -1, :]  # [Nodes, Hidden]

        # 3. Temporal Pooling (Collapse Time)
        # "Which moment in the window was most critical?"
        # Input: [Nodes, T, Hidden] -> Output: [Nodes, Hidden]
        # z_nodes, _ = self.pub_temp_pool(seq_embeddings)

        # 4. Spatial Pooling (Collapse Nodes)
        # "Which nodes are most critical?"
        # Input: [Nodes, Hidden] -> Output: [Hidden]
        # Note: We assume batch_size=1 (one graph sequence) for simplicity here.
        # If batching graphs, you'd need the batch vector.
        graph_emb, _ = self.pub_spat_pool(z_nodes)

        # 5. Normalize (Critical for Contrastive Loss)
        if graph_emb.dim() == 1:
            graph_emb = graph_emb.unsqueeze(0)

        fingerprint = F.normalize(graph_emb, p=2, dim=-1)

        if fingerprint.dim() == 2:
            fingerprint = fingerprint.squeeze(0)
        return fingerprint


class DummyModel(nn.Module):
    def __init__(
        self, num_node_features=830, hidden_dim=64, max_window_size=50, horizon=1
    ):
        super().__init__()
        self.horizon = horizon

        # =====================================================================
        # 1. SHARED LAYERS (Public)
        # =====================================================================
        self.pub_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        # Attention Modules
        self.pub_temp_pool = AttentionPooling(hidden_dim, attn_dim=1)  # Time
        self.pub_spat_pool = AttentionPooling(hidden_dim, attn_dim=0)  # Space

        self.pub_encoder = nn.Linear(num_node_features, hidden_dim)
        # =====================================================================
        # 2. PRIVATE LAYERS (Local)
        # =====================================================================
        self.priv_adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.priv_recon_head = nn.Linear(hidden_dim, num_node_features)

    def forward(self, snapshot_sequence):
        """
        TASK: Forecasting (Anomaly Detection)
        Returns: Predicted Node Features for the NEXT timestep.
        """
        last = snapshot_sequence[-1].x  # [Nodes, F]

        return (
            last.unsqueeze(1).expand(-1, self.horizon, -1).clone()
        )  # [Nodes, horizon, F]

    def get_fingerprint(self, snapshot_sequence):
        """
        TASK: Fingerprinting (Fault Classification)
        Returns: [1, Hidden] normalized vector representing the sequence.
        """

        # 5. Normalize (Critical for Contrastive Loss)
        return torch.rand(self.hidden_dim)
