import torch
import copy
import torch.nn.functional as F


class Client_GC:
    """
    Client for reconstruction-only temporal GIN.

    Expectation:
    - self.dataLoader is a dict with keys 'train', 'val', 'test'
      and each loader yields sequences:
        seq = [Data_t1, Data_t2, ..., Data_tT]
    - The model implements:
        forward_reconstruct(data_t,
                            memory_prev=None,
                            prev_edge_weight=None,
                            target_x_next=None,
                            beta=0.9)
      and returns:
        x_hat_next, memory_new, edge_weight_new, recon_loss, aux
    """

    def __init__(
        self, model, client_id, client_name, train_size, dataLoader, optimizer, args
    ):
        self.model = model.to(args.device)
        self.id = client_id
        self.name = client_name
        self.train_size = train_size
        self.dataLoader = dataLoader
        self.optimizer = optimizer
        self.args = args

        # parameter dicts (for FedAvg / server sync)
        self.W = {key: value for key, value in self.model.named_parameters()}
        self.dW = {
            key: torch.zeros_like(value) for key, value in self.model.named_parameters()
        }
        self.W_old = {
            key: value.data.clone() for key, value in self.model.named_parameters()
        }

        self.gconvNames = None

        self.train_stats = {
            "trainLosses": [0.0],
            "valLosses": [0.0],
            "testLosses": [0.0],
        }
        self.weightsNorm = 0.0
        self.gradsNorm = 0.0
        self.convGradsNorm = 0.0
        self.convWeightsNorm = 0.0
        self.convDWsNorm = 0.0

    # ------------------------------------------------------------------
    # Server sync
    # ------------------------------------------------------------------
    def download_from_server(self, server):
        """
        Copy server parameters into local model.
        Assume server.W contains the subset of parameters to be synchronized
        (e.g., invariant encoder only).
        """
        self.gconvNames = server.W.keys()
        for k in server.W:
            self.W[k].data = server.W[k].data.clone()

    def cache_weights(self):
        for name in self.W.keys():
            self.W_old[name].data = self.W[name].data.clone()

    def reset(self):
        """
        Reset only the synchronized parameter subset to cached values.
        """
        if self.gconvNames is None:
            return
        copy(target=self.W, source=self.W_old, keys=self.gconvNames)

    # ------------------------------------------------------------------
    # Local training: reconstruction-only
    # ------------------------------------------------------------------
    def local_train(self, local_epoch):
        """
        Reconstruction-only training for FedAvg.

        For each sequence:
          seq = [G_1, ..., G_T]
        we iterate t = 0..T-2 and:
          - predict X_{t+1} from G_t and memory,
          - update memory once per step,
          - accumulate reconstruction loss.
        """

        train_loader = self.dataLoader["train"]
        device = self.args.device
        self.model.train()

        epoch_losses = []

        for ep in range(local_epoch):
            for seq in train_loader:
                # seq is expected to be [Data_t1, Data_t2, ..., Data_tT]
                # if DataLoader wrapped it with an extra list/tuple, unwrap
                if (
                    isinstance(seq, (list, tuple))
                    and len(seq) == 1
                    and isinstance(seq[0], (list, tuple))
                ):
                    seq = seq[0]

                # move all graphs to device and ensure list
                graphs = [g.to(device) for g in seq if g.y[0].item() == 0]

                if len(graphs) < 2:
                    continue  # need at least (t, t+1)

                # reset temporal state for this sequence
                memory_prev = None
                prev_edge_weight = None

                # accumulate sequence loss
                seq_loss = 0.0
                n_steps = 0

                for t in range(len(graphs) - 1):
                    data_t = graphs[t]
                    target_next = graphs[t + 1]
                    self.optimizer.zero_grad()
                    x_hat_next, memory_new, edge_weight_new, recon_loss, aux = (
                        self.model.forward_reconstruct(
                            data_t,
                            memory_prev,
                            prev_edge_weight,
                            target_next.x,
                        )
                    )

                    recon_loss.backward()
                    self.optimizer.step()

                    seq_loss += recon_loss.item()
                    # print(f"\n {recon_loss.item()}")
                    n_steps += 1

                    # update temporal state
                    memory_prev = memory_new.detach()
                    prev_edge_weight = edge_weight_new.detach()
                loss = seq_loss / n_steps
                epoch_losses.append(loss)
        # update train_stats for logging
        if len(epoch_losses) == 0:
            mean_train_loss = 0.0
        else:
            mean_train_loss = sum(epoch_losses) / len(epoch_losses)

        self.train_stats = {"trainLosses": [mean_train_loss]}

        # # norms for potential diagnostics
        # self.weightsNorm = torch.norm(flatten(self.W)).item()
        # grads = {
        #     key: value.grad for key, value in self.W.items() if value.grad is not None
        # }
        # if grads:
        #     self.gradsNorm = torch.norm(flatten(grads)).item()
        # else:
        #     self.gradsNorm = 0.0

        # if self.gconvNames is not None:
        #     weights_conv = {key: self.W[key] for key in self.gconvNames}
        #     self.convWeightsNorm = torch.norm(flatten(weights_conv)).item()
        # else:
        #     self.convWeightsNorm = 0.0

    # ------------------------------------------------------------------
    # Evaluation: reconstruction loss + anomaly scores
    # ------------------------------------------------------------------
    def evaluate(self):
        """
        Evaluate reconstruction performance on test set.
        Returns:
          mean_recon_loss, per_sequence_losses
        """
        val_loader = self.dataLoader["val"]
        device = self.args.device
        self.model.eval()

        epoch_losses = []

        with torch.no_grad():
            for seq in val_loader:
                # unwrap if necessary
                if (
                    isinstance(seq, (list, tuple))
                    and len(seq) == 1
                    and isinstance(seq[0], (list, tuple))
                ):
                    seq = seq[0]

                graphs = [g.to(device) for g in seq if g.y[0].item() == 0]
                if len(graphs) < 2:
                    continue

                memory_prev = None
                prev_edge_weight = None
                seq_loss = 0.0
                n_steps = 0

                for t in range(len(graphs) - 1):
                    data_t = graphs[t]
                    target_next = graphs[t + 1]
                    x_hat_next, memory_new, edge_weight_new, recon_loss, aux = (
                        self.model.forward_reconstruct(
                            data_t,
                            memory_prev,
                            prev_edge_weight,
                            target_next.x,
                        )
                    )
                    seq_loss += recon_loss.item()
                    n_steps += 1

                    # update temporal state
                    memory_prev = memory_new.detach()
                    prev_edge_weight = edge_weight_new.detach()
                loss = seq_loss / n_steps
                epoch_losses.append(loss)

        if len(epoch_losses) == 0:
            mean_val_loss = 0.0
        else:
            mean_val_loss = sum(epoch_losses) / len(epoch_losses)

        return mean_val_loss, epoch_losses


def copy(target, source, keys):
    for name in keys:
        target[name].data = source[name].data.clone()


def subtract_(target, minuend, subtrahend):
    for name in target:
        target[name].data = minuend[name].data.clone() - subtrahend[name].data.clone()


def flatten(w):
    return torch.cat([v.flatten() for v in w.values()])


def calc_gradsNorm(gconvNames, Ws):
    grads_conv = {k: Ws[k].grad for k in gconvNames if Ws[k].grad is not None}
    if not grads_conv:
        return 0.0
    convGradsNorm = torch.norm(flatten(grads_conv)).item()
    return convGradsNorm


import torch
import torch.nn.functional as F
import copy
import numpy as np


class RCAClient:
    def __init__(
        self, model, client_id, client_name, train_size, dataLoader, optimizer, args
    ):
        self.model = model.to(args.device)
        self.id = client_id
        self.name = client_name
        self.train_size = train_size
        self.dataLoader = dataLoader
        self.optimizer = optimizer
        self.args = args

        # parameter dicts (for FedAvg / server sync)
        self.W = {key: value for key, value in self.model.named_parameters()}
        self.dW = {
            key: torch.zeros_like(value) for key, value in self.model.named_parameters()
        }
        self.W_old = {
            key: value.data.clone() for key, value in self.model.named_parameters()
        }

        self.train_stats = {
            "trainLosses": [],
            "valLosses": [],
            "testLosses": [],
        }

        # Local Codebook candidates (Fault Label -> List of projected Embeddings)
        # We accumulate these during Phase B of training
        self.local_clusters = {}

    def local_train(self, local_epoch):
        """
        Executes the Dual-Phase training:
        Phase A (Normal Data): Updates weights (Backprop).
        Phase B (Abnormal Data): Freezes weights, extracts Prototypes (Inference).
        """
        train_loader = self.dataLoader["train"]
        device = self.args.device
        self.model.train()

        epoch_rec_losses = []
        epoch_orth_losses = []

        for ep in range(local_epoch):
            batch_loss_rec = 0
            batch_loss_orth = 0
            batch_count = 0

            # 'sample' is a list of PyG Data objects representing ONE full time-series experiment
            for sample in train_loader:
                # 1. Move entire sequence to device (careful with VRAM)
                # If VRAM is tight, move only the window inside the loop
                seq_on_device = [g.to(device) for g in sample]

                # 2. Identify the Transition Point (t_i)
                # Find the first index where y=1 (Abnormal)
                labels = [g.y[0].item() for g in seq_on_device]
                try:
                    t_i = labels.index(1)  # Start of fault
                    # Assuming fault_type is a string attribute on the graph object
                    fault_type = getattr(seq_on_device[t_i], "fault_type", None)
                except ValueError:
                    t_i = len(seq_on_device)  # All normal
                    fault_type = None

                # 3. Setup Sliding Window
                window_size = self.args.window_size  # e.g., 20

                # --- PHASE A: TRAIN ON NORMAL DATA (0 ... t_i) ---
                # Requirement: We need at least 'window_size' amount of normal data
                if t_i > window_size:
                    normal_seq = seq_on_device[:t_i]

                    # Slide over Normal Data
                    # We stop 1 step early because we need a "target" (next step)
                    # Loop Logic: Input [0..20], Target [20] (Last frame of window is reconstruction target)
                    for start_idx in range(len(normal_seq) - window_size):
                        end_idx = start_idx + window_size

                        # Input: List of 'window_size' Data objects
                        input_window = normal_seq[start_idx:end_idx]

                        # Target: The raw features of the LAST graph in this window
                        target_graph = input_window[-1]

                        self.optimizer.zero_grad()

                        # Forward pass
                        # model returns: reconstruction, public_embed, private_embed, attn_weights
                        recon, z_pub, z_priv, _ = self.model(input_window)

                        # Loss 1: Reconstruction (MSE)
                        loss_rec = F.mse_loss(recon, target_graph.x)

                        # Loss 2: Orthogonality (Privacy Preserving)
                        loss_orth = self.model.get_orthogonality_loss(z_pub, z_priv)

                        loss = (
                            self.args.lambda_rec * loss_rec
                            + self.args.lambda_orth * loss_orth
                        )

                        loss.backward()
                        self.optimizer.step()

                        batch_loss_rec += loss_rec.item()
                        batch_loss_orth += loss_orth.item()
                        batch_count += 1

                # --- PHASE B: EXTRACT PROTOTYPES FROM FAULT DATA (t_i ... end) ---
                # We use the Post-Mortem labels here to build the codebook
                if t_i < len(seq_on_device) and fault_type is not None:

                    # We need context from the normal part to form the first window of the fault
                    # Context: [last_N_normal + fault_part]
                    full_context_seq = seq_on_device[t_i - window_size :]

                    self.model.eval()  # Freeze weights! We trust the encoder now.
                    with torch.no_grad():
                        fault_len = len(seq_on_device) - t_i

                        # Slide over the fault section
                        for i in range(fault_len):
                            # Window ends at i (relative to context start)
                            input_window = full_context_seq[i : i + window_size]

                            if len(input_window) < window_size:
                                continue

                            # Get the Public "Fingerprint"
                            # We only care about z_pub here
                            _, z_pub_fault, _, _ = self.model(input_window)

                            # Accumulate locally
                            if fault_type not in self.local_clusters:
                                self.local_clusters[fault_type] = []

                            # Store CPU version to save VRAM
                            self.local_clusters[fault_type].append(
                                z_pub_fault.cpu().detach()
                            )

                    self.model.train()  # Switch back for next sample

            # End of Epoch Stats
            avg_rec = batch_loss_rec / max(1, batch_count)
            avg_orth = batch_loss_orth / max(1, batch_count)
            self.train_stats["trainLosses"].append(avg_rec + avg_orth)

        return self.train_stats["trainLosses"][-1]

    def evaluate(self, loader_name="test"):
        """
        Simple reconstruction evaluation.
        For rigorous Anomaly Detection metrics (F1/Precision),
        use the specific 'evaluate_anomaly_streaming' function externally.
        """
        self.model.eval()
        loader = self.dataLoader[loader_name]
        total_loss = 0
        count = 0
        device = self.args.device

        with torch.no_grad():
            for sample in loader:
                seq_on_device = [g.to(device) for g in sample]
                window_size = self.args.window_size

                # Naive eval: Just slide over everything and check reconstruction error
                if len(seq_on_device) > window_size:
                    for start_idx in range(len(seq_on_device) - window_size):
                        input_window = seq_on_device[
                            start_idx : start_idx + window_size
                        ]
                        target = input_window[-1].x

                        recon, _, _, _ = self.model(input_window)
                        loss = F.mse_loss(recon, target)
                        total_loss += loss.item()
                        count += 1

        avg_loss = total_loss / max(1, count)
        self.train_stats["testLosses"].append(avg_loss)
        return avg_loss

    def get_prototypes_for_upload(self):
        """
        Aggregates the accumulated local embeddings into Centroids.
        Returns: Dict { 'cpu_overload': Tensor(1, 64), ... }
        """
        prototypes = {}
        for label, embeddings in self.local_clusters.items():
            if len(embeddings) > 0:
                # 1. Stack all embeddings for this fault: [N_samples, Batch, Hidden]
                # Note: embeddings are lists of tensors, likely shape [1, Hidden]
                stack = torch.cat(embeddings, dim=0)

                # 2. Calculate Mean (Centroid)
                centroid = torch.mean(stack, dim=0)
                prototypes[label] = centroid

        # Clear buffer after upload to prevent stale data in next round
        self.local_clusters = {}
        return prototypes

    def get_public_weights(self):
        """Extract ONLY public branch weights to send to server"""
        state_dict = self.model.state_dict()
        # Filter: Only keys containing 'pub' (Public Encoder) or 'decoder'
        # We explicitly exclude 'priv' (Private Encoder)
        public_keys = [k for k in state_dict.keys() if "pub" in k or "decoder" in k]
        return {k: state_dict[k] for k in public_keys}

    def set_public_weights(self, global_weights):
        """
        Load global weights into local model.
        Crucial: uses strictly=False because global_weights is partial
        (missing private keys).
        """
        current_dict = self.model.state_dict()
        current_dict.update(global_weights)
        self.model.load_state_dict(current_dict)
