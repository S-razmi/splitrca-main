import torch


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
                            memory_prev=memory_prev,
                            prev_edge_weight=prev_edge_weight,
                            target_x_next=target_next.x,
                            beta=getattr(self.args, "beta_edge_ema", 0.9),
                        )
                    )

                    if recon_loss is None:
                        continue

                    recon_loss.backward()
                    self.optimizer.step()

                    seq_loss += recon_loss.item()
                    # print(f"\n {recon_loss.item()}")
                    n_steps += 1

                    # update temporal state
                    # if edge_weight_new is not None:
                    memory_prev = memory_new.detach()
                    # prev_edge_weight = edge_weight_new.detach()

                if n_steps > 0:
                    epoch_losses.append(seq_loss / n_steps)
        # update train_stats for logging
        if len(epoch_losses) == 0:
            mean_train_loss = 0.0
        else:
            mean_train_loss = sum(epoch_losses) / len(epoch_losses)

        self.train_stats = {"trainLosses": [mean_train_loss]}

        # norms for potential diagnostics
        self.weightsNorm = torch.norm(flatten(self.W)).item()
        grads = {
            key: value.grad for key, value in self.W.items() if value.grad is not None
        }
        if grads:
            self.gradsNorm = torch.norm(flatten(grads)).item()
        else:
            self.gradsNorm = 0.0

        if self.gconvNames is not None:
            weights_conv = {key: self.W[key] for key in self.gconvNames}
            self.convWeightsNorm = torch.norm(flatten(weights_conv)).item()
        else:
            self.convWeightsNorm = 0.0

    # ------------------------------------------------------------------
    # Evaluation: reconstruction loss + anomaly scores
    # ------------------------------------------------------------------
    def evaluate(self):
        """
        Evaluate reconstruction performance on test set.
        Returns:
          mean_recon_loss, per_sequence_losses
        """
        test_loader = self.dataLoader["val"]
        device = self.args.device
        self.model.eval()

        seq_losses = []

        with torch.no_grad():
            for seq in test_loader:
                # unwrap if necessary
                if (
                    isinstance(seq, (list, tuple))
                    and len(seq) == 1
                    and isinstance(seq[0], (list, tuple))
                ):
                    seq = seq[0]

                graphs = [g.to(device) for g in seq]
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
                            memory_prev=memory_prev,
                            prev_edge_weight=prev_edge_weight,
                            target_x_next=target_next.x,
                            beta=getattr(self.args, "beta_edge_ema", 0.9),
                        )
                    )

                    if recon_loss is None:
                        continue

                    seq_loss += recon_loss.item()
                    n_steps += 1

                    memory_prev = memory_new
                    prev_edge_weight = edge_weight_new

                if n_steps > 0:
                    seq_losses.append(seq_loss / n_steps)

        if len(seq_losses) == 0:
            mean_test_loss = 0.0
        else:
            mean_test_loss = sum(seq_losses) / len(seq_losses)

        return mean_test_loss, seq_losses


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
