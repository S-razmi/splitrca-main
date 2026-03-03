import torch
import random
import copy


class Server:
    """
    Federated Server for FedGNN-RCA.

    responsibilities:
    1. Holds the Global Model (Shared parts only).
    2. Aggregates 'Public' and 'Decoder' weights from clients.
    3. Aggregates 'Fault Prototypes' (Codebook) from clients.
    4. Distributes updates back to clients.
    """

    def __init__(self, model, device, share_prefixes=None):
        """
        Args:
            model:   torch.nn.Module (FedGNN_RCA) – global model instance
            device:  torch device
            share_prefixes: list/tuple of module name prefixes to share.
                            Defaults to the Public Encoder and Decoder.
        """
        self.model = model.to(device)
        self.device = device

        # Defaults for the FedGNN-RCA architecture
        if share_prefixes is None:
            # We share the 'public' branch and the 'decoder'.
            # We DO NOT share 'priv' (private branch).
            share_prefixes = ("pub", "decoder")

        self.share_prefixes = tuple(share_prefixes)

        # Identify parameter names to share
        self.shared_keys = self._select_shared_keys()

        # Dictionary of shared parameters pointing into self.model tensors
        # This serves as the "Master Copy" of the weights
        self.W = {
            name: param
            for name, param in self.model.named_parameters()
            if name in self.shared_keys
        }

    def get_global_weights(self):
        return self.W

    # ------------------------------------------------------------------
    # Helper: find which parameters belong to the shared/public parts
    # ------------------------------------------------------------------
    def _select_shared_keys(self):
        shared = []
        for name, _ in self.model.named_parameters():
            # Check if parameter name starts with 'pub' or 'decoder'
            if any(name.startswith(prefix) for prefix in self.share_prefixes):
                shared.append(name)
        return shared

    # ------------------------------------------------------------------
    # Client sampling
    # ------------------------------------------------------------------
    def randomSample_clients(self, all_clients, frac):
        """
        Uniformly sample a fraction of clients.
        Ensures at least one client is selected.
        """
        num_clients = len(all_clients)
        k = max(1, int(num_clients * frac))
        return random.sample(all_clients, k)

    # ------------------------------------------------------------------
    # Core FedAvg aggregation over shared parameters
    # ------------------------------------------------------------------
    def aggregate_weights(self, selected_clients, weighted=True):
        """
        Per-node FedAvg: for every node that appears in at least one client,
        compute a weighted average of its state dict across all clients that
        own that node, then store the result in self.aggregated_node_weights.

        Args:
            selected_clients : list[RCAClient]
            weighted         : if True, weight by client.train_size; else uniform
        """
        if not selected_clients:
            return

        total_size = sum(c.train_size for c in selected_clients)

        # Collect per-node weights from every client
        # Structure: {node_name: [(weight_factor, state_dict), ...]}
        node_contributions = {}
        for client in selected_clients:
            factor = (client.train_size / total_size) if (weighted and total_size > 0) else (1.0 / len(selected_clients))
            for node_name, sd in client.get_public_weights().items():
                node_contributions.setdefault(node_name, []).append((factor, sd))

        # Weighted average per node
        self.aggregated_node_weights = {}
        for node_name, contributions in node_contributions.items():
            # Normalise factors (some nodes may only appear in a subset of clients)
            total_factor = sum(f for f, _ in contributions)
            avg_sd = {}
            for f, sd in contributions:
                norm_f = f / total_factor
                for key, tensor in sd.items():
                    if key not in avg_sd:
                        avg_sd[key] = tensor.float() * norm_f
                    else:
                        avg_sd[key] = avg_sd[key] + tensor.float() * norm_f
            self.aggregated_node_weights[node_name] = avg_sd

    # ------------------------------------------------------------------
    # Sync Logic
    # ------------------------------------------------------------------
    def sync_to_client(self, client):
        """
        Push the aggregated per-node weights and the Global Codebook to a client.
        """
        # 1. Sync per-node model weights
        if hasattr(self, "aggregated_node_weights") and self.aggregated_node_weights:
            client.set_public_weights(self.aggregated_node_weights)
    def save_model(self, path):
        """Save the aggregated node weights and the codebook."""
        torch.save(
            {
                "aggregated_node_weights": getattr(self, "aggregated_node_weights", {}),
            },
            path,
        )

