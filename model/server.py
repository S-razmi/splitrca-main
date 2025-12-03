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

        # The Global Fault Codebook: {fault_type_string: torch.Tensor(embedding)}
        self.global_codebook = {}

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
        Aggregates shared parameters from selected clients.

        Args:
            selected_clients: list[RCAClient]
            weighted: bool.
                      If True, weights updates by client.train_size.
                      If False, uses simple average.
        """
        if not selected_clients:
            return

        # Calculate total samples for weighting
        total_size = sum(client.train_size for client in selected_clients)
        num_clients = len(selected_clients)

        if total_size == 0 and weighted:
            return

        # Iterate only over the keys we intend to share
        for name in self.shared_keys:

            accumulated_weight = torch.zeros_like(self.W[name].data)

            for client in selected_clients:
                # Access client's local weight for this parameter
                # Note: We assume client.W contains all keys or at least the shared ones
                w_local = client.get_public_weights()[name].data

                if weighted:
                    # Weight = (Client Samples / Total Samples)
                    factor = client.train_size / total_size
                else:
                    # Weight = (1 / Number of Clients)
                    factor = 1.0 / num_clients

                accumulated_weight += w_local * factor

            # Update Server Model (In-Place)
            self.W[name].data.copy_(accumulated_weight)

    # ------------------------------------------------------------------
    # Prototype (Codebook) Aggregation
    # ------------------------------------------------------------------
    def aggregate_prototypes(self, client_prototypes_list):
        """
        Merges client prototypes into the Global Codebook.

        Args:
            client_prototypes_list: List of dicts [{fault: vector}, ...]
        """
        temp_registry = {}  # {fault_label: [vec1, vec2, ...]}

        # 1. Collect all vectors for each fault type
        for c_proto in client_prototypes_list:
            for label, vec in c_proto.items():
                if label not in temp_registry:
                    temp_registry[label] = []
                if vec.dim() == 2:
                    vec = vec.squeeze(0)
                temp_registry[label].append(vec)

        # 2. Update Global Codebook
        for label, vecs in temp_registry.items():
            stack = torch.stack(vecs)
            new_centroid = torch.mean(stack, dim=0)

            if label in self.global_codebook:
                # Exponential Moving Average (EMA) for stability
                # 0.7 keeps history, 0.3 adapts to new data
                old_vec = self.global_codebook[label]
                self.global_codebook[label] = 0.7 * old_vec + 0.3 * new_centroid
            else:
                self.global_codebook[label] = new_centroid

        return self.global_codebook

    # ------------------------------------------------------------------
    # Sync Logic
    # ------------------------------------------------------------------
    def sync_to_client(self, client):
        """
        Updates the client with the global model's shared weights and the Global Codebook.
        """
        # 1. Sync Weights
        # We replace the manual loop with the client's built-in helper.
        # This handles the state_dict merging safely.
        client.set_public_weights(self.model)

        # 2. Sync Codebook (CRITICAL FIX)
        # We must use deepcopy so the client gets its own independent version.
        # Without deepcopy, all clients point to the same dictionary object,
        # causing race conditions if they try to edit it.
        client.load_global_codebook(copy.deepcopy(self.global_codebook))

    def save_model(self, path):
        """
        Save the global model state and the codebook.
        """
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "codebook": self.global_codebook,
            },
            path,
        )
