import random
import torch


class Server_old:
    """
    Server for reconstruction-only FedAvg on the invariant encoder.

    - Holds a global model instance (same class as client models).
    - Maintains a dictionary of ONLY the shared parameters (invariant encoder).
    - Aggregates these parameters from selected clients via weighted FedAvg.
    """

    def __init__(self, model, device, share_prefixes=None):
        """
        Args:
            model:   torch.nn.Module (GIN) – global model instance
            device:  torch device
            share_prefixes: list/tuple of module name prefixes to share.
                            By default, we share:
                              - 'pre'           (input projection)
                              - 'graph_convs3'  (similarity / invariant mask)
                              - 'graph_convs'   (invariant branch)
        """
        self.model = model.to(device)
        self.device = device

        if share_prefixes is None:
            # Only invariant encoder components.
            share_prefixes = ("pre", "graph_convs3", "graph_convs")

        self.share_prefixes = tuple(share_prefixes)

        # Identify parameter names to share
        self.shared_keys = self._select_shared_keys()

        # Dictionary of shared parameters pointing into self.model tensors
        self.W = {
            name: param
            for name, param in self.model.named_parameters()
            if name in self.shared_keys
        }

    # ------------------------------------------------------------------
    # Helper: find which parameters belong to invariant encoder
    # ------------------------------------------------------------------
    def _select_shared_keys(self):
        shared = []
        for name, _ in self.model.named_parameters():
            if name.startswith(self.share_prefixes):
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
    def aggregate_weights(self, selected_clients):
        """
        Weighted FedAvg over shared parameters only.

        Args:
            selected_clients: list[Client_GC]
                              each has:
                                - client.W : dict[name -> nn.Parameter]
                                - client.train_size : int (# samples / seqs)
        """
        if not selected_clients:
            return

        total_size = sum(client.train_size for client in selected_clients)
        if total_size == 0:
            return

        # For each shared parameter, compute weighted average across clients
        for name in self.shared_keys:
            # All clients must have this parameter in client.W
            num = None
            for client in selected_clients:
                w_local = client.W[name].data
                weight = float(client.train_size)
                if num is None:
                    num = w_local * weight
                else:
                    num += w_local * weight

            avg = num / total_size
            self.W[name].data.copy_(avg)

    # ------------------------------------------------------------------
    # Optional: push current global shared weights into a client model
    # ------------------------------------------------------------------
    def sync_to_client(self, client):
        """
        Explicitly copy global shared parameters into a client model.
        Normally the client uses download_from_server(server), which
        relies on server.W, so this method is optional.
        """
        for name in self.shared_keys:
            client.W[name].data.copy_(self.W[name].data)

    # ------------------------------------------------------------------
    # Optional: cache snapshots for logging / analysis
    # ------------------------------------------------------------------
    def cache_model(self):
        """
        Return a detached copy of shared parameters for logging / analysis.
        """
        return {name: param.data.clone() for name, param in self.W.items()}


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
                temp_registry[label].append(vec[0])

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
