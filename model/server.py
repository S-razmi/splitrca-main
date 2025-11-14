import random


class Server:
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
