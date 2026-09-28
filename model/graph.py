import csv
from pathlib import Path

import numpy as np


def compute_lagged_correlation_edges(loss, max_lag=3):
    """
    Compute directed edge weights using lagged correlation.

    Parameters
    ----------
    loss : ndarray (N, T)
        Node loss values over time
    max_lag : int
        Maximum lag to test

    Returns
    -------
    W : ndarray (N, N)
        Directed adjacency matrix
        W[i, j] means i -> j
    """

    N, T = loss.shape
    W = np.zeros((N, N))

    for i in range(N):
        for j in range(N):

            if i == j:
                continue

            best_corr = 0

            for lag in range(1, max_lag + 1):

                if T - lag <= 2:
                    continue

                x = loss[i, :-lag]
                y = loss[j, lag:]

                if np.std(x) == 0 or np.std(y) == 0:
                    continue

                corr = np.corrcoef(x, y)[0, 1]

                if abs(corr) > abs(best_corr):
                    best_corr = corr

            W[i, j] = abs(best_corr)

    return W


def apply_topology_mask(W, topology):
    """
    Restrict edges to topology candidates.

    Parameters
    ----------
    W : ndarray (N, N)
        Edge weights from correlation
    topology : ndarray (N, N)
        Binary topology mask

    Returns
    -------
    masked_W : ndarray
    """

    return W * topology


def normalize_adjacency(W):
    """
    Normalize adjacency matrix for PageRank.
    """

    W = W.copy()
    col_sum = W.sum(axis=0)

    col_sum[col_sum == 0] = 1

    return W / col_sum


def pagerank(W, anomaly_scores, alpha=0.85, max_iter=100, tol=1e-6):
    """
    Personalized PageRank for root cause ranking.

    Parameters
    ----------
    W : ndarray (N, N)
        Directed adjacency matrix
    anomaly_scores : ndarray (N,)
        Node anomaly evidence
    alpha : float
        Teleport probability
    """

    N = W.shape[0]

    W = normalize_adjacency(W)

    s = anomaly_scores / anomaly_scores.sum()

    r = np.ones(N) / N

    for _ in range(max_iter):

        r_new = alpha * (W.T @ r) + (1 - alpha) * s

        if np.linalg.norm(r_new - r, 1) < tol:
            break

        r = r_new

    return r


def build_microservice_graph(dataset, nodes, topology_path=None):
    """
    Build topology adjacency matrix for TrainTicket, SockShop, or Online Boutique.

    Parameters
    ----------
    dataset : str
        "trainticket", "sockshop", or "onlineboutique"

    nodes : list[str]
        Node list in the desired order

    Returns
    -------
    A : ndarray (N,N)
        Adjacency matrix where A[i,j] = 1 means node_i -> node_j

    edges : list
        List of edges (src,dst)
    """
    # Compute PageRank Topology Ranking
    if dataset.upper() == "AIOPS-2020":
        dataset = "aiops2020"
    elif dataset.upper() == "GAIA":
        dataset = "gaia"
    elif "OB" in dataset or "onlineboutique" in dataset.lower():
        dataset = "onlineboutique"
    elif "TT" in dataset or "trainticket" in dataset.lower():
        dataset = "trainticket"
    elif "SS" in dataset or "sockshop" in dataset.lower():
        dataset = "sockshop"
    idx = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)
    A = np.zeros((N, N), dtype=int)

    edges = []

    # ============================
    # ONLINE BOUTIQUE
    # ============================

    if dataset.lower() in {"aiops2020", "gaia"}:
        if topology_path is None:
            raise ValueError(f"{dataset.upper()} requires an explicit topology_path")
        topology_path = Path(topology_path)
        if not topology_path.is_file():
            raise FileNotFoundError(f"{dataset.upper()} topology not found: {topology_path}")
        with topology_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"caller", "callee", "kind"}
            if set(reader.fieldnames or []) != required:
                raise ValueError(
                    f"{dataset.upper()} topology must have columns {sorted(required)}, "
                    f"got {reader.fieldnames}"
                )
            edges = [(row["caller"], row["callee"]) for row in reader]
        if not edges:
            raise ValueError(f"{dataset.upper()} topology is empty: {topology_path}")

    elif dataset.lower() == "onlineboutique":

        edges = [
            ("frontend-external", "frontend"),

            ("frontend", "adservice"),
            ("frontend", "recommendationservice"),
            ("frontend", "productcatalogservice"),
            ("frontend", "cartservice"),
            ("frontend", "shippingservice"),
            ("frontend", "currencyservice"),
            ("frontend", "checkoutservice"),

            ("recommendationservice", "productcatalogservice"),

            ("checkoutservice", "productcatalogservice"),
            ("checkoutservice", "cartservice"),
            ("checkoutservice", "shippingservice"),
            ("checkoutservice", "currencyservice"),
            ("checkoutservice", "paymentservice"),
            ("checkoutservice", "emailservice"),
        ]

    # ============================
    # SOCKSHOP
    # ============================

    elif dataset.lower() == "sockshop":

        edges = [
            ("front-end", "front"),

            ("front", "carts"),
            ("front", "catalogue"),
            ("front", "orders"),
            ("front", "user"),
            ("front", "payment"),
            ("front", "shipping"),
            ("front", "session"),

            ("carts", "carts-db"),
            ("catalogue", "catalogue-db"),
            ("orders", "orders-db"),
            ("user", "user-db"),
            ("session", "session-db"),

            ("orders", "shipping"),
            ("shipping", "queue"),
            ("queue", "queue-master"),
        ]

    # ============================
    # TRAINTICKET
    # ============================

    elif dataset.lower() == "trainticket":

        edges = [

            # UI interactions
            ("ts-ui-dashboard", "ts-travel-service"),
            ("ts-ui-dashboard", "ts-travel2-service"),
            ("ts-ui-dashboard", "ts-user-service"),

            # Travel workflow
            ("ts-travel-service", "ts-route-service"),
            ("ts-travel-service", "ts-train-service"),
            ("ts-travel-service", "ts-seat-service"),
            ("ts-travel-service", "ts-price-service"),

            ("ts-travel2-service", "ts-route-service"),
            ("ts-travel2-service", "ts-train-service"),
            ("ts-travel2-service", "ts-seat-service"),

            # Order workflow
            ("ts-order-service", "ts-seat-service"),
            ("ts-order-service", "ts-price-service"),
            ("ts-order-service", "ts-preserve-service"),

            ("ts-preserve-service", "ts-payment-service"),
            ("ts-preserve-service", "ts-notification-service"),

            ("ts-payment-service", "ts-inside-payment-service"),

            ("ts-rebook-service", "ts-order-service"),
            ("ts-cancel-service", "ts-order-service"),
            ("ts-execute-service", "ts-order-service"),

            # Food subsystem
            ("ts-food-service", "ts-station-service"),
            ("ts-food-service", "ts-train-service"),

            # Consign subsystem
            ("ts-consign-service", "ts-consign-price-service"),
            ("ts-consign-service", "ts-order-service"),

            # Admin services
            ("ts-admin-order-service", "ts-order-service"),
            ("ts-admin-route-service", "ts-route-service"),
            ("ts-admin-travel-service", "ts-travel-service"),
            ("ts-admin-user-service", "ts-user-service"),

            # Service -> DB edges
            ("ts-order-service", "ts-order-mongo"),
            ("ts-route-service", "ts-route-mongo"),
            ("ts-train-service", "ts-train-mongo"),
            ("ts-user-service", "ts-user-mongo"),
            ("ts-price-service", "ts-price-mongo"),
            ("ts-consign-service", "ts-consign-mongo"),
            ("ts-consign-price-service", "ts-consign-price-mongo"),
            ("ts-config-service", "ts-config-mongo"),
        ]

    else:
        raise ValueError(
            "Dataset must be: AIOPS-2020 | GAIA | trainticket | sockshop | onlineboutique"
        )

    # ============================
    # Build adjacency matrix
    # ============================

    for src, dst in edges:
        if src in idx and dst in idx:
            A[idx[src], idx[dst]] = 1

    return A, edges


def build_graph_and_rank(loss, alpha, topology=None, max_lag=3):
    """
    Full pipeline:
    1. infer edges
    2. merge with topology
    3. compute pagerank

    Parameters
    ----------
    loss : ndarray (N, T)
    topology : ndarray (N, N)

    Returns
    -------
    W : adjacency matrix
    ranking : pagerank scores
    """

    N, T = loss.shape

    # 1 infer edges
    # W = compute_lagged_correlation_edges(loss, max_lag)

    # 2 apply topology if provided
    # if topology is not None:
        # W = apply_topology_mask(W, topology)

    # 3 anomaly evidence = latest losses
    # anomaly_scores = np.cumsum(loss,axis=1)[:,-1]
    anomaly_scores = loss[:,-1]

    # 4 pagerank
    ranking = pagerank(W=topology,alpha=alpha, anomaly_scores=anomaly_scores)

    return  None, ranking
