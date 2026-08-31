import torch


def normalize_dataset_per_fault_zscore(
    train_ds,
    val_ds,
    test_ds,
):
    """
    Per-experiment min-max normalization.

    For each fault experiment (sequence), min and max are computed across ALL
    timesteps of that sequence (globally, not per sliding window).  Every graph
    in the sequence is then rescaled to [0, 1] using those values.

    This keeps each experiment self-contained: no information leaks between
    different fault runs, and no dependency on a look-back window size.
    """
    eps = 1e-8

    def func(ds):
        norm_ds = []
        for item in ds:
            if not item:
                norm_ds.append(item)
                continue

            # [T, num_nodes, num_features] — all timesteps in this experiment
            x = item.x

            # per (node, feature) min/max across the time axis
            x_mean = x.mean(dim=0)  # [num_nodes, num_features]
            x_std = x.std(dim=0)  # [num_nodes, num_features]
            denom = x_std + eps

            normalized_item = []
            item_normalized = item.clone()
            item_normalized.x_orig = item.x.clone()
            item_normalized.x = (item_normalized.x - x_mean) / denom
            normalized_item.append(item_normalized)

            norm_ds.append(normalized_item)
        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def normalize_dataset_per_fault_minmax(
    train_ds,
    val_ds,
    test_ds,
):
    """
    Per-experiment min-max normalization.

    For each fault experiment (sequence), min and max are computed across ALL
    timesteps of that sequence (globally, not per sliding window).  Every graph
    in the sequence is then rescaled to [0, 1] using those values.

    This keeps each experiment self-contained: no information leaks between
    different fault runs, and no dependency on a look-back window size.
    """
    eps = 1e-8

    def func(ds):
        norm_ds = []
        for item in ds:
            if not item:
                norm_ds.append(item)
                continue

            # [T, num_nodes, num_features] — all timesteps in this experiment
            x = item.x

            # per (node, feature) min/max across the time axis
            x_min = x.amin(dim=0)  # [num_nodes, num_features]
            x_max = x.amax(dim=0)  # [num_nodes, num_features]
            denom = (x_max - x_min).clamp_min(eps)

            normalized_item = []
            item_normalized = item.clone()
            item_normalized.x_orig = item.x.clone()
            item_normalized.x = (item_normalized.x - x_min) / denom
            normalized_item.append(item_normalized)

            norm_ds.append(normalized_item)
        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def normalize_dataset(
    train_ds, val_ds, test_ds, use_logs, use_traces, use_metrics, window_size
):
    def func(ds):
        norm_ds = []

        for item in ds:
            normalized_item = []

            for start_index in range(len(item) - window_size):

                window_graphs = item[start_index : start_index + window_size]

                x_window = torch.stack([g.x for g in window_graphs], dim=0)

                mean = x_window.mean(dim=0)
                std = x_window.std(dim=0).clamp_min(1e-5)

                graph = item[start_index + window_size].clone()

                graph.x_orig = graph.x.clone()  # save original before normalising
                graph.x = (graph.x - mean) / std
                graph.x = graph.x.clamp(-10, 10)

                normalized_item.append(graph)

            norm_ds.append(normalized_item)

        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def preprocess_dataset_like_baseline(
    train_ds,
    val_ds,
    test_ds,
):
    """
    Build per-sequence tensors that match the baseline metric preprocessing:
    keep only service nodes and metric features, convert memory to MB, and
    normalise each sample with statistics from its pre-injection segment.
    """

    def func(ds):
        processed_ds = []
        for item in ds:
            processed_ds.append(_preprocess_sequence_like_baseline(item))
        return processed_ds

    return func(train_ds), func(val_ds), func(test_ds)


def normalize_dataset_old(train_ds, val_ds, test_ds):
    features = []

    def func(ds):
        norm_ds = []
        for item in ds:
            normal_samples = [g.x for g in item if g.y.item() == 0]
            features.extend(normal_samples)
            mean = torch.cat(features, dim=0).mean(dim=0)
            std = torch.cat(features, dim=0).std(dim=0)
            std[std == 0] = 1.0e-5
            normalized_item = []
            for graph in item:
                new_graph = graph.clone()
                new_graph.x = (new_graph.x - mean) / std
                new_graph.x = new_graph.x.clip(-10, 10)
                normalized_item.append(new_graph)
            norm_ds.append(normalized_item)
        return norm_ds

    norm_train_ds = func(train_ds)
    norm_val_ds = func(val_ds)
    norm_test_ds = func(test_ds)
    return norm_train_ds, norm_val_ds, norm_test_ds


def normalize_dataset_old(train_ds, val_ds, test_ds, use_logs, use_traces, use_metrics):
    features = []
    start_index = 0 if use_traces else 4
    end_index = -1 if use_logs else -3
    indices = (start_index, end_index)
    for item in train_ds:
        normal_samples = [
            g.x[:, indices[0] : indices[1]] for g in item if g.y.item() == 0
        ]
        features.extend(normal_samples)
    mean = torch.cat(features, dim=0).mean(dim=0)
    std = torch.cat(features, dim=0).std(dim=0)
    std[std == 0] = 1.0e-5
    norm_train_ds = []
    for item in train_ds:
        normalized_item = []
        for graph in item:
            new_graph = graph.clone()
            new_graph.x = (new_graph.x[:, indices[0] : indices[1]] - mean) / std
            new_graph.x = new_graph.x.clip(-10, 10)
            normalized_item.append(new_graph)
        norm_train_ds.append(normalized_item)
    norm_val_ds = []
    for item in val_ds:
        normalized_item = []
        for graph in item:
            new_graph = graph.clone()
            new_graph.x = (new_graph.x[:, indices[0] : indices[1]] - mean) / std
            new_graph.x = new_graph.x.clip(-10, 10)
            normalized_item.append(new_graph)
        norm_val_ds.append(normalized_item)
    norm_test_ds = []
    for item in test_ds:
        normalized_item = []
        for graph in item:
            new_graph = graph.clone()
            new_graph.x = (new_graph.x[:, indices[0] : indices[1]] - mean) / std
            new_graph.x = new_graph.x.clip(-10, 10)
            normalized_item.append(new_graph)
        norm_test_ds.append(normalized_item)
    return norm_train_ds, norm_val_ds, norm_test_ds


def _preprocess_sequence_like_baseline(item, clamp=10.0):
    if not item:
        return []

    feature_names = list(item[0].feature_names)
    metric_feature_indices = [
        i
        for i, name in enumerate(feature_names)
        # if _is_baseline_metric_feature(name)
    ]
    if not metric_feature_indices:
        return []

    kept_feature_names = [feature_names[i] for i in metric_feature_indices]

    ordered_nodes = sorted(
        item[0].node_info.items(),
        key=lambda node_and_info: node_and_info[1][0],
    )
    service_nodes = [
        (name, int(info[0])) for name, info in ordered_nodes if float(info[1]) == 1.0
    ]
    if not service_nodes:
        return []

    service_names = [name for name, _ in service_nodes]
    service_indices = [idx for _, idx in service_nodes]
    new_node_info = {name: [new_idx, 1.0] for new_idx, name in enumerate(service_names)}

    processed_item = []
    for graph in item:
        new_graph = graph.clone()
        x = graph.x[service_indices][:, metric_feature_indices]
        x = _convert_mem_features_to_mb(x, kept_feature_names)

        new_graph.x_orig = x.clone()
        new_graph.x = x
        new_graph.feature_names = kept_feature_names
        new_graph.node_info = new_node_info
        processed_item.append(new_graph)

    normal_graphs = [g.x_orig for g in processed_item if g.y.item() == 0]
    if not normal_graphs:
        normal_graphs = [g.x_orig for g in processed_item]

    normal_stack = torch.stack(normal_graphs, dim=0)
    mean = normal_stack.mean(dim=0)
    std = normal_stack.std(dim=0).clamp_min(1e-5)

    for graph in processed_item:
        graph.x = ((graph.x_orig - mean) / std).clamp(-clamp, clamp)

    return processed_item


def _is_baseline_metric_feature(name: str) -> bool:
    for prefix in _BASELINE_NON_METRIC_PREFIXES:
        if name == prefix or name.startswith(prefix):
            return False
    return True


def _convert_mem_features_to_mb(x: torch.Tensor, feature_names):
    mem_indices = [
        i
        for i, name in enumerate(feature_names)
        if name == "mem" or str(name).endswith("_mem")
    ]
    if mem_indices:
        x = x.clone()
        x[:, mem_indices] = x[:, mem_indices] / 1e6
    return x
