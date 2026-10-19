import torch


def normalize_dataset_per_fault_diff(
    train_ds,
    val_ds,
    test_ds,
):
    """
    Per-experiment normalization on step-to-step percentage change.

    Instead of normalizing the raw feature values, this normalizes the
    percentage change between consecutive timesteps:

        pct_diff[t] = (x[t] - x[t-1]) / x[t-1]

    The percentage changes are then z-score scaled using the mean/std of
    the percentage changes within that same experiment.

    The first timestep of every sequence has no predecessor and is
    dropped, so `x`, `x_orig`, and `y` all shrink by one timestep.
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
            if x.shape[0] < 2:
                raise ValueError(
                    f"Sequence for {item.root_cause, item.fault_type, item.run} "
                    "has fewer than 2 timesteps; cannot compute step differences."
                )

            # [T-1, num_nodes, num_features]
            prev = x[:-1]
            pct_diff = (x[1:] - prev) / (prev.abs() + eps)

            # per (node, feature) mean/std of the percentage changes
            pct_mean = pct_diff.mean(dim=0)  # [num_nodes, num_features]
            pct_std = pct_diff.std(dim=0)  # [num_nodes, num_features]
            denom = pct_std + eps

            item_normalized = item.clone()
            item_normalized.x_orig = pct_diff.clone()
            item_normalized.x = pct_diff.clone()
            item_normalized.y = item.y[:, 1:]

            norm_ds.append(item_normalized)
        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def _safe_divide(num, den):
    """num / den, and 0 where den == 0 (there num is 0 too: a constant feature)."""
    return torch.where(den > 0, num / den, torch.zeros_like(num))


def normalize_dataset_per_run(train_ds, val_ds, test_ds, method, window_size=None):
    """Normalize every run with statistics of that run only, per (node, feature).
    "zscore": mean/std over the whole run; "minmax": min/max over the whole run
    (both see the fault period); "rolling": causal z-score against the trailing
    window_size steps up to and including t (fewer at the start of the run)."""

    def rolling(x):
        if window_size is None or window_size < 2:
            raise ValueError(f"rolling needs window_size >= 2, got {window_size}")
        if x.shape[0] < window_size:
            raise ValueError(f"run of {x.shape[0]} steps is shorter than window_size={window_size}")
        mean = torch.empty_like(x)
        std = torch.empty_like(x)
        for t in range(window_size - 1):  # expanding window at the start of the run
            mean[t] = x[: t + 1].mean(dim=0)
            std[t] = x[: t + 1].std(dim=0, unbiased=False)
        windows = x.unfold(0, window_size, 1)  # [T - w + 1, N, F, w]
        mean[window_size - 1 :] = windows.mean(dim=-1)
        std[window_size - 1 :] = windows.std(dim=-1, unbiased=False)
        return _safe_divide(x - mean, std)

    def norm(x):
        if method == "zscore":
            return _safe_divide(x - x.mean(dim=0), x.std(dim=0))
        if method == "minmax":
            low = x.amin(dim=0)
            return _safe_divide(x - low, x.amax(dim=0) - low)
        if method == "rolling":
            return rolling(x)
        raise ValueError(f"method must be 'zscore', 'minmax' or 'rolling', got {method!r}")

    def func(ds):
        norm_ds = []
        for item in ds:
            item = item.clone()
            item.x_orig = item.x.clone()
            item.x = norm(item.x)
            norm_ds.append(item)
        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def normalize_dataset_per_dataset_zscore(
    train_ds,
    val_ds,
    test_ds,
    spread_floor_frac,
    margin=50,
    baseline_window=150,
    use_run_correction=True,
    use_train_global=True,
    use_asinh=True,
):
    """
    Normalize each item using a single global scale learned from the
    training set, after first correcting for each run's own baseline.

    The first occurrence of y == 1 is treated as the fault onset.
    The `margin` steps immediately before the fault are excluded from
    the normalization statistics.

    Different experiment runs (train and val/test are disjoint chaos
    runs) can sit at different absolute baseline levels, and fluctuate
    with different spreads, even when nothing is wrong yet, since each
    run has its own idiosyncratic background load. Applying one global
    mean/std verbatim to every run makes a val run's own normal period
    look shifted and/or over-/under-dispersed relative to what the
    model saw as "normal" during training. To correct for this, each
    item is first re-centered on its own early-window median and
    rescaled by its own early-window IQR (the first `baseline_window`
    observations of that same run) before the shared global scale is
    applied.

    Normalization:
        x_norm = asinh(((x - run_baseline) / run_spread - mean) / std)

    The run spread (early-window IQR) is floored at `spread_floor_frac`
    times the feature's pooled raw standard deviation over all normal
    training observations: a feature that happens to be flat during a
    run's early window would otherwise turn any later movement into
    thousands of "sigmas". The final asinh replaces a hard clamp — it is
    the identity near zero and logarithmic for large values, so the
    ordering and dynamics of large excursions survive instead of being
    flattened to a constant.

    Args:
        spread_floor_frac: Fraction of the pooled raw std used as the
            lower bound of each run's own spread.
        train_ds: Training dataset.
        val_ds: Validation dataset.
        test_ds: Test dataset.
        margin: Number of steps before the fault to exclude when
            pooling training statistics.
        baseline_window: Number of leading timesteps of each run used
            to compute that run's own baseline and spread.

    Returns:
        normalized_train_ds,
        normalized_val_ds,
        normalized_test_ds
    """

    if spread_floor_frac <= 0:
        raise ValueError(f"spread_floor_frac must be > 0, got {spread_floor_frac}")

    def normal_end_of(item):
        anomaly_indices = torch.where(item.y == 1)[0]
        if len(anomaly_indices) == 0:
            return item.x.shape[0]
        return max(0, anomaly_indices[0].item() - margin)

    def get_pooled_raw_scale(ds):
        """[N, F] std of the RAW values over all normal training observations
        of every run. Used only as a floor for the per-run spread."""
        parts = []
        for item in ds:
            normal_x = item.x[: normal_end_of(item)]
            if normal_x.shape[0] == 0:
                raise ValueError("No normal data available after applying the margin.")
            parts.append(normal_x)
        return torch.cat(parts, dim=0).std(dim=0)

    spread_floor = spread_floor_frac * get_pooled_raw_scale(train_ds)

    def get_run_baseline(item):
        """Per-node/feature median and IQR of this run's own early window,
        the IQR floored at a fraction of the pooled raw scale."""

        # [T, N, F]
        x = item.x

        window_end = min(baseline_window, x.shape[0])
        early_x = x[:window_end]

        # [N, F]
        median = early_x.median(dim=0).values
        q1 = torch.quantile(early_x, 0.25, dim=0)
        q3 = torch.quantile(early_x, 0.75, dim=0)
        spread = torch.maximum(q3 - q1, spread_floor).clamp_min(1e-5)

        return median, spread

    def get_normal_statistics(ds, margin=50):
        """
        Calculate global normalization statistics from all normal
        training observations, after removing each run's own baseline
        and spread.

        Returns:
            mean: [N, F]
            std:  [N, F]
        """

        normal_parts = []

        for item in ds:

            # [T, N, F]
            x = item.x

            # [T]
            y = item.y
            if y.dim() != 1:
                raise ValueError(f"Expected 1-D labels [T], got shape {tuple(y.shape)}")

            # Find first anomaly
            anomaly_indices = torch.where(y == 1)[0]

            if len(anomaly_indices) == 0:
                # No anomaly: use entire sequence
                normal_end = x.shape[0]
            else:
                fault_start = anomaly_indices[0].item()

                # Exclude the `margin` observations immediately
                # before the fault
                normal_end = max(0, fault_start - margin)

            normal_x = x[:normal_end]

            if normal_x.shape[0] == 0:
                raise ValueError("No normal data available after applying the margin.")

            if use_run_correction:
                baseline, spread = get_run_baseline(item)
                normal_x = (normal_x - baseline) / spread
            normal_parts.append(normal_x)

        # Pool all baseline-and-spread-corrected normal observations
        # [total_normal_timesteps, N, F]
        normal_x = torch.cat(normal_parts, dim=0)

        # Global statistics per node/feature
        # [N, F]
        mean = normal_x.mean(dim=0)

        std = normal_x.std(dim=0)

        return mean, std

    # Calculate shared statistics only when that normalization stage is active.
    if use_train_global:
        mean, std = get_normal_statistics(train_ds, margin)

    def normalize(ds):
        norm_ds = []

        for item in ds:

            x = item.x

            normalized_x = x
            if use_run_correction:
                baseline, spread = get_run_baseline(item)
                normalized_x = (normalized_x - baseline) / spread
            if use_train_global:
                normalized_x = (normalized_x - mean) / (std + 1e-6)
            # Smooth compression instead of a hard clamp (see docstring).
            if use_asinh:
                normalized_x = torch.asinh(normalized_x)

            item = item.clone()

            item.x_orig = item.x.clone()
            item.x = normalized_x

            norm_ds.append(item)

        return norm_ds

    return (
        normalize(train_ds),
        normalize(val_ds),
        normalize(test_ds),
    )


def normalize_dataset_calib(train_ds, val_ds, test_ds, calib_indices, method):
    """Normalize every run with one [N, F] center/scale from the whole runs
    (normal and fault steps) of the calibration runs val_ds[calib_indices].
    method "zscore": (x - mean) / std; "minmax": (x - min) / (max - min).
    No per-run statistics. Features constant over the calibration runs are
    only centered (scale 1); their count is printed."""
    calib_x = torch.cat([val_ds[i].x for i in calib_indices], dim=0)
    if method == "zscore":
        center = calib_x.mean(dim=0)
        scale = calib_x.std(dim=0)
    elif method == "minmax":
        center = calib_x.min(dim=0).values
        scale = calib_x.max(dim=0).values - center
    else:
        raise ValueError(f"method must be 'zscore' or 'minmax', got {method!r}")
    constant = scale == 0
    print(f"  Calibration {method}: {len(calib_indices)} runs, "
          f"{int(constant.sum())}/{constant.numel()} (node, feature) pairs constant -> scale 1")
    scale = torch.where(constant, torch.ones_like(scale), scale)

    def normalize(ds):
        norm_ds = []
        for item in ds:
            item = item.clone()
            item.x_orig = item.x.clone()
            item.x = (item.x - center) / scale
            norm_ds.append(item)
        return norm_ds

    return normalize(train_ds), normalize(val_ds), normalize(test_ds)


def normalize_dataset_per_dataset_robust(
    train_ds,
    val_ds,
    test_ds,
    margin=50,
):
    """
    Normalize each item using robust statistics calculated from
    its normal training portion.

    The first occurrence of y == 1 is treated as the fault onset.
    The `margin` steps immediately before the fault are excluded
    from the normalization statistics.

    Normalization:
        x_norm = (x - median) / IQR

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.
        test_ds: Test dataset.
        margin: Number of steps before the fault to exclude.

    Returns:
        normalized_train_ds,
        normalized_val_ds,
        normalized_test_ds
    """

    def get_normal_statistics(ds, margin=50):
        """
        Calculate robust normalization statistics from all normal
        training observations in the dataset.

        Returns:
            median: [N, F]
            iqr:    [N, F]
        """

        normal_parts = []

        for item in ds:

            # [T, N, F]
            x = item.x

            # [T]
            y = item.y
            if y.dim() != 1:
                raise ValueError(f"Expected 1-D labels [T], got shape {tuple(y.shape)}")

            # Find first anomaly
            anomaly_indices = torch.where(y == 1)[0]

            if len(anomaly_indices) == 0:
                # No anomaly: use entire sequence
                normal_end = x.shape[0]
            else:
                fault_start = anomaly_indices[0].item()

                # Exclude the `margin` observations immediately
                # before the fault
                normal_end = max(0, fault_start - margin)

            normal_x = x[:normal_end]

            if normal_x.shape[0] == 0:
                raise ValueError("No normal data available after applying the margin.")

            normal_parts.append(normal_x)

        # Pool all normal observations
        # [total_normal_timesteps, N, F]
        normal_x = torch.cat(normal_parts, dim=0)

        # Robust statistics per node/feature
        # [N, F]
        median = normal_x.median(dim=0).values

        q1 = torch.quantile(
            normal_x,
            0.25,
            dim=0,
        )

        q3 = torch.quantile(
            normal_x,
            0.75,
            dim=0,
        )

        iqr = (q3 - q1).clamp_min(1e-5)

        return median, iqr

    # Calculate statistics ONLY from training data
    median, iqr = get_normal_statistics(train_ds, margin)

    def normalize(ds):
        norm_ds = []

        for item in ds:

            x = item.x

            normalized_x = (x - median) / iqr
            normalized_x = normalized_x.clamp(-10, 10)

            item = item.clone()

            item.x_orig = item.x.clone()
            item.x = normalized_x

            norm_ds.append(item)

        return norm_ds

    return (
        normalize(train_ds),
        normalize(val_ds),
        normalize(test_ds),
    )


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


def normalize_dataset_first_n_zscore(
    train_ds,
    val_ds,
    test_ds,
    n=200,
    eps=1e-6,
):
    """
    Normalize each item using statistics calculated from the first `n`
    timesteps of every training sequence, assumed to be fault-free.

    Normalization:
        x_norm = (x - mean) / std

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.
        test_ds: Test dataset.
        n: Number of leading timesteps treated as normal/fault-free.
        eps: Minimum std below which a (node, feature) column is treated as
            constant and left un-scaled instead of dividing by ~0.

    Returns:
        normalized_train_ds,
        normalized_val_ds,
        normalized_test_ds
    """

    def get_first_n_statistics(ds, n):
        """
        Calculate z-score statistics from the first `n` observations of
        every training sequence.

        Returns:
            mean: [N, F]
            std:  [N, F]
        """

        normal_parts = []

        for item in ds:

            # [T, N, F]
            x = item.x

            if x.shape[0] < n:
                raise ValueError(
                    f"Sequence for {item.root_cause, item.fault_type, item.run} "
                    f"has only {x.shape[0]} steps, fewer than n={n}."
                )

            normal_parts.append(x[:n])

        # Pool all normal observations
        # [total_normal_timesteps, N, F]
        normal_x = torch.cat(normal_parts, dim=0)

        # Statistics per node/feature
        # [N, F]
        mean = normal_x.mean(dim=0)
        std = normal_x.std(dim=0)

        return mean, std

    # Calculate statistics ONLY from training data
    mean, std = get_first_n_statistics(train_ds, n)

    # Constant (node, feature) columns (e.g. features unavailable for a
    # given node, which are zero-padded and therefore always constant)
    # would otherwise divide by ~0 and blow up to NaN/Inf. Leave them
    # un-scaled instead.
    safe_std = torch.where(std > eps, std, torch.ones_like(std))

    def normalize(ds):
        norm_ds = []

        for item in ds:

            x = item.x

            normalized_x = (x - mean) / safe_std
            normalized_x = normalized_x.clamp(-1, 1)

            item = item.clone()

            item.x_orig = item.x.clone()
            item.x = normalized_x

            norm_ds.append(item)

        return norm_ds

    return (
        normalize(train_ds),
        normalize(val_ds),
        normalize(test_ds),
    )
