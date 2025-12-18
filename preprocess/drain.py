import torch
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.file_persistence import FilePersistence
from collections import defaultdict, Counter
import pandas as pd
import numpy as np
from scipy.stats import entropy


def extract_log_features(df, window="1min", baseline_stats=None):
    features = []

    for (service, wstart), g in df.groupby(
        ["container_name", pd.Grouper(key="datetime", freq=window)]
    ):
        if len(g) == 0:
            continue

        template_counts = Counter(g["template_id"])
        total_logs = sum(template_counts.values())

        probs = np.array(list(template_counts.values())) / total_logs

        feat = {
            "container": service,
            "window_start": wstart,
            "log_volume": total_logs,
            # Entropy of template distribution
            "template_entropy": entropy(probs),
            # Number of distinct templates
            "num_templates": len(template_counts),
            # New template ratio
        }

        # Optional: KL divergence from baseline
        if baseline_stats:
            base_dist = baseline_stats["template_dist"]
            cur_dist = defaultdict(float)

            for tid, cnt in template_counts.items():
                cur_dist[tid] = cnt / total_logs

            # align distributions
            p = []
            q = []
            for tid in base_dist:
                p.append(cur_dist.get(tid, 1e-9))
                q.append(base_dist[tid])

            feat["kl_divergence"] = entropy(p, q)
            feat["new_template_ratio"] = np.mean(
                [tid not in baseline_stats["templates_seen"] for tid in template_counts]
            )

        features.append(feat)

    return pd.DataFrame(features)


def prep_drain_features(
    nodes,
    logs_df,
    template_miner,  # function that maps list[str] -> np.ndarray [B, D]
):
    nodes = list(nodes)
    logs_df["minute"] = logs_df["datetime"].dt.floor("min")

    minutes = list(logs_df["minute"].unique())

    node_to_idx = {n: i for i, n in enumerate(nodes)}
    minute_to_idx = {m: i for i, m in enumerate(minutes)}

    num_nodes = len(nodes)
    num_minutes = len(minutes)

    gb = logs_df.groupby(["minute", "container_name"])
    grouped_items = list(gb.groups.items())

    logs_df["template_id"] = logs_df["message_norm"].apply(
        template_miner.extract_template_id
    )
    features = extract_log_features(logs_df)
    features = features.set_index(["container", "window_start"])
    final = np.zeros((num_nodes, num_minutes, features.shape[1]), dtype=np.float32)
    for (minute, node), idx in grouped_items:
        # Skip logs for nodes or minutes we don't care about
        if minute not in minute_to_idx or node not in node_to_idx:
            continue

        values = features.loc[(node, minute)].to_list()

        t_idx = minute_to_idx[minute]
        n_idx = node_to_idx[node]

        final[n_idx, t_idx, :] = values

    return torch.from_numpy(final).float()


def compute_baseline(df):
    counts = Counter(df["template_id"])
    total = sum(counts.values())

    return {
        "templates_seen": set(counts.keys()),
        "template_dist": {tid: cnt / total for tid, cnt in counts.items()},
    }


class TemplateExtractor:
    def __init__(
        self,
        drain_depth=4,
        drain_sim_th=0.4,
        max_children=100,
        max_cluster=1000,
        config_path="drain3.bin",
    ):
        self.config_path = config_path
        self.template_miner = self.setup_drain(
            drain_depth=drain_depth,
            drain_sim_th=drain_sim_th,
            max_children=max_children,
            max_cluster=max_cluster,
            config_path=config_path,
        )

    @staticmethod
    def setup_drain(drain_depth, drain_sim_th, max_children, max_cluster, config_path):
        config = TemplateMinerConfig()
        persistence = FilePersistence(config_path)

        # Important for generalization
        config.drain_depth = drain_depth
        config.drain_sim_th = drain_sim_th
        config.max_children = max_children
        config.max_clusters = max_cluster

        return TemplateMiner(config=config, persistence_handler=persistence)

    def extract_template_id(self, text):
        output = self.template_miner.add_log_message(text)
        return output["cluster_id"]

    def extract_template(self, text):
        output = self.template_miner.add_log_message(text)
        return output["template_mined"]

    def save_state(self, snapshot_reason):
        self.template_miner.save_state(snapshot_reason)
