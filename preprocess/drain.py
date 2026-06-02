import re
import torch
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from collections import defaultdict, Counter
import pandas as pd
import numpy as np
from scipy.stats import entropy

# Compiled regex that matches log lines indicating an error condition.
# Patterns are drawn from the three microservice datasets (SS, TT, OB):
#   - "ERROR" word       — explicit Java/Go/Spring-Boot log level
#   - exception          — Java/Python exceptions (I/O exception, ProcessingException, …)
#   - failed             — operation failures
#   - fatal              — fatal errors
#   - timeout/timed out  — request or connection timeouts
#   - connection refused/reset — network-level failures
#   - upstream connect error   — Envoy/Istio proxy failures
#   - service unavailable      — availability failures
#   - HTTP 5xx in JSON body    — {"statusCode":503, …} pattern in order responses
#   - HTTP 5xx in access log   — Nginx "GET /path HTTP/1.1" 503 format
_ERROR_RE = re.compile(
    r'(?<!\w)ERROR(?!\w)'               # explicit ERROR log level
    r'|(?i)\bexception\b'               # Java/Python exceptions
    r'|(?i)\bfailed\b'                  # operation failures
    r'|(?i)\bfatal\b'                   # fatal errors
    r'|(?i)\btimed?\s*out\b'            # timeout / timed out
    r'|(?i)connection\s+refused'        # connection refused
    r'|(?i)connection\s+reset'          # connection reset
    r'|(?i)upstream\s+connect\s+error'  # Envoy/proxy upstream errors
    r'|(?i)service\s+unavailable'       # service unavailability
    r'|"statusCode"\s*:\s*5\d{2}'       # JSON HTTP 5xx (Order response bodies)
    r'|"\s5[0-9]{2}\s'                  # access-log HTTP 5xx  ("GET /path" 503 -)
)


def extract_log_features(df, input_freq="1min", baseline_stats=None):
    features = []

    for (service, wstart), g in df.groupby(
        ["container_name", pd.Grouper(key="datetime", freq=input_freq)]
    ):
        if len(g) == 0:
            continue

        template_counts = Counter(g["template_id"])
        total_logs = sum(template_counts.values())

        probs = np.array(list(template_counts.values())) / total_logs

        error_count = int(
            g["message"].astype(str).str.contains(_ERROR_RE, regex=True).sum()
        )

        feat = {
            "container": service,
            "window_start": wstart,
            "log_volume": total_logs,
            "template_entropy": entropy(probs),
            "num_templates": len(template_counts),
            "error_count": error_count,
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
    logs_df,
    features_df=None,
    nodes=None,
    minutes=None,
    input_freq="1min",
):
    """
    Vectorized version of prep_drain_features.
    """
    if nodes is None:
        nodes = logs_df["container"].unique()
    if minutes is None:
        minutes = logs_df["datetime"].dt.floor(input_freq).unique()

    nodes = list(nodes)
    minutes = list(minutes)

    if features_df is None:
    # Extract features using the existing function
        features_df = extract_log_features(logs_df, input_freq=input_freq)


    if features_df.empty:
        return torch.zeros((len(nodes), len(minutes), 0), dtype=torch.float32)

    # Set index to match the target alignment (container, time)
    features_df = features_df.set_index(["container", "window_start"])

    # Create a MultiIndex of all (node, minute) combinations
    full_index = pd.MultiIndex.from_product(
        [nodes, minutes], names=["container", "window_start"]
    )

    # Reindex to align features with all nodes and minutes, filling missing values with 0
    # This automatically handles filtering, alignment, and missing value imputation.
    aligned_features = features_df.reindex(full_index, fill_value=0)
    feature_names = aligned_features.columns.tolist()
    # Reshape from (N*T, F) to (N, T, F)
    num_nodes = len(nodes)
    num_minutes = len(minutes)
    num_features = aligned_features.shape[1]

    final = aligned_features.values.reshape(
        num_nodes, num_minutes, num_features
    ).astype(np.float32)

    return torch.from_numpy(final).float(), feature_names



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
        # persistence = FilePersistence(config_path)

        # Important for generalization
        config.drain_depth = drain_depth
        config.drain_sim_th = drain_sim_th
        config.max_children = max_children
        config.max_clusters = max_cluster

        return TemplateMiner(config=config, persistence_handler=None)

    def extract_template_id(self, text):
        output = self.template_miner.add_log_message(text)
        return output["cluster_id"]

    def extract_template(self, text):
        output = self.template_miner.add_log_message(text)
        return output["template_mined"], output["cluster_id"]

    def save_state(self, snapshot_reason):
        self.template_miner.save_state(snapshot_reason)
