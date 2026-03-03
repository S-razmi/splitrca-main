import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import warnings

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from collections import defaultdict, Counter
from scipy.stats import entropy

warnings.filterwarnings("ignore")


class BatchedLogEmbedder:
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: str = None,
        batch_size: int = 32,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode list of texts in batches → [N, hidden_dim]"""
        if not texts:
            hidden = self.model.config.hidden_size
            return np.zeros((0, hidden), dtype=np.float32)

        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            ).to(self.device)

            outputs = self.model(**inputs)
            last_hidden = outputs.last_hidden_state  # [B, L, D]

            # Mean pooling over sequence length
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (last_hidden * mask).sum(1) / mask.sum(1)
            embeddings.append(pooled.cpu().numpy())

        return np.concatenate(embeddings, axis=0)

    def __call__(self, logs: list[str]) -> np.ndarray:
        """Encode and mean-pool logs in a minute"""
        if not logs:
            return np.zeros(self.model.config.hidden_size, dtype=np.float32)
        embeddings = self.encode_batch(logs)
        return embeddings


# ------------------------------------------------------------
# 3. Fully Optimized Minute-level Aggregation
# ------------------------------------------------------------
def prep_logs(
    nodes,
    minutes,
    log_df: pd.DataFrame,
    system_id: str,
    datetime_col: str = "datetime",
    msg_col: str = "message",
    batch_size: int = 32,
    input_freq: str = "1min",
) -> pd.DataFrame:
    """
    Normalize + BERT-encode logs → minute-level vectors.
    Args:
        log_df: DataFrame with at least [datetime_col, msg_col]
        system_id: {1,2,3} selects service tag mapping
    """
    df = log_df.copy()
    df[msg_col] = df[msg_col].astype(str)
    df["minute"] = pd.to_datetime(df[datetime_col]).dt.floor(input_freq)
    NO_LOG_EMB = np.random.normal(0, 1, 768).astype(np.float32)
    # --- normalize ---
    normalizer = StatelessNormalizer(system_id=system_id)
    print("Normalizing messages...")
    df["message_norm"] = normalizer.normalize_list(df[msg_col].tolist())

    # --- group ---
    print("Grouping logs by minute...")
    # grouped = df.groupby("minute")["message_norm"].apply(list)

    # --- embed ---
    embedder = BatchedLogEmbedder(batch_size=batch_size)

    grouped = compute_node_minute_log_embeddings(
        nodes, minutes, df, embed_fn=embedder, fill_vec=NO_LOG_EMB
    )
    # print(f"Encoding {len(grouped)} minute(s) ...")
    # records = []
    # for minute, msgs in tqdm(grouped.items(), desc="Minute embeddings"):
    #     vec = embedder.aggregate_minute(msgs)
    #     rec = {"minute": minute, **{f"emb_{i}": v for i, v in enumerate(vec)}}
    #     records.append(rec)

    # emb_df = pd.DataFrame(records).set_index("minute").sort_index()
    # print(f"Generated per-minute embeddings: {emb_df.shape}")
    return grouped


def compute_node_minute_log_embeddings(
    nodes,
    minutes,
    logs_df,
    embed_fn,  # function that maps list[str] -> np.ndarray [B, D]
    fill_vec,
    embedding_dim=768,
    batch_size=32,
    max_logs_per_minute=50,
    max_chars_per_log=300,
):
    """
    Computes per-minute log embeddings for each node.

    Parameters
    ----------
    nodes : iterable
        All nodes you want embeddings for (e.g. container names).
    minutes : iterable
        All minute timestamps you want embeddings for.
    logs_df : pd.DataFrame
        Must contain columns:
            - 'minute' (datetime, floored per minute)
            - 'container_name'
            - 'message_norm' (normalized text)
    embed_fn : callable
        Takes list[str] -> np.ndarray of shape [B, embedding_dim]

    Returns
    -------
    torch.Tensor
        Tensor of shape [N, T, D] where:
            N = len(nodes)
            T = len(minutes)
            D = embedding_dim
    """

    # ------------------------------------------------------
    # 1. Map nodes/minutes to indices for final tensor
    # ------------------------------------------------------
    nodes = list(nodes)
    minutes = list(minutes)

    node_to_idx = {n: i for i, n in enumerate(nodes)}
    minute_to_idx = {m: i for i, m in enumerate(minutes)}

    num_nodes = len(nodes)
    num_minutes = len(minutes)

    # If there are no logs at all, return pure fill tensor
    if logs_df is None or logs_df.empty:
        return torch.full(
            (num_nodes, num_minutes, embedding_dim),
            fill_vec,
            dtype=torch.float,
        )

    # ------------------------------------------------------
    # 2. Group logs by (minute, node) but only for known nodes & minutes
    # ------------------------------------------------------
    gb = logs_df.groupby(["minute", "container_name"])
    grouped_items = list(gb.groups.items())

    # ------------------------------------------------------
    # 3. Collect ALL logs for a global batched embed
    # ------------------------------------------------------
    per_log_texts = []  # ["log text 1", "log text 2", ...]
    log_owner = []  # [(minute, node), ...] aligned with per_log_texts

    for (minute, node), idx in grouped_items:
        # Skip logs for nodes or minutes we don't care about
        if minute not in minute_to_idx or node not in node_to_idx:
            continue

        logs = logs_df.loc[idx, "message_norm"].astype(str).tolist()

        # --- deduplicate (order-preserving)
        seen = set()
        unique_logs = []
        for x in logs:
            if x not in seen:
                seen.add(x)
                unique_logs.append(x)
        logs = unique_logs

        # --- truncate individual logs
        logs = [x[:max_chars_per_log] for x in logs]

        # --- cap number of logs per (minute, node)
        if len(logs) > max_logs_per_minute:
            # keep last max_logs_per_minute (or random.sample)
            logs = logs[-max_logs_per_minute:]
            # logs = random.sample(logs, max_logs_per_minute)

        # --- record each log individually for global batching
        for log_txt in logs:
            per_log_texts.append(log_txt)
            log_owner.append((minute, node))

    # ------------------------------------------------------
    # 4. Embed ALL logs in batches
    # ------------------------------------------------------
    if len(per_log_texts) == 0:
        # No logs for any (minute,node) → everything is fill
        return fill_vec.view(1, 1, -1).repeat(num_nodes, num_minutes, 1)

    all_embs = []
    for i in range(0, len(per_log_texts), batch_size):
        batch = per_log_texts[i : i + batch_size]
        batch_emb = embed_fn(batch)  # [B, D] np.ndarray
        all_embs.append(batch_emb)

    all_embs = np.vstack(all_embs)  # [total_logs, D]
    assert all_embs.shape[0] == len(log_owner)

    # ------------------------------------------------------
    # 5. Aggregate log embeddings per (minute, node)
    # ------------------------------------------------------
    # bucket[(minute, node)] -> list of embeddings (np.ndarray)
    bucket = {}

    for (minute, node), emb in zip(log_owner, all_embs):
        key = (minute, node)
        if key not in bucket:
            bucket[key] = []
        bucket[key].append(emb)

    # ------------------------------------------------------
    # 6. Build final tensor [N, T, D]
    # ------------------------------------------------------
    final = np.zeros((num_nodes, num_minutes, embedding_dim), dtype=np.float32)

    for m in minutes:
        t_idx = minute_to_idx[m]
        for n in nodes:
            n_idx = node_to_idx[n]

            key = (m, n)
            if key not in bucket:
                # node has no logs at this minute → fill
                final[n_idx, t_idx] = fill_vec
            else:
                emb_list = bucket[key]
                final[n_idx, t_idx] = np.mean(emb_list, axis=0)

    return torch.from_numpy(final).float()


def setup_drain():
    config = TemplateMinerConfig()
    config.load("drain3.ini", required=False)

    # Important for generalization
    config.drain_depth = 4
    config.drain_sim_th = 0.4
    config.max_children = 100
    config.max_clusters = 10000

    return TemplateMiner(config=config)


def parse_log_line(line):
    """
    Very lightweight parser.
    Adjust if your format differs.
    """
    parts = line.strip().split(" ", 4)
    if len(parts) < 5:
        return None

    ts = f"{parts[0]} {parts[1]}"
    level = parts[2]
    service = parts[3]
    message = parts[4]

    return {
        "timestamp": pd.to_datetime(ts),
        "level": level,
        "service": service,
        "message": message,
    }


def drain_logs(log_lines, template_miner):
    rows = []

    for line in log_lines:
        parsed = parse_log_line(line)
        if not parsed:
            continue

        result = template_miner.add_log_message(parsed["message"])

        rows.append(
            {
                "timestamp": parsed["timestamp"],
                "service": parsed["service"],
                "level": parsed["level"],
                "template_id": result["cluster_id"],
                "template": result["template_mined"],
            }
        )

    return pd.DataFrame(rows)


def extract_log_features(df, input_freq="1min", baseline_stats=None):
    features = []

    for (service, wstart), g in df.groupby(
        ["service", pd.Grouper(key="timestamp", freq=input_freq)]
    ):
        if len(g) == 0:
            continue

        template_counts = Counter(g["template_id"])
        total_logs = sum(template_counts.values())

        probs = np.array(list(template_counts.values())) / total_logs

        feat = {
            "service": service,
            "window_start": wstart,
            "log_volume": total_logs,
            # Entropy of template distribution
            "template_entropy": entropy(probs),
            # Number of distinct templates
            "num_templates": len(template_counts),
            # New template ratio
            "new_template_ratio": (
                np.mean(
                    [
                        tid not in baseline_stats["templates_seen"]
                        for tid in template_counts
                    ]
                )
                if baseline_stats
                else 0.0
            ),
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
        else:
            feat["kl_divergence"] = 0.0

        features.append(feat)

    return pd.DataFrame(features)


def compute_baseline(df):
    counts = Counter(df["template_id"])
    total = sum(counts.values())

    return {
        "templates_seen": set(counts.keys()),
        "template_dist": {tid: cnt / total for tid, cnt in counts.items()},
    }
