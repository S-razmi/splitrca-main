import re
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset
from itertools import chain
import warnings

warnings.filterwarnings("ignore")


# ------------------------------------------------------------
# 1. Stateless Normalizer (Vectorized where possible)
# ------------------------------------------------------------
class StatelessNormalizer:
    def __init__(self):
        self.patterns = [
            (r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?", "<TIME>"),
            (r"\b\d{2}:\d{2}(:\d{2})?\b", "<TIME>"),
            (r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>"),
            (r"ip-\d+-\d+-\d+-\d+(?:\.[A-Za-z0-9\.\-]+)?", "<HOST>"),
            (r"\b[0-9a-fA-F]{8,}\b", "<HEX>"),
            (r"(/[\w\.-]+)+", "<PATH>"),
            (r"https?://[^\s]+", "<URL>"),
            (r"\b\d+\b", "<NUM>"),
        ]
        self.compiled = [(re.compile(p), r) for p, r in self.patterns]

    def normalize(self, text: str) -> str:
        for pat, repl in self.compiled:
            text = pat.sub(repl, text)
        return re.sub(r"\s+", " ", text).strip()

    def normalize_list(self, texts: list[str]) -> list[str]:
        # Still sequential, but pre-compiled + avoids repeated function calls
        return [self.normalize(t) for t in texts]


# ------------------------------------------------------------
# 2. Batched BERT Embedder (GPU-optimized)
# ------------------------------------------------------------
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

    def aggregate_minute(self, logs: list[str]) -> np.ndarray:
        """Encode and mean-pool logs in a minute"""
        if not logs:
            return np.zeros(self.model.config.hidden_size, dtype=np.float32)
        embeddings = self.encode_batch(logs)
        return embeddings.mean(axis=0)


# ------------------------------------------------------------
# 3. Fully Optimized Minute-level Aggregation
# ------------------------------------------------------------
def prep_logs(log_file: pd.DataFrame, batch_size: int = 256) -> pd.DataFrame:
    """
    Fast version:
    - Vectorized normalization
    - Grouped batch encoding
    - Minimal Python loops
    """
    df = log_file.copy()
    df["message"] = df["message"].astype(str)
    df["minute"] = pd.to_datetime(df["datetime"]).dt.floor("min")

    # --- 1. Normalize all messages in one go ---
    normalizer = StatelessNormalizer()
    print("Normalizing messages...")
    df["message_norm"] = normalizer.normalize_list(df["message"].tolist())

    # --- 2. Group by minute and collect texts ---
    print("Grouping logs by minute...")
    grouped = df.groupby("minute")["message_norm"].apply(list)

    # --- 3. Batch encode per-minute logs ---
    embedder = BatchedLogEmbedder(batch_size=batch_size)
    vectors = []

    print(f"Encoding {len(grouped)} minute(s) with batched BERT...")
    for minute, logs in tqdm(grouped.items(), desc="Minute embeddings"):
        vec = embedder.aggregate_minute(logs)
        vectors.append((minute, vec))

    # --- 4. Build final DataFrame ---
    records = [
        {"minute": minute, **{f"emb_{i}": v for i, v in enumerate(vec)}}
        for minute, vec in vectors
    ]
    df_emb = pd.DataFrame(records).set_index("minute").sort_index()

    print(f"Generated per-minute embeddings: {df_emb.shape}")
    return df_emb
