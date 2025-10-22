import re
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


# ------------------------------------------------------------
# 1. Stateless Normalizer
# ------------------------------------------------------------
def stateless_normalize(line: str) -> str:
    """Regex-based, stateless log normalization (no learned state)."""
    line = re.sub(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?", "<TIME>", line)
    line = re.sub(r"\b\d{2}:\d{2}(:\d{2})?\b", "<TIME>", line)
    line = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", line)
    line = re.sub(r"ip-\d+-\d+-\d+-\d+(?:\.[A-Za-z0-9\.\-]+)?", "<HOST>", line)
    line = re.sub(r"\b[0-9a-fA-F]{8,}\b", "<HEX>", line)
    line = re.sub(r"(/[\w\.-]+)+", "<PATH>", line)
    line = re.sub(r"https?://[^\s]+", "<URL>", line)
    line = re.sub(r"\b\d+\b", "<NUM>", line)
    line = re.sub(r"\s+", " ", line).strip()
    return line


# ------------------------------------------------------------
# 2. Stateless BERT Embedder
# ------------------------------------------------------------
class StatelessLogEmbedder:
    def __init__(self, model_name: str = "bert-base-uncased", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of log lines → [N, hidden_dim] embeddings."""
        if len(texts) == 0:
            return np.zeros((1, self.model.config.hidden_size))

        embeddings = []
        for text in texts:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
                last_hidden = outputs.last_hidden_state
                mask = (
                    inputs["attention_mask"]
                    .unsqueeze(-1)
                    .expand(last_hidden.size())
                    .float()
                )
                mean_pooled = (last_hidden * mask).sum(1) / mask.sum(1)
                embeddings.append(mean_pooled.cpu().numpy().flatten())
        return np.stack(embeddings)

    def aggregate_minute(self, logs: list[str]) -> np.ndarray:
        """Aggregate all logs in a minute into a single vector (mean pooling)."""
        embeddings = self.encode(logs)
        return np.mean(embeddings, axis=0)


# ------------------------------------------------------------
# 3. Minute-level Aggregation Function
# ------------------------------------------------------------
def prep_logs(log_file: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate all logs within each minute (across all containers) into a single vector.
    Output: DataFrame indexed by 'minute', with embedding columns [emb_0 ... emb_n].
    """
    # --- Prepare ---
    log_file = log_file.copy()
    log_file["message"] = log_file["message"].astype(str)
    log_file["message_norm"] = log_file["message"].apply(stateless_normalize)
    log_file["minute"] = log_file["datetime"].dt.floor("min")

    embedder = StatelessLogEmbedder()

    # --- Aggregate per minute ---
    vectors = []
    for minute, group in tqdm(
        log_file.groupby("minute"), desc="Encoding minute-level embeddings"
    ):
        logs = group["message_norm"].tolist()
        vec = embedder.aggregate_minute(logs)
        vectors.append((minute, vec))

    # --- Convert to DataFrame ---
    records = []
    for minute, vec in vectors:
        row = {"minute": minute}
        row.update({f"emb_{i}": v for i, v in enumerate(vec)})
        records.append(row)

    df_emb = pd.DataFrame(records).set_index("minute").sort_index()
    print(f"\n✓ Generated per-minute embeddings table: {df_emb.shape}")
    return df_emb
