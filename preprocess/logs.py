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
import re


class StatelessNormalizer:
    """
    Stateless, regex-based normalizer with abstract service tags.
    Preserves discriminative tokens (HTTP codes, log levels) and
    masks volatile fields (timestamps, UUIDs, IPs, JSON numbers, etc.).
    """

    def __init__(self, system_id: int):
        # Shared lexical masks
        self.patterns = [
            (r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?", "<TIME>"),
            (r"\b\d{2}:\d{2}(:\d{2})?\b", "<TIME>"),
            (r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>"),
            (r"ip-\d+-\d+-\d+-\d+(?:\.[A-Za-z0-9\.\-]+)?", "<HOST>"),
            (r"\b[0-9a-fA-F]{8,}\b", "<HEX>"),
            (r"https?://[^\s]+", "<URL>"),
            (r"(/[\w\.-]+)+", "<PATH>"),
        ]
        self.compiled = [(re.compile(p), r) for p, r in self.patterns]

        # System-specific service list → abstract tags
        if system_id == 2:  # SockShop
            services = ["front-end", "user", "catalogue", "payment"]
        elif system_id == 3:  # TrainTicket
            services = [
                "ts-auth-service",
                "ts-travel2-service",
                "ts-basic-service",
                "ts-route-service",
                "ts-ui-dashboard",
            ]
        elif system_id == 1:  # Online Boutique
            services = [
                "frontend",
                "cartservice",
                "currencyservice",
                "productcatalogservice",
            ]
        else:
            raise ValueError("system_id must be 1, 2, or 3")

        self.service_map = {
            name: f"<SERVICE_{chr(65+i)}>" for i, name in enumerate(services)
        }

        # Famous HTTP codes to keep
        self.http_codes = r"(200|201|202|204|301|302|304|400|401|403|404|408|409|429|500|501|502|503|504)"

    # ---------------------------------------------------------------
    def _mask_services(self, text: str) -> str:
        for name, tag in self.service_map.items():
            text = re.sub(rf"\b{re.escape(name)}\b", tag, text, flags=re.IGNORECASE)
        return text

    def normalize(self, text: str) -> str:
        text = text.lower()

        # 1️⃣ protect discriminative tokens (HTTP + log levels)
        famous_codes = r"\b(200|201|202|204|301|302|304|400|401|403|404|408|409|429|500|501|502|503|504)\b"
        text = re.sub(famous_codes, r"keep\1", text)
        text = re.sub(
            r"\b(info|error|warn|warning|debug|critical|fatal|trace)\b",
            r"log\1",
            text,
        )

        # 2️⃣ generic masking (time, URL, IP, path, etc.)
        for pat, repl in self.compiled:
            text = pat.sub(repl, text)

        # 3️⃣ abstract service tags
        text = self._mask_services(text)

        # 4️⃣ quoted numeric strings → <NUM>
        text = re.sub(r'"\s*-?\d+(?:\.\d+)?\s*"', '"<NUM>"', text)

        # 5️⃣ durations and other numbers
        text = re.sub(r"\b\d+(\.\d+)?(?=\s*ms\b)", "<NUM>", text)
        text = re.sub(r"\b\d+\b", "<NUM>", text)

        # 6️⃣ clean punctuation but keep tags
        text = re.sub(r"(?!<[^>]+>)[^a-zA-Z0-9<> ]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        # 7️⃣ restore readable HTTP codes & log levels
        text = re.sub(r"\bkeep(\d{3})\b", r"\1", text)
        text = re.sub(r"\blog([a-z]+)\b", r"\1", text)

        return text

    def normalize_list(self, texts: list[str]) -> list[str]:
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
def prep_logs(
    log_df: pd.DataFrame,
    system_id: str,
    datetime_col: str = "datetime",
    msg_col: str = "message",
    batch_size: int = 32,
) -> pd.DataFrame:
    """
    Normalize + BERT-encode logs → minute-level vectors.
    Args:
        log_df: DataFrame with at least [datetime_col, msg_col]
        system_id: {1,2,3} selects service tag mapping
    """
    df = log_df.copy()
    df[msg_col] = df[msg_col].astype(str)
    df["minute"] = pd.to_datetime(df[datetime_col]).dt.floor("min")

    # --- normalize ---
    system_ids = {"SS": 2, "OB": 1, "TT": 3}
    normalizer = StatelessNormalizer(system_ids[system_id])
    print("Normalizing messages...")
    df["message_norm"] = normalizer.normalize_list(df[msg_col].tolist())

    # --- group ---
    print("Grouping logs by minute...")
    grouped = df.groupby("minute")["message_norm"].apply(list)

    # --- embed ---
    embedder = BatchedLogEmbedder(batch_size=batch_size)
    print(f"Encoding {len(grouped)} minute(s) ...")
    records = []
    for minute, msgs in tqdm(grouped.items(), desc="Minute embeddings"):
        vec = embedder.aggregate_minute(msgs)
        rec = {"minute": minute, **{f"emb_{i}": v for i, v in enumerate(vec)}}
        records.append(rec)

    emb_df = pd.DataFrame(records).set_index("minute").sort_index()
    print(f"Generated per-minute embeddings: {emb_df.shape}")
    return emb_df
