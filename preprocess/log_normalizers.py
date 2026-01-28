import re


CURRENCY_CODES = [
    "USD","EUR","JPY","GBP","CHF","CNY","INR","KRW","AUD","CAD","NZD",
    "SGD","HKD","SEK","NOK","DKK","PLN","CZK","HUF","MXN","BRL","ZAR","RUB","TRY",
]

REPLACEMENTS_OB = [
    (re.compile(r'(HTTP/\d\.\d"?)\s+(\d{3})\b'), r'\1 [HTTP_\2]'),
    (re.compile(r'\b(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+(\S+)\s+(\d{3})\b'), r'\1 \2 [HTTP_\3]'),
    (re.compile(r'\bresult=(\d+)\b'), r'result=[RESULT_\1]'),
    (re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'), '[EMAIL]'),
    (re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b'), '[IP]'),
    (re.compile(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b'), '[UUID]'),
    (re.compile(r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?'), '[TIMESTAMP]'),
    (re.compile(r'\b\d{1,2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}\s[+-]\d{4}'), '[TIMESTAMP]'),
    (re.compile(r'\b[0-9a-fA-F]{24}\b'), '[ID]'),
    (re.compile(r'\b[A-Z0-9]{10}\b'), '[ID]'),
    (re.compile(r'\b[a-zA-Z0-9+/=_-]{16,}\b'), '[ID]'),
    (re.compile(r'\b[a-fA-F0-9]{12,}\b'), '[ID]'),
    (re.compile(r'\b([a-zA-Z_-]+)([a-fA-F0-9]{8,})\b'), '[ID]'),
]

CURRENCY_PATTERN = re.compile(
    r'''
    (?:
        \b[A-Z]{3}\s*\d+(?:\.\d+)? |
        [\$€£¥₹₩₽]\s*\d+(?:\.\d+)? |
        \d+(?:\.\d+)?\s*[A-Z]{3}\b |
        \d+(?:\.\d+)?\s*[\$€£¥₹₩₽]
    )
    ''',
    re.VERBOSE,
)

CURRENCY_CODE_PATTERN = re.compile(r'\b(' + '|'.join(CURRENCY_CODES) + r')\b')

FINAL_REPLACEMENTS = [
    (re.compile(r'\b\d+(?:\.\d+)?\s*(?:ns|µs|us|ms|s)\b'), '[DURATION]'),
    (re.compile(r'\b\d+\.\d+(?:ms|s|m)?\b'), '[NUM]'),
    (re.compile(r'\b([A-Z]+)(\d+)\b'), r'\1<NUM>'),
    (re.compile(r'\b\d+\b'), '[NUM]'),
    (re.compile(r'(context_words=)\[[^\]]*\]'), '[CONTEXT]'),
    (re.compile(r'\s+'), ' '),
]

def ss_ob_normalizer(text):
    if not isinstance(text, str):
        return str(text)

    for pat, repl in REPLACEMENTS_OB:
        text = pat.sub(repl, text)

    text = CURRENCY_PATTERN.sub('[CURRENCY]', text)
    text = CURRENCY_CODE_PATTERN.sub('[SYM]', text)

    for pat, repl in FINAL_REPLACEMENTS:
        text = pat.sub(repl, text)

    return text.strip()

REPLACEMENTS_TT = [
    (re.compile(r'(HTTP/\d\.\d"?)\s+(\d{3})\b'), r'\1 [HTTP_\2]'),
    (re.compile(r'\b(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+(\S+)\s+(\d{3})\b'), r'\1 \2 [HTTP_\3]'),
    (re.compile(r'\bresult=(\d+)\b'), r'result=[RESULT_\1]'),
    (re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'), '[EMAIL]'),
    (re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b'), '[IP]'),
    (re.compile(r'\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b'), '[UUID]'),
    (re.compile(r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?'), '[TIMESTAMP]'),
    (re.compile(r'\b\d{1,2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}\s[+-]\d{4}'), '[TIMESTAMP]'),
    (re.compile(r'\b[0-9a-fA-F]{24}\b'), '[ID]'),
    (re.compile(r'\b(?=[A-Z0-9]{10,}\b)(?=.*\d)(?=.*[A-Z])[A-Z0-9]+\b'), '[ID]'),
    (re.compile(r'\b(?=[a-zA-Z0-9+/=_-]{16,}\b)(?=.*[a-zA-Z])(?=.*\d)[a-zA-Z0-9+/=_-]+\b'), '[ID]'),
    (re.compile(r'\b(?=[a-fA-F0-9]{16,}\b)(?=.*\d)[a-fA-F0-9]+\b'), '[ID]'),
    (re.compile(r'\b([a-zA-Z_-]{2,})([a-fA-F0-9]{8,})\b'), r'\1[ID]'),
    (re.compile(r'\b\d+(?:\.\d+)?\s*(?:ns|µs|us|ms|s)\b'), '[DURATION]'),
    (re.compile(r'\b\d+\.\d+(?:ms|s|m)?\b'), '[NUM]'),
    (re.compile(r'\b([A-Z]+)(\d+)\b'), r'\1<NUM>'),
    (re.compile(r'([!?.,])\1{1,}'), r'\1'),
    (re.compile(r'\b\d+\b'), '[NUM]'),
    (re.compile(r'(Mac OS X )\d+(?:[_\.]\d+)+'), r'\1<OS_VER>'),
    (re.compile(r'(context_words=)\[[^\]]*\]'), '[CONTEXT]'),
    (re.compile(r'\s+'), ' '),
]

def tt_normalizer(text):
    if not isinstance(text, str):
        return str(text)

    for pattern, repl in REPLACEMENTS_TT:
        text = pattern.sub(repl, text)

    return text.strip()


# ------------------------------------------------------------
# 1. Stateless Normalizer (Vectorized where possible)
# ------------------------------------------------------------


class StatelessNormalizer:
    """
    Stateless, regex-based normalizer with abstract service tags.
    Preserves discriminative tokens (HTTP codes, log levels) and
    masks volatile fields (timestamps, UUIDs, IPs, JSON numbers, etc.).
    """

    def __init__(self, system_id: str):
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
        if system_id == "SS":  # SockShop
            services = ["front-end", "user", "catalogue", "payment"]
        elif system_id == "TT":  # TrainTicket
            services = [
                "ts-auth-service",
                "ts-travel2-service",
                "ts-basic-service",
                "ts-route-service",
                "ts-ui-dashboard",
            ]
        elif system_id == "OB":  # Online Boutique
            services = [
                "frontend",
                "cartservice",
                "currencyservice",
                "productcatalogservice",
            ]
        else:
            raise ValueError("system_id must be 'SS', 'OB' or 'TT'")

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
