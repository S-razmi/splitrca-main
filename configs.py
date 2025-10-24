from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
TEMP_DIR = PROJECT_ROOT / "temp"
DRAIN_STATE_PATH = TEMP_DIR / "drain3_state.json"
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoint"
DATASET_RAW = Path("data") / "RE3-TT"
PROCESSED_DIR = Path("processed_data")
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

LOG_EMBEDDER_BATCH_SIZE = 128
