from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
TEMP_DIR = PROJECT_ROOT / "temp"
DRAIN_STATE = TEMP_DIR / "drain3_state.json"
DATA_PATH = PROJECT_ROOT / "data"