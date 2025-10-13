import pandas as pd
from configs import DRAIN_STATE_PATH
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from drain3.file_persistence import FilePersistence


def parse_logs(
    log_file: pd.DataFrame, state_path: str = DRAIN_STATE_PATH, persist: bool = False
):
    # ---------- Step 1: Init Drain ----------
    persistence = FilePersistence(state_path)
    config = TemplateMinerConfig()
    template_miner = TemplateMiner(persistence, config)

    # ---------- Step 2: Load RCAEval log_file ----------
    # log_file["minute"] = log_file["time"].dt.floor("T")
    log_file = log_file.copy()
    log_file.loc[:, "message"] = log_file["message"].astype(str)

    log_file.loc[:, "tpl_id"] = log_file["message"].apply(
        lambda m: template_miner.add_log_message(m)["cluster_id"]
    )
    if persist:
        # Save intermediate state
        template_miner.save_state(template_miner.drain)
        print(f"✓ Updated Drain state saved to {state_path}")

    return log_file


def prep_logs(log_file: pd.DataFrame):
    log_file = parse_logs(log_file=log_file)

    log_file = log_file.copy()

    log_file.loc[:, "minute"] = log_file["datetime"].dt.floor("min")

    counts = (
        log_file.groupby(["minute", "container_name", "tpl_id"])
        .size()
        .unstack(fill_value=0)
    )

    # Flatten the double index -> time index with prefixed columns
    counts = counts.reset_index().pivot(index="minute", columns="container_name")

    # Flatten MultiIndex columns and prefix with container name
    counts.columns = [f"{col[1]}_{col[0]}" for col in counts.columns]

    # Optional: fill missing values (if some containers missing in some minutes)
    counts = counts.fillna(0).sort_index(axis=1)

    return counts
