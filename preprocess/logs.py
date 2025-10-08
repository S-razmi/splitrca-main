import pandas as pd
from configs import DRAIN_STATE
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence


def log_parser(log_file: pd.DataFrame):
    # ---------- Step 1: Init Drain ----------
    persistence = FilePersistence(DRAIN_STATE)
    template_miner = TemplateMiner(persistence)

    # ---------- Step 2: Load RCAEval log_file ----------
    # log_file["minute"] = log_file["time"].dt.floor("T")

    log_file["message"] = log_file["message"].astype(str)

    # ---------- Step 3: Parse log_file into templates ----------
    def parse_log(message):
        result = template_miner.add_log_message(message)
        return result["cluster_id"]

    log_file["tpl_id"] = log_file["message"].apply(parse_log)
    return log_file


def prep_logs(log_file: pd.DataFrame):
    log_file = log_parser(log_file=log_file)
    log_file["minute"] = log_file["datetime"].dt.floor("min")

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
