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

    # ---------- Step 2: Prepare logs ----------
    log_file = log_file.copy()
    log_file["message"] = log_file["message"].astype(str)

    initial_templates = len(template_miner.drain.clusters)
    created, matched = 0, 0
    tpl_ids = []

    # ---------- Step 3: Parse logs ----------
    for msg in log_file["message"]:
        result = template_miner.add_log_message(msg)
        tpl_ids.append(result["cluster_id"])

        if result["change_type"] == "cluster_created":
            created += 1
        else:
            matched += 1

    log_file["tpl_id"] = tpl_ids

    # ---------- Step 4: Print summary ----------
    final_templates = len(template_miner.drain.clusters)
    new_templates = final_templates - initial_templates

    print("\n=== Drain Summary Statistics ===")
    print(f"Total log lines processed:  {len(log_file)}")
    print(f"Existing templates before:  {initial_templates}")
    print(f"New templates added:        {new_templates}")
    print(f"Final total templates:      {final_templates}")
    print(f"Matched existing templates: {matched}")
    print(f"Created new clusters:       {created}")

    # ---------- Step 5: Save state ----------
    if persist:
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
