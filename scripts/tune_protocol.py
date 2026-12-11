"""
tune_protocol.py – Stage 3 of the tuning: the values of the scoped agent protocol, on the tuning slice.
This stage uses the root-cause labels of the slice.

--step grid  full grid over agent_alpha x rca_window x agent_baseline_quantile, selected by the oracle Avg@5
             (rca_avg5: every incident window starts at the true fault time, so the detection delay plays no part).
--step lead  rca_pre_trigger_sec with the values of the grid step, selected by the end-to-end Avg@5 (trig_avg5:
             the agents start at their own alarms; only here the lead acts).

All candidates are scored on the forecasters that stage 1 saved and with the k of stage 2.
--index i   evaluates candidate i of the step on the test runs of the three inner folds (one process per fold).
--select    takes the candidate with the highest score (mean over the folds); a tie goes to the first candidate
            in grid order. After the lead step it also writes <tuning_dir>/best_params.json with the values of
            all stages.

The grids are in steps of the config's input_freq and cover RCABench (5 s steps, 45 fault steps).

    python scripts/tune_protocol.py --config configs/rcabench.yaml --tuning_dir outputs/tuning_x --step grid --index 0
    python scripts/tune_protocol.py --config configs/rcabench.yaml --tuning_dir outputs/tuning_x --step grid --select
    python scripts/tune_protocol.py --count grid      # number of candidates of a step
"""

import itertools
import json
import sys

ALPHA = [0.4, 0.6, 0.8]  # agent_alpha: share of a settled score passed on along slow links
WINDOW_STEPS = [6, 12, 24, 36, 45]  # rca_window: length of the incident window
BASELINE_Q = [0.5, 0.9, 0.95, 0.99]  # agent_baseline_quantile: quantile of a link's latency before the window
LEAD_SEC = [0, 15, 30, 60]  # rca_pre_trigger_sec: the incident window starts this long before the alarm

SCORE = {"grid": "rca_avg5", "lead": "trig_avg5"}  # what selects the candidate of a step
EARLIER = ["model", "detection", "grid", "lead"]  # the stage folders, in the order they are chosen


def candidates(step):
    if step == "grid":
        return [{"agent_alpha": alpha, "rca_window": window, "agent_baseline_quantile": q}
                for alpha, window, q in itertools.product(ALPHA, WINDOW_STEPS, BASELINE_Q)]
    if step == "lead":
        return [{"rca_pre_trigger_sec": lead} for lead in LEAD_SEC]
    raise ValueError(f"step must be 'grid' or 'lead', got {step!r}")


if __name__ == "__main__":
    if "--count" in sys.argv:
        print(len(candidates(sys.argv[sys.argv.index("--count") + 1])))
        sys.exit()
    from tune_common import apply_best, evaluate_saved, on_folds, parse_args, read_candidates, write_best, write_candidate

    args, own = parse_args({"--step": dict(type=str, required=True, choices=["grid", "lead"])})
    if args.agent_protocol != "scoped":
        raise ValueError(f"tune_protocol.py tunes the scoped protocol, got agent_protocol={args.agent_protocol!r}")
    stage_dir = own.tuning_dir / own.step
    for stage in EARLIER[: EARLIER.index(own.step)]:
        apply_best(args, own.tuning_dir, stage)
    all_candidates = candidates(own.step)

    if own.select:
        table = read_candidates(stage_dir, all_candidates)
        score = SCORE[own.step]
        if table[score].isna().any():
            raise ValueError(f"{score} is undefined for a candidate (no fault detected in a fold):\n{table}")
        write_best(stage_dir, table, all_candidates[int(table.loc[table[score].idxmax(), "index"])])
        if own.step == "lead":
            best = {}
            for stage in EARLIER:
                best.update(json.loads((own.tuning_dir / stage / "best_params.json").read_text()))
            (own.tuning_dir / "best_params.json").write_text(json.dumps(best, indent=2))
            print("\nTuned values, as config lines:")
            print("\n".join(f"{key}: {value}" for key, value in best.items()))
    else:
        settings = all_candidates[own.index]
        for key, value in settings.items():
            setattr(args, key, value)
        write_candidate(stage_dir, own.index, settings, on_folds(evaluate_saved, args, own.tuning_dir))
