"""
tune_detection.py – Stage 2 of the tuning: the persistence k, from a false-alarm budget, on the tuning slice.

k is the number of steps in a row above its limit that make a pod or a host signal alarm. With
ad_persistence: fixed it is one value (persist_k) for every pod and host signal. Nothing else of the detection is
searched: the limits are fitted on the fault-free calibration runs as in main.py.

Candidates: the values of K_VALUES. All are scored on the forecasters that stage 1 saved.

--index i   evaluates k = K_VALUES[i] on the test runs of the three inner folds (one process per fold).
--select    takes the smallest k whose false-alarm rate, averaged over the folds, is at most --fa_budget.
            The false-alarm rate is the share of fault-free steps after the warm-up with an alarm, averaged over
            the runs (fa_rate of RCAClient.evaluate). This needs the fault time of a run, not its root cause.

    python scripts/tune_detection.py --config configs/rcabench.yaml --tuning_dir outputs/tuning_x --index 0
    python scripts/tune_detection.py --config configs/rcabench.yaml --tuning_dir outputs/tuning_x --select --fa_budget 0.01
    python scripts/tune_detection.py --count      # number of candidates
"""

import sys

K_VALUES = list(range(1, 11))


def candidates():
    return [{"ad_persistence": "fixed", "persist_k": k} for k in K_VALUES]


if __name__ == "__main__":
    if "--count" in sys.argv:
        print(len(candidates()))
        sys.exit()
    from tune_common import apply_best, evaluate_saved, on_folds, parse_args, read_candidates, write_best, write_candidate

    args, own = parse_args({"--fa_budget": dict(type=float, default=None,
                                               help="--select: largest accepted share of fault-free steps with an alarm")})
    stage_dir = own.tuning_dir / "detection"
    apply_best(args, own.tuning_dir, "model")

    if own.select:
        if own.fa_budget is None or not 0.0 <= own.fa_budget < 1.0:
            raise ValueError(f"--select needs --fa_budget in [0, 1), got {own.fa_budget}")
        table = read_candidates(stage_dir, candidates())
        within = table[table["fa_rate"] <= own.fa_budget]
        if within.empty:
            raise ValueError(f"no k in {K_VALUES} keeps the false-alarm rate at or below {own.fa_budget}:\n"
                             f"{table[['persist_k', 'fa_rate']].to_string(index=False)}")
        write_best(stage_dir, table, {"ad_persistence": "fixed", "persist_k": int(within["persist_k"].min())})
    else:
        settings = candidates()[own.index]
        for key, value in settings.items():
            setattr(args, key, value)
        write_candidate(stage_dir, own.index, settings, on_folds(evaluate_saved, args, own.tuning_dir))
