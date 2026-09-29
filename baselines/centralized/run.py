"""Centralized splitrca baseline.

Same CLI / configs as main.py, e.g. from the repo root:
    python -m baselines.centralized.run --config configs/re2-tt.yaml

Results go to <outbase>/centralized/<data_group>/... so they never mix with
the splitrca runs.
"""

import os

from main import parse_args, prepare_output_root, repeat_splitrca
from baselines.centralized.setup import setup_centralized

if __name__ == "__main__":
    args = parse_args()
    args.outbase = os.path.join(args.outbase, "centralized")
    prepare_output_root(args)
    repeat_splitrca(args, setup_fn=setup_centralized)
