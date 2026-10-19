"""Simple forecaster baselines (LSTM replaced by a fixed rule), on raw telemetry.

Same CLI / configs as main.py plus --forecaster (and --ewma_alpha / --ar_lags
for ewma / ar), e.g. from the repo root:
    python -m baselines.forecast.run --forecaster ar --ar_lags 5 --config configs/re2-tt.yaml

Results go to <outbase>/forecast_baselines/<forecaster>/<data_group>/...
"""

import argparse
import os
import sys

from main import parse_args, prepare_output_root, repeat_splitrca
from baselines.forecast.client import FORECASTERS
from baselines.forecast.setup import setup_forecast

if __name__ == "__main__":
    # These flags are not config keys: take them off argv before main.parse_args().
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--forecaster", required=True, choices=FORECASTERS)
    pre.add_argument("--ewma_alpha", type=float)
    pre.add_argument("--ar_lags", type=int)
    pre.add_argument("--no_ad_warmup", action="store_true",
                     help="detection score without subtracting the run's warm-up mean")
    fc_args, rest = pre.parse_known_args()
    if fc_args.forecaster == "ewma" and fc_args.ewma_alpha is None:
        raise ValueError("--forecaster ewma needs --ewma_alpha")
    if fc_args.forecaster == "ar" and fc_args.ar_lags is None:
        raise ValueError("--forecaster ar needs --ar_lags")
    sys.argv = [sys.argv[0]] + rest

    args = parse_args()
    args.forecaster = fc_args.forecaster
    args.ewma_alpha = fc_args.ewma_alpha
    args.ar_lags = fc_args.ar_lags
    args.ad_warmup_reference = not fc_args.no_ad_warmup
    # The baselines run on the raw telemetry, not the normalized input of the LSTM.
    args.normalization = "none"
    print(f"=== Forecast baseline {args.forecaster} on raw telemetry (normalization=none) ===")
    name = args.forecaster if args.ad_warmup_reference else f"{args.forecaster}_no_ad_warmup"
    args.outbase = os.path.join(args.outbase, "forecast_baselines", name)
    prepare_output_root(args)
    repeat_splitrca(args, setup_fn=setup_forecast)
