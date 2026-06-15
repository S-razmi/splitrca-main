"""
SPOT / dSPOT anomaly detection baseline.

Reference implementation: https://github.com/Amossys-team/SPOT
Paper: Siffer, A. et al. "Anomaly Detection in Streams with Extreme Value Theory"
       KDD 2017.

Used in MicroCause / DycauseRCA as the "SPOT" baseline (dSPOT variant).

SPOT uses Extreme Value Theory (EVT) to set a streaming threshold per metric.
Peaks above an initial quantile are fitted to a Generalized Pareto Distribution
(GPD); the tail quantile of that GPD at risk level q becomes the alarm threshold.

dSPOT (dynamic SPOT) extends plain SPOT by subtracting a local drift (moving
average of the last `depth` observations) before applying the EVT test, making
the threshold adaptive to slow trend shifts.

Each column is monitored independently.  The earliest alarm across all columns
is returned as the detected anomaly time.
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import genpareto


# ── Core SPOT detector (univariate, streaming) ─────────────────────────────────

class _SPOT:
    """
    Plain SPOT detector for a single univariate stream.

    Hyperparameters
    ---------------
    q : float
        Risk level — target probability of a false alarm per step.
        Smaller → higher threshold → fewer false positives.
        Paper default: 1e-4.
    n_init : int
        Number of calibration points used to fit the initial GPD.
        Should cover the normal operating period.
        Paper default: 1000; we use 200 for short windows.
    level : float
        Quantile of the calibration data used as the initial peaks threshold t.
        Higher → fewer exceedances for GPD fitting (noisier fit).
        Paper default: 0.98.
    max_excess : int
        Maximum number of exceedances stored for GPD refitting.
        Caps memory and refitting cost.  Default: 200.
    """

    def __init__(
        self,
        q: float = 1e-4,
        n_init: int = 200,
        # level: 0.90 gives ~10% of calibration points as exceedances for GPD.
        # The original paper uses 0.98 with n_init=1000; lower is needed here
        # because our calibration windows are typically ~300 points.
        level: float = 0.90,
        max_excess: int = 200,
    ):
        self.q = q
        self.n_init = n_init
        self.level = level
        self.max_excess = max_excess

        self._t = None          # initial peaks threshold
        self._z = None          # EVT alarm threshold
        self._gamma = 0.0       # GPD shape
        self._sigma = 1.0       # GPD scale
        self._Nt = 0            # number of exceedances seen
        self._n = 0             # total observations seen after calibration
        self._excesses = []

    # ── EVT threshold ──────────────────────────────────────────────────────────

    def _compute_threshold(self):
        """EVT alarm threshold from GPD parameters."""
        if self._Nt == 0 or self._n == 0:
            return self._t + 6 * self._sigma  # fallback
        r = self.q * self._n / self._Nt
        if abs(self._gamma) < 1e-10:
            # Exponential tail
            return self._t - self._sigma * np.log(r)
        return self._t + (self._sigma / self._gamma) * (r ** (-self._gamma) - 1)

    # ── GPD fitting ────────────────────────────────────────────────────────────

    def _fit_gpd(self, excesses: np.ndarray):
        """Fit GPD shape (gamma) and scale (sigma) via scipy MLE."""
        if len(excesses) < 2:
            return
        if len(excesses) < 5:
            # Too few exceedances for reliable MLE; use exponential-tail fallback
            # (gamma=0, sigma = mean of exceedances — exact MLE for Exp distribution)
            self._gamma = 0.0
            self._sigma = max(float(np.mean(excesses)), 1e-6)
            return
        try:
            # genpareto.fit: (shape c, loc, scale); fix loc=0 for peaks-over-threshold
            c, _loc, sigma = genpareto.fit(excesses, floc=0)
            # Stability guard: GPD is valid for gamma > -1
            if c > -1 and sigma > 0:
                self._gamma = float(c)
                self._sigma = float(sigma)
            else:
                # Fallback to exponential tail
                self._gamma = 0.0
                self._sigma = max(float(np.mean(excesses)), 1e-6)
        except Exception:
            self._gamma = 0.0
            self._sigma = max(float(np.mean(excesses)), 1e-6)

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit(self, calibration: np.ndarray) -> "_SPOT":
        """
        Calibrate on `calibration` data (should be anomaly-free).

        Sets the initial threshold t and fits GPD to exceedances.
        """
        calibration = np.asarray(calibration, dtype=float)
        self._t = float(np.quantile(calibration, self.level))

        excesses = calibration[calibration > self._t] - self._t
        self._fit_gpd(excesses)
        self._Nt = len(excesses)
        self._n = len(calibration)
        self._excesses = list(excesses[-self.max_excess:])
        self._z = self._compute_threshold()
        return self

    def step(self, x: float) -> bool:
        """
        Process one new observation.

        Returns True if x triggers an alarm (anomaly detected).
        """
        self._n += 1
        alarm = x > self._z

        if x > self._t:
            excess = x - self._t
            self._Nt += 1
            self._excesses.append(excess)
            if len(self._excesses) > self.max_excess:
                self._excesses.pop(0)
            # Refit GPD every 50 exceedances to keep threshold current
            if self._Nt % 50 == 0:
                self._fit_gpd(np.array(self._excesses))
                self._z = self._compute_threshold()

        return alarm


class _dSPOT(_SPOT):
    """
    Dynamic SPOT — subtracts a local drift before applying the EVT test.

    The drift is estimated as the mean of the last `depth` observations,
    which makes the detector robust to slow non-stationarities.

    Additional hyperparameter
    -------------------------
    depth : int
        Window length for the moving-average drift estimate.
        Larger → smoother drift, slower adaptation.
        Paper default: 10.
    """

    def __init__(self, depth: int = 10, **kwargs):
        super().__init__(**kwargs)
        # depth: sliding window size for local drift subtraction.
        self.depth = depth
        self._window: list = []

    def fit(self, calibration: np.ndarray) -> "_dSPOT":
        # Seed the window with the last `depth` calibration values
        self._window = list(calibration[-self.depth:])
        # Apply drift-subtraction before calibrating the base SPOT
        drift = float(np.mean(self._window)) if self._window else 0.0
        super().fit(calibration - drift)
        return self

    def step(self, x: float) -> bool:
        drift = float(np.mean(self._window)) if self._window else 0.0
        self._window.append(x)
        if len(self._window) > self.depth:
            self._window.pop(0)
        return super().step(x - drift)


# ── Public API: supervised global calibration ─────────────────────────────────

def fit_calibration(normal_dfs: list, level: float = 0.90) -> dict:
    """Fit per-column mean/std and EVT parameters on training normals.

    Call this ONCE using training cases where inject_time is known and legitimate.
    Pass the returned dict as `calibration=` to detect() for val/test cases so
    normalization stats and EVT params are never recomputed using ground-truth info.

    Stores per-column statistics so val/test cases with a subset of columns still
    work correctly — only columns present in the current case are used.

    Parameters
    ----------
    normal_dfs : list of pd.DataFrame
        Each DataFrame is the normal-period slice of one training case
        (rows before inject_time), without the "time" column.
    level : float
        Quantile of calibration data used as the initial POT threshold (t).

    Returns
    -------
    dict with keys "col_stats" (mean/std), "col_params" (EVT), "metric_cols".
    """
    if not normal_dfs:
        return {}

    all_cols = sorted(set().union(*(set(df.columns) for df in normal_dfs)))

    col_stats  = {}
    col_params = {}
    for col in all_cols:
        raw_vals = np.concatenate([
            df[col].values.astype(float) for df in normal_dfs if col in df.columns
        ])
        mean = float(raw_vals.mean())
        std  = float(raw_vals.std())
        if std <= 0:
            std = 1.0
        col_stats[col] = {"mean": mean, "std": std}

        # Fit EVT in standardized space
        vals = (raw_vals - mean) / std
        t = float(np.quantile(vals, level))
        excesses = vals[vals > t] - t
        tmp = _SPOT(level=level)
        tmp._fit_gpd(excesses)
        col_params[col] = {
            "t":     t,
            "gamma": float(tmp._gamma),
            "sigma": float(tmp._sigma),
            "n":     len(vals),
            "Nt":    len(excesses),
        }

    return {"col_stats": col_stats, "col_params": col_params, "metric_cols": all_cols}


# ── Public detect() function ───────────────────────────────────────────────────

def detect(
    data: pd.DataFrame,
    inject_time: float = None,
    # ── Hyperparameters ──────────────────────────────────────────────────────
    # q: risk level (target false-alarm rate per step per column).
    #    Typical range: 1e-5 – 1e-3.  Paper default: 1e-4.
    q: float = 1e-4,
    # n_init: calibration window length (number of initial normal points).
    #   If inject_time is provided, uses all available normal-period points.
    #   Otherwise uses first n_init rows of data.
    n_init: int = 200,
    # level: quantile of calibration data for the initial POT threshold.
    #   Higher → fewer exceedances for GPD (needs large n_init).
    #   0.90 gives ~10% of cal points as exceedances, reliable with ~100+ cal points.
    #   Paper default: 0.98 (designed for n_init=1000).
    level: float = 0.90,
    # depth: drift window for dSPOT (set to 0 to disable drift correction).
    #   10 steps ≈ 20 s at 2 s/step.
    depth: int = 10,
    # max_excess: max stored exceedances for GPD refits.
    max_excess: int = 200,
    # ─────────────────────────────────────────────────────────────────────────
    calibration: dict = None,
    **kwargs,
) -> dict:
    """
    Apply dSPOT independently to each metric column.

    Calibration uses the normal period (rows with time < inject_time if given,
    else the first `n_init` rows).  Detection streams through the remaining rows.

    Returns
    -------
    dict with keys:
        ad_detected, ad_detected_time, ad_detected_steps
    """
    time_col = data["time"].values if "time" in data.columns else np.arange(len(data))
    metric_cols = [c for c in data.columns if c != "time"]

    first_flag_step = None

    if calibration:
        # Supervised global path: per-column mean/std + EVT params from training data.
        # Standardize the window with global stats, then split at midpoint — no inject_time.
        col_stats  = calibration.get("col_stats", {})
        col_params = calibration.get("col_params", {})
        cal_cols = [c for c in metric_cols if c in col_stats and c in col_params]
        if not cal_cols:
            return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

        cal_end = max(10, len(data) // 2)

        for col in cal_cols:
            raw_series = data[col].values.astype(float)
            mean = col_stats[col]["mean"]
            std  = col_stats[col]["std"]
            series_norm = (raw_series - mean) / std

            params = col_params[col]
            stream = series_norm[cal_end:]
            if len(stream) == 0:
                continue

            # Build dSPOT with globally-fitted EVT params; seed drift from cal window.
            detector = _dSPOT(depth=depth, q=q, n_init=n_init, level=level, max_excess=max_excess)
            cal_series = series_norm[:cal_end]
            detector._window = list(cal_series[-min(depth, len(cal_series)):])
            detector._t     = float(params["t"])
            detector._gamma = float(params["gamma"])
            detector._sigma = float(params["sigma"])
            detector._Nt    = int(params["Nt"])
            detector._n     = int(params["n"])
            detector._z     = detector._compute_threshold()

            for offset, x in enumerate(stream):
                idx = cal_end + offset
                try:
                    alarm = detector.step(float(x))
                except Exception:
                    alarm = False
                if alarm:
                    if first_flag_step is None or idx < first_flag_step:
                        first_flag_step = idx
                    break

    else:
        # Unsupervised / semi-supervised path: each case calibrates independently.
        if inject_time is not None:
            cal_end = int(np.sum(data["time"].values < inject_time))
        else:
            cal_end = min(n_init, len(data) // 2)

        if cal_end < 10:
            cal_end = min(n_init, len(data) // 2)

        for col in metric_cols:
            series = data[col].values.astype(float)
            cal_data = series[:cal_end]
            stream_data = series[cal_end:]

            if len(cal_data) < 5 or len(stream_data) == 0:
                continue

            detector = _dSPOT(depth=depth, q=q, n_init=n_init, level=level, max_excess=max_excess)
            try:
                detector.fit(cal_data)
            except Exception:
                continue

            for offset, x in enumerate(stream_data):
                idx = cal_end + offset
                try:
                    alarm = detector.step(x)
                except Exception:
                    alarm = False
                if alarm:
                    if first_flag_step is None or idx < first_flag_step:
                        first_flag_step = idx
                    break

    if first_flag_step is None:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    return {
        "ad_detected": True,
        "ad_detected_time": float(time_col[first_flag_step]),
        "ad_detected_steps": int(first_flag_step),
    }
