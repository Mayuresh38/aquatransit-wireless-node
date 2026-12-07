"""
AquaTransit-ML: Phase 5 - Causal Feature Engineering & Sequence Window Builder
Builds lag, rolling mean, rolling slope, cross-sensor coordination, EMA,
and cyclical time features without any future leakage or gap crossing.
"""

import numpy as np
import pandas as pd

from wqi import wqi_batch


HORIZONS = (6, 12, 24)
TARGET_SENSORS = ("ph", "tds", "turb")
ALL_SENSORS = ("ph", "tds", "turb", "temp")


# Compute causal Exponential Moving Average matching ESP32 firmware (alpha=0.30).
def compute_ema_series(values: np.ndarray, alpha: float = 0.30) -> np.ndarray:
    """Apply 1D causal EMA smoothing initialized at the first sample."""
    out = np.empty(len(values), dtype=float)
    if len(values) == 0:
        return out
    out[0] = values[0]
    one_m = 1.0 - alpha
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + one_m * out[i - 1]
    return out


# Compute causal rolling ordinary least-squares slope over window_h hours.
def compute_rolling_slope(values: np.ndarray, window_h: int) -> np.ndarray:
    """Return hourly slope over the trailing window_h observations (0 for initial warm-up)."""
    n = len(values)
    slopes = np.zeros(n, dtype=float)
    if n < window_h or window_h < 2:
        return slopes
    x = np.arange(window_h, dtype=float)
    x_c = x - x.mean()
    denom = float(np.sum(x_c ** 2))
    wins = np.lib.stride_tricks.sliding_window_view(values, window_h)
    slopes[window_h - 1:] = (wins @ x_c) / denom
    return slopes


# Compute causal rolling Pearson correlation between two 1D arrays over window_h hours.
def compute_rolling_corr(a: np.ndarray, b: np.ndarray, window_h: int) -> np.ndarray:
    """Return trailing Pearson correlation in [-1, 1] between two sensors (0 if flat)."""
    s_a = pd.Series(a)
    s_b = pd.Series(b)
    corr = s_a.rolling(window_h, min_periods=window_h).corr(s_b)
    return corr.replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-1.0, 1.0).to_numpy(dtype=float)


# Build causal tabular features (lags, rolling stats, slopes, cross-sensor, calendar).
def build_tabular_features(
    df: pd.DataFrame,
    lookback_h: int = 24,
    ema_alpha: float = 0.30,
) -> pd.DataFrame:
    """
    Create tabular features per row using strictly past/current observations within each
    contiguous (station_id, segment_id) block. Works on both full datasets and live buffers.
    """
    work = df.copy()
    if "station_id" not in work.columns:
        work["station_id"] = "NODE"
    if "segment_id" not in work.columns:
        work["segment_id"] = 0

    ts = pd.to_datetime(work["timestamp"], utc=True)
    hour = ts.dt.hour.to_numpy(dtype=float)
    dow = ts.dt.dayofweek.to_numpy(dtype=float)

    lag_steps = [1, 2, 3, 6, 12, 18, 24]
    if lookback_h >= 36:
        lag_steps.append(36)
    if lookback_h >= 48:
        lag_steps.append(48)
    lag_steps = [k for k in lag_steps if k <= lookback_h]

    roll_windows = [6, 12, 24]
    if lookback_h >= 48:
        roll_windows.append(48)

    feat_dict: dict[str, np.ndarray] = {
        "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
    }

    n = len(work)
    # Pre-allocate feature arrays
    col_names = []
    for s in ALL_SENSORS:
        col_names.extend([s, f"{s}_ema"])
        for k in lag_steps:
            col_names.append(f"{s}_lag{k}")
        for d in (1, 3, 6, 12):
            if d <= lookback_h:
                col_names.append(f"{s}_diff{d}")
        for w in roll_windows:
            col_names.extend([f"{s}_mean{w}", f"{s}_std{w}", f"{s}_slope{w}"])
    col_names.extend([
        "turb_tds_corr6", "turb_tds_corr12", "co_rise_turb_tds6",
        "wqi_obs", "wqi_ema",
    ])
    for name in col_names:
        feat_dict[name] = np.zeros(n, dtype=float)

    # Populate segment by segment so rolling windows never bridge gaps or stations
    for _, seg in work.groupby(["station_id", "segment_id"], sort=False):
        idxs = seg.index.to_numpy()
        ema_map = {}

        for s in ALL_SENSORS:
            vals = seg[s].to_numpy(dtype=float)
            ema_v = compute_ema_series(vals, alpha=ema_alpha)
            ema_map[s] = ema_v
            feat_dict[s][idxs] = vals
            feat_dict[f"{s}_ema"][idxs] = ema_v

            ser = pd.Series(vals)
            for k in lag_steps:
                feat_dict[f"{s}_lag{k}"][idxs] = ser.shift(k).bfill().to_numpy(dtype=float)
            for d in (1, 3, 6, 12):
                if d <= lookback_h:
                    feat_dict[f"{s}_diff{d}"][idxs] = ser.diff(d).fillna(0.0).to_numpy(dtype=float)
            for w in roll_windows:
                feat_dict[f"{s}_mean{w}"][idxs] = ser.rolling(w, min_periods=1).mean().to_numpy(dtype=float)
                feat_dict[f"{s}_std{w}"][idxs] = ser.rolling(w, min_periods=1).std().fillna(0.0).to_numpy(dtype=float)
                feat_dict[f"{s}_slope{w}"][idxs] = compute_rolling_slope(vals, w)

        turb_v = seg["turb"].to_numpy(dtype=float)
        tds_v = seg["tds"].to_numpy(dtype=float)
        ph_v = seg["ph"].to_numpy(dtype=float)

        feat_dict["turb_tds_corr6"][idxs] = compute_rolling_corr(turb_v, tds_v, 6)
        feat_dict["turb_tds_corr12"][idxs] = compute_rolling_corr(turb_v, tds_v, 12)
        d_turb6 = pd.Series(turb_v).diff(6).fillna(0.0).to_numpy(dtype=float)
        d_tds6 = pd.Series(tds_v).diff(6).fillna(0.0).to_numpy(dtype=float)
        feat_dict["co_rise_turb_tds6"][idxs] = np.maximum(0.0, d_turb6) * np.maximum(0.0, d_tds6 / 100.0)
        feat_dict["wqi_obs"][idxs] = wqi_batch(ph_v, tds_v, turb_v)
        feat_dict["wqi_ema"][idxs] = wqi_batch(ema_map["ph"], ema_map["tds"], ema_map["turb"])

    return pd.DataFrame(feat_dict, index=work.index)


# Build per-timestep causal channel matrix (N, F) for sequence models like GRU.
def build_sequence_channel_matrix(df: pd.DataFrame, ema_alpha: float = 0.30) -> tuple[np.ndarray, list[str]]:
    """Return per-hour causal feature matrix of shape (len(df), 14) and channel names."""
    work = df.copy()
    if "station_id" not in work.columns:
        work["station_id"] = "NODE"
    if "segment_id" not in work.columns:
        work["segment_id"] = 0

    ts = pd.to_datetime(work["timestamp"], utc=True)
    hour = ts.dt.hour.to_numpy(dtype=float)
    dow = ts.dt.dayofweek.to_numpy(dtype=float)

    channels = [
        "ph", "tds", "turb", "temp",
        "ph_ema", "tds_ema", "turb_ema",
        "ph_d1", "tds_d1", "turb_d1",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    ]
    mat = np.zeros((len(work), len(channels)), dtype=np.float32)
    mat[:, 10] = np.sin(2.0 * np.pi * hour / 24.0)
    mat[:, 11] = np.cos(2.0 * np.pi * hour / 24.0)
    mat[:, 12] = np.sin(2.0 * np.pi * dow / 7.0)
    mat[:, 13] = np.cos(2.0 * np.pi * dow / 7.0)

    for _, seg in work.groupby(["station_id", "segment_id"], sort=False):
        idxs = seg.index.to_numpy()
        for c_i, col in enumerate(("ph", "tds", "turb", "temp")):
            vals = seg[col].to_numpy(dtype=float)
            mat[idxs, c_i] = vals
            if c_i < 3:
                mat[idxs, 4 + c_i] = compute_ema_series(vals, alpha=ema_alpha)
                mat[idxs, 7 + c_i] = pd.Series(vals).diff(1).fillna(0.0).to_numpy(dtype=float)

    return mat, channels


# Slice causal sequence windows (N, lookback_h, F) for specified anchor indices.
def extract_sequence_windows(
    channel_mat: np.ndarray,
    anchor_indices: np.ndarray,
    lookback_h: int = 24,
) -> np.ndarray:
    """Extract (len(anchor_indices), lookback_h, F) sequence windows ending at each anchor t."""
    n_seq = len(anchor_indices)
    n_feat = channel_mat.shape[1]
    out = np.empty((n_seq, lookback_h, n_feat), dtype=np.float32)
    for i, t in enumerate(anchor_indices):
        out[i] = channel_mat[t - lookback_h + 1: t + 1]
    return out


# Build target matrix (len(df), 9) for [ph, tds, turb] at +6, +12, +24h from *_true water.
def build_forecast_targets(df: pd.DataFrame, horizons: tuple[int, ...] = HORIZONS) -> tuple[np.ndarray, list[str]]:
    """Return target matrix (N, 3*len(horizons)) using *_true ground-truth water quality."""
    cols = []
    arrays = []
    n = len(df)
    for h in horizons:
        for s in TARGET_SENSORS:
            cols.append(f"{s}_true_{h}h")
            arr = np.full(n, np.nan, dtype=np.float32)
            src = df[f"{s}_true"].to_numpy(dtype=np.float32)
            if h < n:
                arr[:-h] = src[h:]
            arrays.append(arr)
    return np.column_stack(arrays), cols


# Convert (N_valid, 9) predictions back into horizon->sensor dict matching baselines evaluator.
def predictions_to_horizon_dict(
    y_pred_2d: np.ndarray,
    valid_mask: np.ndarray,
    total_len: int,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[int, dict[str, np.ndarray]]:
    """Reconstruct full-length prediction dictionary and derive WQI via firmware wqi_batch()."""
    valid_idxs = np.where(valid_mask)[0]
    preds = {}
    col_ptr = 0
    bounds = {"ph": (0.0, 14.0), "tds": (0.0, 5000.0), "turb": (0.0, 100.0)}

    for h in horizons:
        preds[h] = {}
        for s in TARGET_SENSORS:
            arr = np.full(total_len, np.nan, dtype=float)
            lo, hi = bounds[s]
            arr[valid_idxs] = np.clip(y_pred_2d[:, col_ptr], lo, hi)
            preds[h][s] = arr
            col_ptr += 1

        # Compute WQI strictly from forecasted pH, TDS, and turbidity (never directly)
        wqi_arr = np.full(total_len, np.nan, dtype=float)
        wqi_arr[valid_idxs] = wqi_batch(
            preds[h]["ph"][valid_idxs],
            preds[h]["tds"][valid_idxs],
            preds[h]["turb"][valid_idxs],
        )
        preds[h]["wqi"] = wqi_arr
    return preds
