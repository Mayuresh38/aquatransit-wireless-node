"""
AquaTransit-ML: Phase 4 - Simple Baselines & Shared Evaluation Engine
Implements:
  1. Persistence forecaster (+6h, +12h, +24h)
  2. Linear trend extrapolation forecaster (+6h, +12h, +24h)
  3. Server CRI baseline (exact 10-sample formula reused from dashboard/backend/server.py)
  4. Rule-based fault detector (flatline, out-of-range, single-sensor jump)
Also provides shared chronological window-validity and event-level scoring helpers
so Phases 5-8 evaluate every method on the exact same held-out test hours and events.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # Allow headless server deployments without matplotlib installed
    matplotlib = None
    plt = None

from wqi import wqi_batch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = PROJECT_ROOT / "data" / "simulated"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"

HORIZONS = (6, 12, 24)
SENSORS = ("ph", "tds", "turb")
LOOKBACK_VALID_H = 48  # Reserve 48h history so all models evaluate on identical timestamps


# Exact replica of calculate_predictive_ml_risk() from dashboard/backend/server.py (10-sample window).
def compute_server_cri_series(df: pd.DataFrame) -> np.ndarray:
    """
    Compute the server's Contamination Risk Index (CRI) sequentially per contiguous segment:
      rolling window length = 10 samples (t-9 .. t)
      delta_tds  = tds[t]  - tds[t-k]
      delta_turb = turb[t] - turb[t-k]
      delta_ph   = |ph[t]  - ph[t-k]|
      cri = clip(0.8*wqi + 0.15*max(0, delta_tds) + 8.0*max(0, delta_turb) + 10.0*delta_ph, 0, 100)
    """
    cri_out = np.zeros(len(df), dtype=float)
    for _, seg in df.groupby(["station_id", "segment_id"], sort=False):
        idxs = seg.index.to_numpy()
        wqi_arr = seg["wqi"].to_numpy(dtype=float)
        tds_arr = seg["tds"].to_numpy(dtype=float)
        turb_arr = seg["turb"].to_numpy(dtype=float)
        ph_arr = seg["ph"].to_numpy(dtype=float)

        buf_tds, buf_turb, buf_ph = [], [], []
        for k, row_idx in enumerate(idxs):
            buf_tds.append(tds_arr[k])
            buf_turb.append(turb_arr[k])
            buf_ph.append(ph_arr[k])
            if len(buf_tds) > 10:
                buf_tds.pop(0)
                buf_turb.pop(0)
                buf_ph.pop(0)

            d_tds = (buf_tds[-1] - buf_tds[0]) if len(buf_tds) > 1 else 0.0
            d_turb = (buf_turb[-1] - buf_turb[0]) if len(buf_turb) > 1 else 0.0
            d_ph = abs(buf_ph[-1] - buf_ph[0]) if len(buf_ph) > 1 else 0.0

            val = (wqi_arr[k] * 0.8) + (max(0.0, d_tds) * 0.15) + (max(0.0, d_turb) * 8.0) + (d_ph * 10.0)
            cri_out[row_idx] = min(100.0, max(0.0, val))
    return cri_out


# Build boolean mask of rows where [t - (lookback-1) .. t + max_horizon] lies in one segment & split.
def build_valid_eval_mask(
    df: pd.DataFrame,
    lookback_h: int = LOOKBACK_VALID_H,
    max_horizon: int = 24,
) -> np.ndarray:
    """Return boolean mask of indices safe for both lookback features and +24h future targets."""
    valid = np.zeros(len(df), dtype=bool)
    for _, seg in df.groupby(["station_id", "segment_id", "split"], sort=False):
        idxs = seg.index.to_numpy()
        if len(idxs) >= (lookback_h + max_horizon):
            valid[idxs[lookback_h - 1: len(idxs) - max_horizon]] = True
    return valid


# Persistence baseline: future sensor values equal the current observed values.
def persistence_forecast(df: pd.DataFrame, horizons: tuple[int, ...] = HORIZONS) -> dict[int, dict[str, np.ndarray]]:
    """Predict y_hat(t + h) = y(t) for pH, TDS, turbidity, then compute WQI from forecasts."""
    preds = {}
    ph_now = df["ph"].to_numpy(dtype=float)
    tds_now = df["tds"].to_numpy(dtype=float)
    turb_now = df["turb"].to_numpy(dtype=float)
    wqi_now = wqi_batch(ph_now, tds_now, turb_now)
    for h in horizons:
        preds[h] = {
            "ph": ph_now.copy(),
            "tds": tds_now.copy(),
            "turb": turb_now.copy(),
            "wqi": wqi_now.copy(),
        }
    return preds


# Linear trend extrapolation baseline over the last window_h hours inside each contiguous segment.
def linear_trend_forecast(
    df: pd.DataFrame,
    window_h: int = 6,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[int, dict[str, np.ndarray]]:
    """Fit ordinary least-squares slope over last window_h hours and extrapolate linearly to +h."""
    n = len(df)
    preds = {
        h: {
            "ph": np.full(n, np.nan),
            "tds": np.full(n, np.nan),
            "turb": np.full(n, np.nan),
            "wqi": np.full(n, np.nan),
        }
        for h in horizons
    }

    x = np.arange(window_h, dtype=float)
    x_centered = x - x.mean()
    denom = float(np.sum(x_centered ** 2))

    # Vectorized OLS slope weights for sliding dot product: slope = sum(w * y) / denom
    for _, seg in df.groupby(["station_id", "segment_id"], sort=False):
        idxs = seg.index.to_numpy()
        for sensor, (lo, hi) in [("ph", (0.0, 14.0)), ("tds", (0.0, 5000.0)), ("turb", (0.0, 100.0))]:
            vals = seg[sensor].to_numpy(dtype=float)
            slopes = np.zeros(len(vals), dtype=float)
            if len(vals) >= window_h:
                windows = np.lib.stride_tricks.sliding_window_view(vals, window_h)
                slopes[window_h - 1:] = (windows @ x_centered) / denom
            for h in horizons:
                est = np.clip(vals + slopes * h, lo, hi)
                preds[h][sensor][idxs] = est

    for h in horizons:
        preds[h]["wqi"] = wqi_batch(preds[h]["ph"], preds[h]["tds"], preds[h]["turb"])
    return preds


# Compute per-sensor MAE and RMSE at +6, +12, +24h against true water quality targets.
def compute_forecast_error_metrics(
    df: pd.DataFrame,
    preds: dict[int, dict[str, np.ndarray]],
    valid_mask: np.ndarray,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, float]:
    """Return dictionary of MAE and RMSE for pH, TDS, turbidity, and WQI across horizons."""
    metrics = {}
    valid_idxs = np.where(valid_mask)[0]
    all_wqi_ae = []
    all_ph_ae = []
    all_tds_ae = []
    all_turb_ae = []

    for h in horizons:
        for col, store in [("ph", all_ph_ae), ("tds", all_tds_ae), ("turb", all_turb_ae), ("wqi", all_wqi_ae)]:
            y_true = df[f"{col}_true"].to_numpy(dtype=float)[valid_idxs + h]
            y_pred = preds[h][col][valid_idxs]
            err = y_pred - y_true
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            metrics[f"{col}_mae_{h}h"] = mae
            metrics[f"{col}_rmse_{h}h"] = rmse
            store.append(np.abs(err))

    metrics["ph_mae_avg"] = float(np.mean(np.concatenate(all_ph_ae)))
    metrics["tds_mae_avg"] = float(np.mean(np.concatenate(all_tds_ae)))
    metrics["turb_mae_avg"] = float(np.mean(np.concatenate(all_turb_ae)))
    metrics["wqi_mae_avg"] = float(np.mean(np.concatenate(all_wqi_ae)))
    return metrics


# Evaluate event-level precision, recall, lead time (hours before WQI=50), and false alarms/week.
def evaluate_early_warnings(
    df: pd.DataFrame,
    events_df: pd.DataFrame,
    alert_score: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float = 50.0,
    split_name: str = "test",
    refractory_h: int = 6,
) -> dict[str, float]:
    """
    Score early-warning alerts on hazard events (clogging + contamination):
      - An alert fires at hour t if valid_mask[t] and alert_score[t] >= threshold.
      - TP: hazard event receives >= 1 alert during [start_idx - 1, end_idx - 1].
      - Lead time: hours before first WQI_true >= 50 crossing (t_cross - t_first_alert).
      - FP: distinct alert episodes (coalesced within refractory_h) outside all hazard windows.
    """
    alerts = valid_mask & (alert_score >= threshold)
    haz = events_df[(events_df["split"] == split_name) & (events_df["label"].isin(["clogging", "contamination"]))].copy()

    # Map global row indices onto split-local positions if df is a slice of sim_hourly_all
    if df.index[0] != 0 or not df.index.is_monotonic_increasing:
        raise ValueError("df must have contiguous 0..N-1 RangeIndex matching global event indices.")

    in_hazard_mask = np.zeros(len(df), dtype=bool)
    tp = 0
    lead_times_all = []
    lead_times_clog = []
    early_hits = 0

    for _, ev in haz.iterrows():
        s_idx = int(ev["start_idx"])
        e_idx = int(ev["end_idx"])
        cross_off = int(ev["hours_to_caution50"])
        t_cross = s_idx + (cross_off if cross_off >= 0 else 0)

        w_start = max(0, s_idx - 1)
        w_end = min(len(df), e_idx)
        in_hazard_mask[w_start:w_end] = True

        hits = np.where(alerts[w_start:w_end])[0]
        if len(hits) > 0:
            tp += 1
            first_alert_idx = w_start + int(hits[0])
            lt = float(t_cross - first_alert_idx)
            lead_times_all.append(lt)
            if lt >= 0.0:
                early_hits += 1
            if ev["label"] == "clogging":
                lead_times_clog.append(lt)

    fn = int(len(haz) - tp)

    # Count distinct false-alarm episodes outside hazard intervals (coalesced by refractory_h)
    fp_alerts = np.where(alerts & (~in_hazard_mask))[0]
    fp_episodes = 0
    last_fp = -10**9
    for idx in fp_alerts:
        if (idx - last_fp) > refractory_h:
            fp_episodes += 1
            last_fp = int(idx)

    n_eval_hours = int(valid_mask.sum())
    weeks = max(1e-6, n_eval_hours / 168.0)

    precision = float(tp / (tp + fp_episodes)) if (tp + fp_episodes) > 0 else 0.0
    recall = float(tp / len(haz)) if len(haz) > 0 else 0.0
    mean_lead = float(np.mean(lead_times_all)) if lead_times_all else 0.0
    clog_lead = float(np.mean(lead_times_clog)) if lead_times_clog else 0.0

    return {
        "n_hazard_events": int(len(haz)),
        "tp": int(tp),
        "fn": fn,
        "fp_episodes": int(fp_episodes),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "lead_time_h": round(mean_lead, 2),
        "clogging_lead_h": round(clog_lead, 2),
        "early_warning_pct": round(100.0 * early_hits / max(1, len(haz)), 1),
        "false_alarms_per_week": round(fp_episodes / weeks, 2),
    }


# Rule-based baseline fault detector: flatline, out-of-range, and single-sensor jump/shift.
def rule_based_fault_detector(df: pd.DataFrame) -> np.ndarray:
    """
    Classify each hour into 'normal', 'sensor_fault', or 'hazard' (clogging/contamination)
    using SCADA rules derived from training normal bounds:
      1. Flatline: 8-hour rolling std < 1e-4 on any sensor channel -> sensor_fault.
      2. Out-of-range: sensor outside plausible physical operating bounds -> 1 sensor = sensor_fault, >=2 = hazard.
      3. Jump/Shift: 1h step or 6h rolling delta exceeding train 99.9%/max normal threshold -> 1 sensor = sensor_fault, >=2 = hazard.
    """
    n = len(df)
    preds = np.full(n, "normal", dtype=object)

    # Physical bounds & train-derived jump/6h-change thresholds
    phys_bounds = {"ph": (4.5, 9.8), "tds": (0.0, 2200.0), "turb": (0.0, 20.0), "temp": (-1.0, 40.0)}
    jump_1h_thr = {"ph": 0.45, "tds": 340.0, "turb": 1.50, "temp": 2.80}
    shift_6h_thr = {"ph": 0.65, "tds": 360.0, "turb": 1.80, "temp": 4.00}

    for _, seg in df.groupby(["station_id", "segment_id"], sort=False):
        idxs = seg.index.to_numpy()
        flat_flags = np.zeros(len(idxs), dtype=bool)
        oor_counts = np.zeros(len(idxs), dtype=int)
        jump_counts = np.zeros(len(idxs), dtype=int)

        for col in ("ph", "tds", "turb", "temp"):
            s = seg[col]
            rstd = s.rolling(8, min_periods=8).std().fillna(1.0).to_numpy()
            flat_flags |= (rstd < 1e-4)

            lo, hi = phys_bounds[col]
            v = s.to_numpy(dtype=float)
            oor = (v < lo) | (v > hi)
            oor_counts += oor.astype(int)

            d1 = s.diff().abs().fillna(0.0).to_numpy()
            # Max step or 6h net change within recent 3 hours to catch slightly staggered multi-sensor shifts
            raw_jump = (d1 > jump_1h_thr[col]) | (s.diff(6).abs().fillna(0.0).to_numpy() > shift_6h_thr[col])
            recent_jump = pd.Series(raw_jump).rolling(3, min_periods=1).max().to_numpy().astype(bool)
            jump_counts += recent_jump.astype(int)

        seg_pred = np.full(len(idxs), "normal", dtype=object)
        total_anom = np.maximum(oor_counts, jump_counts)
        seg_pred[flat_flags | (total_anom == 1)] = "sensor_fault"
        seg_pred[total_anom >= 2] = "hazard"
        preds[idxs] = seg_pred

    return preds


# Score 3-class fault vs hazard detection and track dangerous contamination->fault errors.
def evaluate_fault_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    eval_mask: np.ndarray,
) -> dict:
    """Compute per-class Precision/Recall/F1, confusion matrix, and contamination->fault miss rate."""
    raw_lbl = df["label"].to_numpy()
    y_true = np.where(np.isin(raw_lbl, ["clogging", "contamination"]), "hazard", raw_lbl)

    yt = y_true[eval_mask]
    yp = y_pred[eval_mask]
    raw_sub = raw_lbl[eval_mask]

    classes = ["normal", "sensor_fault", "hazard"]
    p, r, f1, sup = precision_recall_fscore_support(yt, yp, labels=classes, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=classes)

    contam_mask = raw_sub == "contamination"
    contam_as_fault = int(np.sum(yp[contam_mask] == "sensor_fault"))
    contam_total = int(np.sum(contam_mask))

    return {
        "classes": classes,
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": sup,
        "confusion_matrix": cm,
        "contam_as_fault_count": contam_as_fault,
        "contam_total": contam_total,
        "contam_as_fault_pct": round(100.0 * contam_as_fault / max(1, contam_total), 2),
    }


# Plot visual comparison of Phase 4 forecasting baselines and rule-based confusion matrix.
def plot_phase4_summary(fc_df: pd.DataFrame, cm: np.ndarray, classes: list[str], out_path: Path) -> None:
    """Create a 3-panel Phase 4 figure: WQI MAE, Early-Warning Lead Time vs FA/week, and Rule Confusion Matrix."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Precision vs Recall for warning baselines
    methods = fc_df["Method"].tolist()
    x = np.arange(len(methods))
    w = 0.35
    axes[0].bar(x - w / 2, fc_df["Precision"], width=w, label="Precision", color="#38bdf8")
    axes[0].bar(x + w / 2, fc_df["Recall"], width=w, label="Recall", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Early-Warning Precision & Recall (Test)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Lead Time vs False Alarms/Week
    axes[1].bar(x - w / 2, fc_df["Lead time (h)"], width=w, label="Mean Lead Time (h)", color="#6366f1")
    axes[1].bar(x + w / 2, fc_df["False alarms/wk"], width=w, label="False Alarms / Week", color="#ef4444")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    axes[1].set_title("Lead Time (h) vs. False Alarms/Week")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Rule-based Fault Detector Confusion Matrix (row-normalized %)
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
    im = axes[2].imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    axes[2].set_xticks(range(len(classes)))
    axes[2].set_yticks(range(len(classes)))
    axes[2].set_xticklabels(classes, fontsize=8.5)
    axes[2].set_yticklabels(classes, fontsize=8.5)
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")
    axes[2].set_title("Rule Fault Detector (% Row Norm)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            txt_col = "white" if cm_norm[i, j] > 55 else "#0f172a"
            axes[2].text(j, i, f"{cm_norm[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center", color=txt_col, fontsize=8)

    fig.suptitle("Phase 4 (Simulation Only): Baselines on Held-Out Test Split", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# Run all Phase 4 baselines on the held-out test set and save evaluation tables and plots.
def run_phase4() -> None:
    """Evaluate Persistence, Linear Trend, Server CRI, and Rule-Based Fault Detector on test."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SIM_DIR / "sim_hourly_all.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    events_df = pd.read_csv(SIM_DIR / "sim_events_catalog.csv")

    test_valid = build_valid_eval_mask(df) & (df["split"].to_numpy() == "test")

    # 1. Forecasting + Early-Warning Baselines
    pers_preds = persistence_forecast(df)
    lin6_preds = linear_trend_forecast(df, window_h=6)
    lin12_preds = linear_trend_forecast(df, window_h=12)
    cri_scores = compute_server_cri_series(df)

    rows = []
    for name, preds_obj in [
        ("Persistence", pers_preds),
        ("Linear Trend (6h)", lin6_preds),
        ("Linear Trend (12h)", lin12_preds),
    ]:
        err = compute_forecast_error_metrics(df, preds_obj, test_valid)
        max_wqi_pred = np.maximum.reduce([preds_obj[h]["wqi"] for h in HORIZONS])
        ew = evaluate_early_warnings(df, events_df, max_wqi_pred, test_valid, threshold=50.0, split_name="test")
        rows.append({
            "Method": name,
            "pH MAE": round(err["ph_mae_avg"], 4),
            "TDS MAE": round(err["tds_mae_avg"], 2),
            "Turb MAE": round(err["turb_mae_avg"], 4),
            "WQI MAE": round(err["wqi_mae_avg"], 2),
            "WQI RMSE (12h)": round(err["wqi_rmse_12h"], 2),
            "Precision": ew["precision"],
            "Recall": ew["recall"],
            "Lead time (h)": ew["lead_time_h"],
            "Clog Lead (h)": ew["clogging_lead_h"],
            "False alarms/wk": ew["false_alarms_per_week"],
        })

    # Server CRI evaluated at MODERATE (>=35) and CRITICAL (>=65)
    for label, thr in [("Server CRI (>=35 Mod)", 35.0), ("Server CRI (>=65 Crit)", 65.0)]:
        ew = evaluate_early_warnings(df, events_df, cri_scores, test_valid, threshold=thr, split_name="test")
        rows.append({
            "Method": label,
            "pH MAE": np.nan,
            "TDS MAE": np.nan,
            "Turb MAE": np.nan,
            "WQI MAE": np.nan,
            "WQI RMSE (12h)": np.nan,
            "Precision": ew["precision"],
            "Recall": ew["recall"],
            "Lead time (h)": ew["lead_time_h"],
            "Clog Lead (h)": ew["clogging_lead_h"],
            "False alarms/wk": ew["false_alarms_per_week"],
        })

    fc_df = pd.DataFrame(rows)
    fc_csv = TABLE_DIR / "phase4_forecast_baselines.csv"
    fc_df.to_csv(fc_csv, index=False)

    # 2. Rule-Based Fault Detector Baseline
    rule_preds = rule_based_fault_detector(df)
    fault_res = evaluate_fault_predictions(df, rule_preds, test_valid)
    fault_rows = []
    for i, cls in enumerate(fault_res["classes"]):
        fault_rows.append({
            "Class": cls,
            "Precision": round(float(fault_res["precision"][i]), 4),
            "Recall": round(float(fault_res["recall"][i]), 4),
            "F1": round(float(fault_res["f1"][i]), 4),
            "Support (hours)": int(fault_res["support"][i]),
        })
    fault_df = pd.DataFrame(fault_rows)
    fault_csv = TABLE_DIR / "phase4_fault_rule_baseline.csv"
    fault_df.to_csv(fault_csv, index=False)

    plot_path = FIG_DIR / "phase4_baselines_summary.png"
    plot_phase4_summary(fc_df, fault_res["confusion_matrix"], fault_res["classes"], plot_path)

    print("=== Phase 4 Forecasting & Warning Baselines (Held-Out Test, Simulation Only) ===")
    print(fc_df.to_string(index=False))
    print("\n=== Phase 4 Rule-Based Fault Detector (Held-Out Test, Simulation Only) ===")
    print(fault_df.to_string(index=False))
    print(f"Confusion Matrix (rows=true, cols=pred {fault_res['classes']}):")
    print(fault_res["confusion_matrix"])
    print(f"DANGEROUS MISS (Real contamination labeled as sensor_fault): "
          f"{fault_res['contam_as_fault_count']} / {fault_res['contam_total']} "
          f"({fault_res['contam_as_fault_pct']}%)")
    print(f"\nSaved tables -> {fc_csv}, {fault_csv}")
    print(f"Saved plot   -> {plot_path}")


if __name__ == "__main__":
    run_phase4()
