"""
AquaTransit-ML: Phase 9 (Step 2) - Lightweight Model Inference Service
Loads the winning simulation-trained artifacts with joblib:
  - models/xgb_forecaster_tuned.joblib (+6h, +12h, +24h multi-sensor forecast)
  - models/fault_rf.joblib (4-class fault vs. contamination detector)
Exposes:
  - predict_forecast(recent_readings)
  - detect_fault(recent_readings)
  - analyze_node_readings(recent_readings)
Fails gracefully and returns "forecast unavailable" if dependencies, saved models,
or sufficient history are missing, keeping server.py's standard-library core isolated.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import warnings

# Ensure ML helper modules remain importable from bundled ml/ or aquatransit-ml/src
ML_SRC_DIR = Path(__file__).resolve().parent
ML_ROOT_DIR = ML_SRC_DIR.parent
_BUNDLED_MODELS = ML_SRC_DIR / "models"
DEFAULT_MODEL_DIR = (
    Path(os.environ["AQUATRANSIT_MODEL_DIR"])
    if os.environ.get("AQUATRANSIT_MODEL_DIR")
    else (_BUNDLED_MODELS if _BUNDLED_MODELS.exists() else (ML_ROOT_DIR / "models"))
)
if str(ML_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SRC_DIR))

try:
    import joblib
    import numpy as np
    import pandas as pd

    from wqi import wqi, status as wqi_status
    from features import HORIZONS, build_tabular_features, predictions_to_horizon_dict
    from fault_detect import (
        build_fault_window_features,
        classify_operational_decision,
        predict_rf_bundle,
    )

    _ML_DEPS_AVAILABLE = True
    _ML_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - graceful degradation path
    joblib = None
    np = None
    pd = None
    _ML_DEPS_AVAILABLE = False
    _ML_IMPORT_ERROR = str(exc)


MIN_READINGS_REQUIRED = 6
RECOMMENDED_HISTORY_HOURS = 36
_MODEL_CACHE: dict[str, object] = {}


# Resolve optional bucket_sec override from explicit argument or AQUATRANSIT_BUCKET_SEC env var.
def _resolve_bucket_seconds(bucket_sec: int | float | None) -> int | None:
    """Return validated integer bucket width in seconds, or None for auto/timelapse mode."""
    if bucket_sec is not None:
        val = int(round(float(bucket_sec)))
        return val if val >= 1 else None
    raw_env = os.environ.get("AQUATRANSIT_BUCKET_SEC", "").strip()
    if not raw_env:
        return None
    try:
        val = int(round(float(raw_env)))
        return val if val >= 1 else None
    except ValueError:
        return None


# Return a standard unavailable response dictionary without raising exceptions.
def _unavailable_payload(reason: str, is_fault_call: bool = False) -> dict:
    """Build a structured graceful fallback payload when forecasting/fault ML cannot run."""
    if is_fault_call:
        return {
            "available": False,
            "simulation_based": True,
            "fault_suspected": False,
            "predicted_event_type": "unavailable",
            "operational_state": "UNAVAILABLE",
            "status_text": "fault detection unavailable",
            "reason": reason,
            "probabilities": {},
        }
    return {
        "available": False,
        "simulation_based": True,
        "message": "forecast unavailable",
        "reason": reason,
        "horizons": {},
        "predicted_wqi": None,
        "predicted_status": "UNAVAILABLE",
        "hours_until_wqi_50": None,
        "early_warning": False,
        "warning_message": "forecast unavailable",
    }


# Load and cache the tuned XGBoost forecaster and Random Forest fault classifier using joblib.
def load_models(model_dir: str | Path | None = None, force_reload: bool = False) -> tuple[dict | None, str]:
    """Load saved joblib bundles once and cache them in memory; return (bundles, error_reason)."""
    if not _ML_DEPS_AVAILABLE:
        return None, f"ML dependencies missing: {_ML_IMPORT_ERROR}"

    target_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    cache_key = str(target_dir.resolve())
    if not force_reload and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key], ""

    xgb_path = target_dir / "xgb_forecaster_tuned.joblib"
    rf_path = target_dir / "fault_rf.joblib"
    missing = [str(p.name) for p in (xgb_path, rf_path) if not p.exists()]
    if missing:
        return None, f"Missing saved model artifact(s) in {target_dir}: {', '.join(missing)}"

    try:
        # Suppress non-fatal XGBoost serialized attribute warnings during inference loading
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xgb_bundle = joblib.load(xgb_path)
            rf_bundle = joblib.load(rf_path)
        # Force single-worker inference so 512MB cloud containers (Render) never spawn worker pools
        rf_model_obj = rf_bundle.get("model") if isinstance(rf_bundle, dict) else None
        if rf_model_obj is not None and hasattr(rf_model_obj, "n_jobs"):
            rf_model_obj.n_jobs = 1
        xgb_models = xgb_bundle.get("models") if isinstance(xgb_bundle, dict) else None
        if isinstance(xgb_models, dict):
            for mdl in xgb_models.values():
                if hasattr(mdl, "set_params"):
                    mdl.set_params(n_jobs=1)
    except Exception as exc:
        return None, f"Failed to load model artifact(s): {exc}"

    bundles = {"xgb": xgb_bundle, "rf": rf_bundle, "model_dir": cache_key}
    _MODEL_CACHE[cache_key] = bundles
    return bundles, ""


# Clear cached models so tests can verify missing-model or reload behavior cleanly.
def clear_model_cache() -> None:
    """Reset the in-process joblib model cache."""
    _MODEL_CACHE.clear()


# Isolate the latest live device session starting at BOOT_SYNC once enough post-boot samples exist.
def _select_active_session(recent_readings: list[dict] | tuple[dict, ...]) -> tuple[list[dict], bool]:
    """Slice from the most recent BOOT_SYNC packet once >= MIN_READINGS_REQUIRED post-boot samples exist."""
    recs = list(recent_readings)
    boot_idxs = [i for i, r in enumerate(recs) if str(r.get("event", "")).upper() == "BOOT_SYNC"]
    if boot_idxs:
        last_boot = boot_idxs[-1]
        post_boot = recs[last_boot:]
        if len(post_boot) >= MIN_READINGS_REQUIRED:
            return post_boot, True
    return recs, False


# Convert a chronological list of telemetry dicts into hourly-equivalent ML frames and cadence metadata.
def _normalize_readings_to_df(
    recent_readings: list[dict] | tuple[dict, ...],
    bucket_sec: int | float | None = None,
) -> tuple["pd.DataFrame", dict]:
    """
    Normalize heterogeneous prototype telemetry dicts (SQLite/REST/Python) into a causal
    DataFrame with columns [timestamp, ph, tds, turb, temp, station_id, segment_id].
    Supports both:
      - Auto / Time-Lapse mode (bucket_sec is None or <= 10): keeps chronological samples
        and labels sub-hourly streams (e.g. Wokwi 10s cadence -> 1h ML step).
      - Explicit Time-Bucket Averaging (bucket_sec > 10, e.g. 30s or 3600s real hardware):
        aggregates high-frequency samples into fixed buckets so 10s noise isn't inflated to 1h slopes.
    Handles hardware ADC fault sentinel readings (ph < 0 or status == 'FAULT') safely.
    """
    if not recent_readings:
        return pd.DataFrame(), {"cadence_mode": "empty", "cadence_note": "", "median_dt_sec": None, "bucket_sec": None, "latest_hw_fault": False}

    active_recs, isolated_session = _select_active_session(recent_readings)
    resolved_bucket = _resolve_bucket_seconds(bucket_sec)
    rows = []
    explicit_timestamps = []
    time_secs = []
    received_ats = []
    latest_hw_fault = False
    last_valid_ph = 7.0

    for idx_r, rec in enumerate(active_recs):
        ph_raw = rec.get("ph", rec.get("pH", 7.0))
        ph_num = float(7.0 if ph_raw is None else ph_raw)
        rec_status = str(rec.get("status", "")).upper()
        is_hw_fault = (ph_num < 0.0) or (rec_status == "FAULT")
        if idx_r == len(active_recs) - 1:
            latest_hw_fault = is_hw_fault
        # Replace negative sentinel (-1.0) with last valid pH for stable numerical features
        ph_safe = last_valid_ph if ph_num < 0.0 else float(max(0.0, min(14.0, ph_num)))
        last_valid_ph = ph_safe

        tds_val = rec.get("tds", 150.0)
        turb_val = rec.get("turb", 0.3)
        temp_val = rec.get("temp", 25.0)
        rows.append({
            "ph": ph_safe,
            "tds": float(max(0.0, 150.0 if tds_val is None else float(tds_val))),
            "turb": float(max(0.0, 0.3 if turb_val is None else float(turb_val))),
            "temp": float(25.0 if temp_val is None else float(temp_val)),
            "station_id": str(rec.get("node", rec.get("station_id", "AQ-NODE"))),
            "segment_id": 0,
        })
        explicit_timestamps.append(rec.get("timestamp"))
        t_raw = rec.get("time_sec", rec.get("time", None))
        time_secs.append(float(t_raw) if t_raw is not None else None)
        received_ats.append(rec.get("received_at"))

    df = pd.DataFrame(rows)

    # Prefer explicit valid timestamps when all rows carry distinct chronological timestamps
    if resolved_bucket is None and all(ts is not None for ts in explicit_timestamps):
        parsed = pd.to_datetime(explicit_timestamps, utc=True, errors="coerce")
        if parsed.notna().all() and (len(parsed) <= 1 or parsed.is_monotonic_increasing):
            df["timestamp"] = parsed
            diffs = pd.Series(parsed).diff().dt.total_seconds().dropna()
            med_dt = float(diffs.median()) if len(diffs) > 0 else 3600.0
            meta = {
                "cadence_mode": "hourly" if med_dt >= 1800.0 else "timelapse",
                "median_dt_sec": round(med_dt, 1),
                "bucket_sec": None,
                "cadence_note": (
                    "Hourly cadence (1 sample = 1h)"
                    if med_dt >= 1800.0
                    else f"Time-lapse mode (~{int(round(max(1.0, med_dt)))}s sample = 1h ML step)"
                ),
                "latest_hw_fault": latest_hw_fault,
                "session_isolated": isolated_session,
            }
            return df, meta

    # Compute raw positive time_sec deltas (fallback to received_at deltas when time_sec resets/repeats)
    raw_dts = []
    parsed_ra = [pd.to_datetime(ra, utc=True, errors="coerce") if ra else pd.NaT for ra in received_ats]
    for i in range(1, len(df)):
        dt_t = None
        if time_secs[i - 1] is not None and time_secs[i] is not None:
            cand_dt = time_secs[i] - time_secs[i - 1]
            if 1.0 <= cand_dt <= 86400.0:
                dt_t = cand_dt
        if dt_t is None and pd.notna(parsed_ra[i - 1]) and pd.notna(parsed_ra[i]):
            cand_ra = (parsed_ra[i] - parsed_ra[i - 1]).total_seconds()
            if 1.0 <= cand_ra <= 86400.0:
                dt_t = cand_ra
        raw_dts.append(dt_t)

    valid_dts = [d for d in raw_dts if d is not None]
    med_dt = float(np.median(valid_dts)) if valid_dts else 3600.0

    # Apply explicit time-bucket averaging when requested AND stream is finer than bucket_sec
    if resolved_bucket is not None and resolved_bucket > 10 and (len(valid_dts) == 0 or med_dt < 0.75 * resolved_bucket):
        elapsed = [0.0] * len(df)
        for i in range(1, len(df)):
            step_s = raw_dts[i - 1] if raw_dts[i - 1] is not None else float(resolved_bucket)
            elapsed[i] = elapsed[i - 1] + step_s
        df["_bucket"] = [int(el // resolved_bucket) for el in elapsed]
        agg = (
            df.groupby("_bucket", sort=True, as_index=False)
            .agg({"ph": "mean", "tds": "mean", "turb": "mean", "temp": "mean", "station_id": "last", "segment_id": "last"})
        )
        df = agg.drop(columns=["_bucket"]).reset_index(drop=True)
        mode_lbl = "hourly_aggregated" if resolved_bucket >= 1800 else "bucketed_timelapse"
        note_lbl = (
            f"True hourly aggregation ({resolved_bucket}s buckets, {len(df)} buckets)"
            if resolved_bucket >= 1800
            else f"Bucketed time-lapse ({resolved_bucket}s avg = 1h ML step, {len(df)} buckets)"
        )
        meta = {
            "cadence_mode": mode_lbl,
            "median_dt_sec": round(med_dt, 1),
            "bucket_sec": resolved_bucket,
            "cadence_note": note_lbl,
            "latest_hw_fault": latest_hw_fault,
            "session_isolated": isolated_session,
        }
    else:
        mode_lbl = "hourly" if med_dt >= 1800.0 else "timelapse"
        note_lbl = (
            "Hourly cadence (1 sample = 1h)"
            if med_dt >= 1800.0
            else f"Wokwi time-lapse (~{int(round(max(1.0, med_dt)))}s sample = 1h ML step; ?bucket_sec=3600 for true 1h avg)"
        )
        meta = {
            "cadence_mode": mode_lbl,
            "median_dt_sec": round(med_dt, 1),
            "bucket_sec": resolved_bucket,
            "cadence_note": note_lbl,
            "latest_hw_fault": latest_hw_fault,
            "session_isolated": isolated_session,
        }

    # Anchor calendar time on the latest received_at (or UTC now), stepping monotonically at 1h per model row
    anchor_end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    for ra in reversed(received_ats):
        if ra:
            cand = pd.to_datetime(ra, utc=True, errors="coerce")
            if pd.notna(cand):
                anchor_end = cand.to_pydatetime()
                break

    n = len(df)
    base_ts = pd.Timestamp(anchor_end)
    df["timestamp"] = [base_ts - pd.Timedelta(seconds=3600.0 * (n - 1 - i)) for i in range(n)]
    return df, meta


# Estimate hours until predicted WQI crosses 50 via piecewise linear interpolation over [0, 6, 12, 24].
def _estimate_hours_until_wqi_50(wqi_now: float, horizon_wqi: dict[int, float]) -> float | None:
    """Return estimated hours until WQI reaches 50.0, or None if not crossed within 24 h."""
    if wqi_now >= 50.0:
        return 0.0

    points = [(0.0, float(wqi_now))]
    for h in HORIZONS:
        if h in horizon_wqi:
            points.append((float(h), float(horizon_wqi[h])))

    for (h_a, y_a), (h_b, y_b) in zip(points[:-1], points[1:]):
        if y_a < 50.0 <= y_b:
            denom = max(y_b - y_a, 1e-6)
            cross = h_a + ((50.0 - y_a) / denom) * (h_b - h_a)
            return round(float(cross), 1)
    return None


# Convert horizon forecast values into a clear human action advisory string.
def _build_forecast_warning_text(
    wqi_now: float,
    hours_to_50: float | None,
    max_pred_wqi: float,
    pred_status: str,
    alert_threshold: float,
    horizons_out: dict,
) -> tuple[bool, str]:
    """Generate an early-warning boolean flag and operator guidance text."""
    if wqi_now >= 75.0 or pred_status == "UNSAFE":
        return True, (
            f"Simulation alert: WQI projected UNSAFE (peak {max_pred_wqi:.1f} within 24h) — "
            "verify water supply and inspect solenoid interlock"
        )
    if hours_to_50 is not None:
        if hours_to_50 <= 0.5:
            return True, "WQI already >= 50 — flush cartridge and inspect upstream supply"
        approx_h = max(1, int(round(hours_to_50)))
        return True, (
            f"Predicted WQI > 50 in about {approx_h} hour"
            f"{'s' if approx_h != 1 else ''}, schedule cartridge flush"
        )
    if max_pred_wqi >= alert_threshold:
        peak_h = max(horizons_out.keys(), key=lambda hk: horizons_out[hk]["wqi"])
        return True, (
            f"Early caution alert: WQI approaching {max_pred_wqi:.1f} at {peak_h}, "
            "monitor turbidity trend"
        )
    return False, f"Simulation forecast: water expected to remain SAFE over next 24h (peak WQI {max_pred_wqi:.1f})"


# Predict +6h, +12h, and +24h sensor values, WQI, status, and hours until WQI crosses 50.
def predict_forecast(
    recent_readings: list[dict],
    model_dir: str | Path | None = None,
    bucket_sec: int | float | None = None,
) -> dict:
    """
    Run XGBoost multi-horizon forecasting (+6h, +12h, +24h) from recent chronological readings.
    Supports optional time-bucket averaging via bucket_sec for high-frequency hardware/Wokwi streams.
    Returns sensor forecasts, predicted WQI & status, estimated hours to WQI >= 50,
    or a graceful 'forecast unavailable' dictionary if dependencies/models/history are absent.
    """
    if not _ML_DEPS_AVAILABLE:
        return _unavailable_payload(f"ML dependencies unavailable: {_ML_IMPORT_ERROR}", is_fault_call=False)

    if not isinstance(recent_readings, (list, tuple)) or len(recent_readings) < MIN_READINGS_REQUIRED:
        n_got = len(recent_readings) if isinstance(recent_readings, (list, tuple)) else 0
        return _unavailable_payload(
            f"Insufficient history ({n_got} readings; need at least {MIN_READINGS_REQUIRED} samples)",
            is_fault_call=False,
        )

    bundles, err = load_models(model_dir=model_dir)
    if bundles is None:
        return _unavailable_payload(err, is_fault_call=False)

    df, cadence_meta = _normalize_readings_to_df(recent_readings, bucket_sec=bucket_sec)
    if df.empty or len(df) < MIN_READINGS_REQUIRED:
        return _unavailable_payload(
            f"Time-bucket history too short ({len(df)}/{MIN_READINGS_REQUIRED} buckets collected; {cadence_meta.get('cadence_note', '')})",
            is_fault_call=False,
        )

    xgb_bundle = bundles["xgb"]
    models = xgb_bundle["models"]
    feature_names = xgb_bundle["feature_names"]
    target_cols = xgb_bundle["target_cols"]
    lookback_h = int(xgb_bundle.get("lookback_h", 36))
    ema_alpha = float(xgb_bundle.get("ema_alpha", 0.16))
    alert_threshold = float(xgb_bundle.get("alert_threshold", 50.0))

    feat_df = build_tabular_features(df, lookback_h=lookback_h, ema_alpha=ema_alpha)
    X_last = feat_df.iloc[[-1]][feature_names].to_numpy(dtype=np.float32)

    pred_row = np.column_stack([models[col].predict(X_last) for col in target_cols])
    valid_mask = np.array([True])
    horizon_dict = predictions_to_horizon_dict(pred_row, valid_mask, total_len=1, horizons=HORIZONS)

    last_row = df.iloc[-1]
    ph_now = float(last_row["ph"])
    tds_now = float(last_row["tds"])
    turb_now = float(last_row["turb"])
    wqi_now = float(wqi(ph_now, tds_now, turb_now))

    horizons_out = {}
    horizon_wqi_num = {}
    for h in HORIZONS:
        ph_h = round(float(horizon_dict[h]["ph"][0]), 3)
        tds_h = round(float(horizon_dict[h]["tds"][0]), 2)
        turb_h = round(float(horizon_dict[h]["turb"][0]), 3)
        wqi_h = round(float(horizon_dict[h]["wqi"][0]), 2)
        st_h = wqi_status(ph_h, tds_h, turb_h)
        horizon_wqi_num[h] = wqi_h
        horizons_out[f"+{h}h"] = {
            "horizon_hours": int(h),
            "ph": ph_h,
            "tds": tds_h,
            "turb": turb_h,
            "wqi": wqi_h,
            "status": st_h,
        }

    # Worst-case predicted status over [+6h, +12h, +24h]
    severity_rank = {"SAFE": 0, "CAUTION": 1, "UNSAFE": 2}
    worst_key = max(horizons_out.keys(), key=lambda hk: (severity_rank.get(horizons_out[hk]["status"], 0), horizons_out[hk]["wqi"]))
    pred_wqi = round(max(horizon_wqi_num.values()), 2)
    pred_status = horizons_out[worst_key]["status"]
    hours_to_50 = _estimate_hours_until_wqi_50(wqi_now, horizon_wqi_num)
    early_warning, warning_text = _build_forecast_warning_text(
        wqi_now=wqi_now,
        hours_to_50=hours_to_50,
        max_pred_wqi=pred_wqi,
        pred_status=pred_status,
        alert_threshold=alert_threshold,
        horizons_out=horizons_out,
    )

    history_count = len(df)
    history_note = ""
    if history_count < lookback_h:
        history_note = f"Warm-up history ({history_count}/{lookback_h}h available; full 36h window improves accuracy)"

    return {
        "available": True,
        "simulation_based": True,
        "model": f"XGBoost (Optuna+Cost, lookback={lookback_h}h, tau={alert_threshold:.1f})",
        "history_hours": int(history_count),
        "history_note": history_note,
        "cadence_mode": cadence_meta.get("cadence_mode", "hourly"),
        "cadence_note": cadence_meta.get("cadence_note", ""),
        "median_dt_sec": cadence_meta.get("median_dt_sec"),
        "bucket_sec": cadence_meta.get("bucket_sec"),
        "current_wqi": round(wqi_now, 2),
        "predicted_wqi": pred_wqi,
        "predicted_status": pred_status,
        "hours_until_wqi_50": hours_to_50,
        "alert_threshold": round(alert_threshold, 1),
        "early_warning": early_warning,
        "warning_message": warning_text,
        "horizons": horizons_out,
    }


# Build an explanatory reason string from the latest causal fault window features.
def _explain_fault_features(pred_event: str, row_feat: "pd.Series", probs: dict[str, float]) -> str:
    """Translate Random Forest class predictions and sensor diagnostics into a clear reason string."""
    sensor_names = {"ph": "pH", "tds": "TDS", "turb": "Turbidity", "temp": "Temperature"}
    z_map = {s: float(row_feat.get(f"{s}_z", 0.0)) for s in ("ph", "tds", "turb", "temp")}
    dom_sensor = max(z_map, key=lambda s: z_map[s])
    dom_label = sensor_names[dom_sensor]

    uniq_val = float(row_feat.get(f"{dom_sensor}_uniq8", 8.0))
    flat_ratio = float(row_feat.get(f"{dom_sensor}_flat_ratio", 1.0))
    # Also inspect quality probes for silent flatline (low std or low unique values)
    flat_sensor = min(
        ("ph", "tds", "turb"),
        key=lambda s: (float(row_feat.get(f"{s}_uniq8", 8.0)), float(row_feat.get(f"{s}_flat_ratio", 1.0))),
    )
    flat_uniq = float(row_feat.get(f"{flat_sensor}_uniq8", 8.0))
    flat_r = float(row_feat.get(f"{flat_sensor}_flat_ratio", 1.0))

    corr12 = float(row_feat.get("turb_tds_corr12", 0.0))
    n_changed = int(round(float(row_feat.get("n_quality_changed", 0.0))))
    dominance = float(row_feat.get("dominance_ratio", 0.0))

    if pred_event == "sensor_fault":
        d1_scales = {"ph": 0.22, "tds": 80.0, "turb": 0.35}
        rstd6_norm = {s: float(row_feat.get(f"{s}_rstd6", 1.0)) / d1_scales[s] for s in ("ph", "tds", "turb")}
        stuck_sensor = min(("ph", "tds", "turb"), key=lambda s: (float(row_feat.get(f"{s}_uniq8", 8.0)), rstd6_norm[s]))
        stuck_uniq = float(row_feat.get(f"{stuck_sensor}_uniq8", 8.0))
        stuck_r6n = rstd6_norm[stuck_sensor]

        if flat_uniq <= 3.0 or flat_r < 0.25 or (max(z_map.values()) < 1.0 and (stuck_uniq <= 5.0 or stuck_r6n < 0.15)):
            return (
                f"Suspected {sensor_names[stuck_sensor]} sensor flatline / low variance "
                f"(unique8={stuck_uniq:.0f}, flat_ratio={float(row_feat.get(f'{stuck_sensor}_flat_ratio', 1.0)):.2f}, "
                f"P(fault)={probs.get('sensor_fault', 0.0):.2f}); manual probe verification needed"
            )
        ad1 = float(row_feat.get(f"{dom_sensor}_abs_d1", 0.0))
        ad6 = float(row_feat.get(f"{dom_sensor}_abs_d6", 0.0))
        pattern = "sudden single-sensor spike" if ad1 >= 0.7 * max(ad6, 1e-6) and z_map[dom_sensor] >= 2.0 else "single-sensor drift"
        return (
            f"Suspected {dom_label} {pattern} (z={z_map[dom_sensor]:.2f}, dominance={dominance:.2f}, "
            f"quality_sensors_changed={n_changed}, P(fault)={probs.get('sensor_fault', 0.0):.2f})"
        )

    if pred_event == "contamination":
        return (
            f"Multi-sensor anomaly confirmed ({n_changed}/3 quality sensors shifted, "
            f"turb-TDS corr12={corr12:.2f}, P(contamination)={probs.get('contamination', 0.0):.2f})"
        )

    if pred_event == "clogging":
        return (
            f"Coordinated turbidity + TDS rise (turb-TDS corr12={corr12:.2f}, "
            f"co_rise6={float(row_feat.get('co_rise_turb_tds6', 0.0)):.2f}, "
            f"P(clogging)={probs.get('clogging', 0.0):.2f})"
        )

    return f"All sensors mutually consistent (max_z={max(z_map.values()):.2f}, P(normal)={probs.get('normal', 0.0):.2f})"


# Detect whether recent telemetry shows normal water, a suspected single-sensor fault, clogging, or contamination.
def detect_fault(
    recent_readings: list[dict],
    model_dir: str | Path | None = None,
    bucket_sec: int | float | None = None,
) -> dict:
    """
    Run the Phase 6 Random Forest fault-vs-contamination detector on recent readings.
    Applies safety-calibrated hazard escalation and explicit SCADA decision rules
    so single-sensor faults NEVER hide real contamination or stay silent.
    """
    if not _ML_DEPS_AVAILABLE:
        return _unavailable_payload(f"ML dependencies unavailable: {_ML_IMPORT_ERROR}", is_fault_call=True)

    if not isinstance(recent_readings, (list, tuple)) or len(recent_readings) < MIN_READINGS_REQUIRED:
        n_got = len(recent_readings) if isinstance(recent_readings, (list, tuple)) else 0
        return _unavailable_payload(
            f"Insufficient history ({n_got} readings; need at least {MIN_READINGS_REQUIRED} samples)",
            is_fault_call=True,
        )

    bundles, err = load_models(model_dir=model_dir)
    if bundles is None:
        return _unavailable_payload(err, is_fault_call=True)

    df, meta = _normalize_readings_to_df(recent_readings, bucket_sec=bucket_sec)
    if df.empty or len(df) < MIN_READINGS_REQUIRED:
        return _unavailable_payload("Time-bucket history too short for fault detection", is_fault_call=True)

    if meta.get("latest_hw_fault"):
        return {
            "available": True,
            "simulation_based": True,
            "model": "Edge Hardware Sentinel + Random Forest",
            "predicted_event_type": "sensor_fault",
            "predicted_group": "sensor_fault",
            "fault_suspected": True,
            "operational_state": "FAULT_CHECK",
            "status_text": "Sensor check in progress, status not verified",
            "alert_technician": True,
            "valve_action": "HOLD_OR_VERIFY",
            "reason": "Edge hardware ADC fault sentinel reported (pH < 0 or rail open/short circuit; status=FAULT)",
            "probabilities": {"sensor_fault": 1.0, "normal": 0.0, "clogging": 0.0, "contamination": 0.0},
        }

    rf_bundle = bundles["rf"]
    feat_df = build_fault_window_features(df)
    last_feat_df = feat_df.iloc[[-1]]

    pred_4_arr, pred_3_arr = predict_rf_bundle(rf_bundle, last_feat_df)
    pred_event = str(pred_4_arr[0])
    pred_3 = str(pred_3_arr[0])

    rf_model = rf_bundle["model"]
    classes = list(rf_bundle["classes"])
    X_last = last_feat_df[rf_bundle["feature_names"]].to_numpy(dtype=np.float32)
    probs_arr = rf_model.predict_proba(X_last)[0]
    probs = {str(c): round(float(p), 4) for c, p in zip(classes, probs_arr)}

    last_row = df.iloc[-1]
    ph_val = float(last_row["ph"])
    tds_val = float(last_row["tds"])
    turb_val = float(last_row["turb"])
    wqi_val = float(wqi(ph_val, tds_val, turb_val))

    decision = classify_operational_decision(pred_event, ph_val, tds_val, turb_val, wqi_val)
    reason = _explain_fault_features(pred_event, last_feat_df.iloc[0], probs)

    return {
        "available": True,
        "simulation_based": True,
        "model": "Random Forest (Fault vs Contamination, 4-class safety-weighted)",
        "predicted_event_type": pred_event,
        "predicted_group": pred_3,
        "fault_suspected": bool(decision["fault_suspected"]),
        "operational_state": str(decision["operational_state"]),
        "status_text": str(decision["status_text"]),
        "alert_technician": bool(decision["alert_technician"]),
        "valve_action": str(decision["valve_action"]),
        "reason": reason,
        "probabilities": probs,
    }


# Run both forecast and fault detection and combine them into the REST API payload for a node.
def analyze_node_readings(
    node_id: str,
    recent_readings: list[dict],
    model_dir: str | Path | None = None,
    bucket_sec: int | float | None = None,
) -> dict:
    """Combine predict_forecast() and detect_fault() into one response for GET /api/v1/forecast."""
    fc = predict_forecast(recent_readings, model_dir=model_dir, bucket_sec=bucket_sec)
    fd = detect_fault(recent_readings, model_dir=model_dir, bucket_sec=bucket_sec)

    if not fc.get("available", False):
        return {
            "node": node_id,
            "available": False,
            "simulation_based": True,
            "message": "forecast unavailable",
            "reason": fc.get("reason", "forecast unavailable"),
            "predicted_wqi": None,
            "predicted_status": "UNAVAILABLE",
            "hours_until_wqi_50": None,
            "horizons": {},
            "fault_suspected": bool(fd.get("fault_suspected", False)),
            "fault_reason": fd.get("reason", ""),
            "fault_event_type": fd.get("predicted_event_type", "unavailable"),
            "operational_state": "UNAVAILABLE",
            "operational_message": "forecast unavailable",
        }

    # Combine operational message: never hide suspected sensor faults silently
    fault_suspected = bool(fd.get("fault_suspected", False))
    if fault_suspected:
        op_state = "FAULT_CHECK"
        op_message = "Sensor check in progress, status not verified"
    elif fd.get("predicted_event_type") == "contamination":
        op_state = "UNSAFE"
        op_message = str(fd.get("status_text", fc["warning_message"]))
    else:
        op_state = fc["predicted_status"]
        op_message = fc["warning_message"]

    return {
        "node": node_id,
        "available": True,
        "simulation_based": True,
        "model": fc["model"],
        "history_hours": fc["history_hours"],
        "history_note": fc["history_note"],
        "cadence_mode": fc.get("cadence_mode", "hourly"),
        "cadence_note": fc.get("cadence_note", ""),
        "median_dt_sec": fc.get("median_dt_sec"),
        "bucket_sec": fc.get("bucket_sec"),
        "current_wqi": fc["current_wqi"],
        "predicted_wqi": fc["predicted_wqi"],
        "predicted_status": fc["predicted_status"],
        "hours_until_wqi_50": fc["hours_until_wqi_50"],
        "alert_threshold": fc["alert_threshold"],
        "early_warning": fc["early_warning"] or fault_suspected,
        "horizons": fc["horizons"],
        "fault_suspected": fault_suspected,
        "fault_event_type": fd.get("predicted_event_type", "normal"),
        "fault_reason": fd.get("reason", ""),
        "fault_probabilities": fd.get("probabilities", {}),
        "alert_technician": bool(fd.get("alert_technician", False) or fc["early_warning"]),
        "operational_state": op_state,
        "operational_message": op_message,
    }


# Smoke test against real held-out simulated events and graceful fallback verification.
def _run_smoke_test() -> None:
    """Verify serve_model on normal water, a held-out clogging event, a sensor fault, and fallback paths."""
    sim_test_path = ML_ROOT_DIR / "data" / "simulated" / "sim_test.csv"
    events_path = ML_ROOT_DIR / "data" / "simulated" / "sim_events_catalog.csv"
    if not sim_test_path.exists() or not events_path.exists():
        print("[SERVE_MODEL] sim_test.csv or sim_events_catalog.csv not found; skipping smoke test.")
        return

    df_te = pd.read_csv(sim_test_path)
    ev_te = pd.read_csv(events_path)
    ev_te = ev_te[ev_te["split"] == "test"]

    clog_ev = ev_te[ev_te["label"] == "clogging"].iloc[0]
    fault_ev = ev_te[ev_te["label"] == "sensor_fault"].iloc[0]

    def _slice_window(ev_row, offset_after_start: int) -> list[dict]:
        st = ev_row["station_id"]
        sub = df_te[df_te["station_id"] == st].reset_index(drop=True)
        matches = sub.index[sub["event_id"] == ev_row["event_id"]].tolist()
        s_idx = matches[0]
        end_idx = max(10, min(len(sub) - 1, s_idx + offset_after_start))
        start_idx = max(0, end_idx - 47)
        recs = []
        for idx, (_, r) in enumerate(sub.iloc[start_idx: end_idx + 1].iterrows()):
            recs.append({
                "node": "AQ-NODE-MUMBAI-01",
                "timestamp": r["timestamp"],
                "time_sec": idx * 3600,
                "ph": float(r["ph"]),
                "tds": float(r["tds"]),
                "turb": float(r["turb"]),
                "temp": float(r["temp"]),
                "wqi": float(r["wqi"]),
            })
        return recs

    normal_buf = _slice_window(clog_ev, -12)
    clog_buf = _slice_window(clog_ev, 8)
    fault_buf = _slice_window(fault_ev, 6)

    res_norm = analyze_node_readings("AQ-NODE-MUMBAI-01", normal_buf)
    res_clog = analyze_node_readings("AQ-NODE-MUMBAI-01", clog_buf)
    res_fault = analyze_node_readings("AQ-NODE-MUMBAI-01", fault_buf)
    res_short = predict_forecast(normal_buf[:3])
    res_missing = predict_forecast(normal_buf, model_dir=ML_ROOT_DIR / "nonexistent_dir")

    print("=== serve_model.py Smoke Test (Simulation-Based) ===")
    print(f"Normal  -> cur_wqi={res_norm['current_wqi']} | pred_wqi={res_norm['predicted_wqi']} | fault={res_norm['fault_suspected']} | msg={res_norm['operational_message']}")
    print(f"Clog+8h -> cur_wqi={res_clog['current_wqi']} | pred_wqi={res_clog['predicted_wqi']} | hrs_to_50={res_clog['hours_until_wqi_50']} | msg={res_clog['operational_message']}")
    print(f"Fault   -> event={res_fault['fault_event_type']} | fault_suspected={res_fault['fault_suspected']} | msg={res_fault['operational_message']}")
    print(f"           reason={res_fault['fault_reason']}")
    print(f"Short   -> available={res_short['available']} | message={res_short['message']}")
    print(f"NoModel -> available={res_missing['available']} | message={res_missing['message']}")


if __name__ == "__main__":
    _run_smoke_test()
