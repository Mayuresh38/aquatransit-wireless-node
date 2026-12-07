"""
AquaTransit-ML: Phase 6 - Sensor Fault vs. Real Contamination Detector
Builds trailing window features (per-sensor changes, cross-sensor agreement,
turbidity-TDS correlation, and flatness metrics) with zero future leakage.
Compares:
  1. Rule-based detector (Phase 4 baseline)
  2. Unsupervised Isolation Forest (fit on normal data only) + coordination logic
  3. Supervised Random Forest (4-class event-type classifier)
Reports per-type Precision/Recall/F1, confusion matrices, fault-subtype recall,
and separately tracks the critical safety error: real contamination labeled as sensor_fault.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import StandardScaler
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # Allow headless server deployments without matplotlib installed
    matplotlib = None
    plt = None

from baselines import (
    build_valid_eval_mask,
    evaluate_fault_predictions,
    rule_based_fault_detector,
)
from features import compute_rolling_corr


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = PROJECT_ROOT / "data" / "simulated"
MODEL_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"

SEEDS = (42, 101, 202)
SENSORS = ("ph", "tds", "turb", "temp")

# Normal 1h/6h variation scales derived from train normal quantiles (no test peeking)
NORMAL_SCALES = {
    "ph": {"d1": 0.22, "d6": 0.35, "dev24": 0.35},
    "tds": {"d1": 80.0, "d6": 150.0, "dev24": 180.0},
    "turb": {"d1": 0.35, "d6": 0.60, "dev24": 0.65},
    "temp": {"d1": 0.90, "d6": 2.00, "dev24": 2.50},
}


# Compute trailing fault-detection window features within each contiguous segment.
def build_fault_window_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract strictly causal window features per row without crossing gaps or stations:
      - Change per sensor (1h, 3h, 6h, 12h diffs + deviation from trailing 24h median)
      - Flatness metrics (6h/12h rolling std, ratio vs 48h std, unique count over 8h)
      - Cross-sensor agreement (number of sensors shifted together, dominance ratio)
      - Turbidity-TDS correlation (6h, 12h, 24h) and co-rise product
    """
    work = df.copy()
    if "station_id" not in work.columns:
        work["station_id"] = "NODE"
    if "segment_id" not in work.columns:
        work["segment_id"] = 0

    n = len(work)
    feat_cols = {}
    for s in SENSORS:
        for nm in (
            f"{s}_val", f"{s}_abs_d1", f"{s}_abs_d3", f"{s}_abs_d6", f"{s}_abs_d12",
            f"{s}_dev24", f"{s}_z", f"{s}_rstd6", f"{s}_rstd12", f"{s}_flat_ratio", f"{s}_uniq8",
        ):
            feat_cols[nm] = np.zeros(n, dtype=np.float32)

    for nm in (
        "n_sensors_changed_1x", "n_sensors_changed_2x", "n_quality_changed",
        "max_sensor_z", "sum_sensor_z", "dominance_ratio",
        "turb_tds_corr6", "turb_tds_corr12", "turb_tds_corr24",
        "co_rise_turb_tds6", "co_rise_turb_tds12",
        "min_flat_ratio", "min_rstd12_norm",
    ):
        feat_cols[nm] = np.zeros(n, dtype=np.float32)

    for _, seg in work.groupby(["station_id", "segment_id"], sort=False):
        idxs = seg.index.to_numpy()
        z_list = []
        flat_ratios = []
        rstd12_norms = []

        for s in SENSORS:
            vals = seg[s].to_numpy(dtype=float)
            ser = pd.Series(vals)
            feat_cols[f"{s}_val"][idxs] = vals

            ad1 = ser.diff(1).abs().fillna(0.0).to_numpy()
            ad3 = ser.diff(3).abs().fillna(0.0).to_numpy()
            ad6 = ser.diff(6).abs().fillna(0.0).to_numpy()
            ad12 = ser.diff(12).abs().fillna(0.0).to_numpy()
            med24 = ser.rolling(24, min_periods=1).median().to_numpy()
            dev24 = np.abs(vals - med24)

            sc = NORMAL_SCALES[s]
            z_val = np.maximum.reduce([ad1 / sc["d1"], ad6 / sc["d6"], dev24 / sc["dev24"]])
            z_list.append(z_val)

            rstd6 = ser.rolling(6, min_periods=1).std().fillna(0.0).to_numpy()
            rstd12 = ser.rolling(12, min_periods=1).std().fillna(0.0).to_numpy()
            rstd48 = ser.rolling(48, min_periods=6).std().fillna(rstd12.mean() + 1e-4).to_numpy()
            flat_r = rstd12 / (rstd48 + 1e-4)
            flat_ratios.append(flat_r)
            rstd12_norms.append(rstd12 / sc["d6"])

            # Count unique quantized levels in trailing 8h window (stuck probes have 1 or noisy jitter)
            uniq8 = ser.round(4).rolling(8, min_periods=1).apply(lambda x: len(np.unique(x)), raw=True).to_numpy()

            feat_cols[f"{s}_abs_d1"][idxs] = ad1
            feat_cols[f"{s}_abs_d3"][idxs] = ad3
            feat_cols[f"{s}_abs_d6"][idxs] = ad6
            feat_cols[f"{s}_abs_d12"][idxs] = ad12
            feat_cols[f"{s}_dev24"][idxs] = dev24
            feat_cols[f"{s}_z"][idxs] = z_val
            feat_cols[f"{s}_rstd6"][idxs] = rstd6
            feat_cols[f"{s}_rstd12"][idxs] = rstd12
            feat_cols[f"{s}_flat_ratio"][idxs] = flat_r
            feat_cols[f"{s}_uniq8"][idxs] = uniq8

        z_mat = np.column_stack(z_list)  # (len_seg, 4)
        z_qual = z_mat[:, :3]            # (ph, tds, turb)
        max_z = np.max(z_mat, axis=1)
        sum_z = np.sum(z_mat, axis=1)

        feat_cols["n_sensors_changed_1x"][idxs] = np.sum(z_mat > 1.0, axis=1)
        feat_cols["n_sensors_changed_2x"][idxs] = np.sum(z_mat > 2.0, axis=1)
        feat_cols["n_quality_changed"][idxs] = np.sum(z_qual > 1.0, axis=1)
        feat_cols["max_sensor_z"][idxs] = max_z
        feat_cols["sum_sensor_z"][idxs] = sum_z
        feat_cols["dominance_ratio"][idxs] = max_z / (sum_z + 1e-5)

        turb_v = seg["turb"].to_numpy(dtype=float)
        tds_v = seg["tds"].to_numpy(dtype=float)
        feat_cols["turb_tds_corr6"][idxs] = compute_rolling_corr(turb_v, tds_v, 6)
        feat_cols["turb_tds_corr12"][idxs] = compute_rolling_corr(turb_v, tds_v, 12)
        feat_cols["turb_tds_corr24"][idxs] = compute_rolling_corr(turb_v, tds_v, 24)

        dturb6 = pd.Series(turb_v).diff(6).fillna(0.0).to_numpy()
        dtds6 = pd.Series(tds_v).diff(6).fillna(0.0).to_numpy()
        dturb12 = pd.Series(turb_v).diff(12).fillna(0.0).to_numpy()
        dtds12 = pd.Series(tds_v).diff(12).fillna(0.0).to_numpy()
        feat_cols["co_rise_turb_tds6"][idxs] = np.maximum(0.0, dturb6) * np.maximum(0.0, dtds6 / 100.0)
        feat_cols["co_rise_turb_tds12"][idxs] = np.maximum(0.0, dturb12) * np.maximum(0.0, dtds12 / 100.0)

        feat_cols["min_flat_ratio"][idxs] = np.min(np.column_stack(flat_ratios), axis=1)
        feat_cols["min_rstd12_norm"][idxs] = np.min(np.column_stack(rstd12_norms), axis=1)

    return pd.DataFrame(feat_cols, index=work.index)


# Apply explicit operational decision logic (never hiding suspected faults silently).
def classify_operational_decision(
    pred_event_type: str,
    ph_val: float,
    tds_val: float,
    turb_val: float,
    wqi_val: float,
) -> dict:
    """
    Convert predicted event type into clear AquaTransit SCADA operational state:
      - normal         -> SAFE / CAUTION based on WQI (status verified)
      - sensor_fault   -> 'Sensor check in progress, status not verified' + alert technician
      - clogging       -> CAUTION/UNSAFE hazard warning, schedule cartridge flush
      - contamination  -> UNSAFE real contamination confirmed by multiple sensors
    """
    if pred_event_type == "sensor_fault":
        return {
            "operational_state": "FAULT_CHECK",
            "status_text": "Sensor check in progress, status not verified",
            "fault_suspected": True,
            "alert_technician": True,
            "valve_action": "HOLD_OR_VERIFY",
        }
    if pred_event_type == "contamination":
        return {
            "operational_state": "UNSAFE",
            "status_text": "Real contamination suspected (multiple sensors agree) — UNSAFE",
            "fault_suspected": False,
            "alert_technician": True,
            "valve_action": "INTERLOCK",
        }
    if pred_event_type == "clogging":
        is_unsafe = (wqi_val >= 75.0 or ph_val < 6.5 or ph_val > 8.5 or turb_val > 5.0 or tds_val > 2000.0)
        return {
            "operational_state": "UNSAFE" if is_unsafe else "CAUTION",
            "status_text": "Filter clogging trend detected — schedule cartridge flush",
            "fault_suspected": False,
            "alert_technician": True,
            "valve_action": "INTERLOCK" if is_unsafe else "MONITOR",
        }
    return {
        "operational_state": "SAFE",
        "status_text": "Normal operation (sensors verified)",
        "fault_suspected": False,
        "alert_technician": False,
        "valve_action": "OPEN",
    }


# Train unsupervised Isolation Forest on normal-only training rows and predict 3-class labels.
def train_and_predict_isolation_forest(
    feat_df: pd.DataFrame,
    df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    seed: int = 42,
) -> tuple[dict, np.ndarray]:
    """
    Fit StandardScaler + IsolationForest strictly on normal training hours,
    tune the anomaly threshold on validation, and separate sensor_fault vs hazard
    using multi-sensor agreement (n_quality_changed >= 2 or strong co-rise).
    """
    X_all = feat_df.to_numpy(dtype=np.float32)
    normal_train_mask = train_mask & (df["label"].to_numpy() == "normal")

    scaler = StandardScaler().fit(X_all[normal_train_mask])
    X_scaled = scaler.transform(X_all)

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        max_samples=4096,
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(X_scaled[normal_train_mask])

    # Higher anomaly score_samples = more normal; invert so larger score = more anomalous
    anom_score = -iso.score_samples(X_scaled)

    # Tune anomaly cutoff on validation to maximize macro F1 across 3 operational classes
    val_scores = anom_score[val_mask]
    y_val_raw = df["label"].to_numpy()[val_mask]
    y_val_3 = np.where(np.isin(y_val_raw, ["clogging", "contamination"]), "hazard", y_val_raw)

    n_qual_all = feat_df["n_quality_changed"].to_numpy()
    co_rise_all = feat_df["co_rise_turb_tds6"].to_numpy()
    corr_all = feat_df["turb_tds_corr12"].to_numpy()
    multi_sensor_flag = (n_qual_all >= 2) | ((co_rise_all > 0.35) & (corr_all > 0.45))

    best_thr = float(np.quantile(anom_score[normal_train_mask], 0.95))
    best_macro_f1 = -1.0
    for q in np.linspace(0.90, 0.99, 10):
        thr = float(np.quantile(anom_score[normal_train_mask], q))
        is_anom = val_scores >= thr
        pred_v = np.full(len(val_scores), "normal", dtype=object)
        pred_v[is_anom & (~multi_sensor_flag[val_mask])] = "sensor_fault"
        pred_v[is_anom & multi_sensor_flag[val_mask]] = "hazard"
        _, _, f1s, _ = precision_recall_fscore_support(
            y_val_3, pred_v, labels=["normal", "sensor_fault", "hazard"], zero_division=0
        )
        mf1 = float(np.mean(f1s))
        if mf1 > best_macro_f1:
            best_macro_f1 = mf1
            best_thr = thr

    is_anom_all = anom_score >= best_thr
    preds_all = np.full(len(df), "normal", dtype=object)
    preds_all[is_anom_all & (~multi_sensor_flag)] = "sensor_fault"
    preds_all[is_anom_all & multi_sensor_flag] = "hazard"

    bundle = {
        "scaler": scaler,
        "model": iso,
        "threshold": best_thr,
        "feature_names": list(feat_df.columns),
    }
    return bundle, preds_all


# Train supervised 4-class Random Forest (normal, clogging, contamination, sensor_fault).
def train_random_forest(
    feat_df: pd.DataFrame,
    df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    seed: int = 42,
) -> tuple[dict, float]:
    """
    Fit RandomForestClassifier on training labels with extra safety class weight on
    contamination, and select a validation-tuned hazard escalation cutoff to prevent
    labeling real contamination as a sensor fault.
    """
    X_all = feat_df.to_numpy(dtype=np.float32)
    y_all = df["label"].to_numpy()

    # Up-weight contamination so real hazards are prioritized over sensor_fault when ambiguous
    weights = {"normal": 1.0, "sensor_fault": 2.0, "clogging": 3.0, "contamination": 6.0}
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=16,
        min_samples_leaf=3,
        class_weight=weights,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_all[train_mask], y_all[train_mask])

    # Tune safety threshold on validation: if P(clogging)+P(contamination) >= tau, prefer hazard
    classes = list(rf.classes_)
    probs_val = rf.predict_proba(X_all[val_mask])
    idx_clog = classes.index("clogging")
    idx_contam = classes.index("contamination")

    y_val_raw = y_all[val_mask]
    y_val_3 = np.where(np.isin(y_val_raw, ["clogging", "contamination"]), "hazard", y_val_raw)

    best_tau = 0.50
    best_score = -1.0
    for tau in [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        p_haz = probs_val[:, idx_clog] + probs_val[:, idx_contam]
        raw_pred = rf.predict(X_all[val_mask])
        pred_3 = np.where(np.isin(raw_pred, ["clogging", "contamination"]), "hazard", raw_pred)
        pred_3[p_haz >= tau] = "hazard"
        _, _, f1s, _ = precision_recall_fscore_support(
            y_val_3, pred_3, labels=["normal", "sensor_fault", "hazard"], zero_division=0
        )
        # Penalize dangerous contamination -> sensor_fault misses strongly during validation tuning
        contam_mask = y_val_raw == "contamination"
        miss_rate = float(np.mean(pred_3[contam_mask] == "sensor_fault"))
        score = float(np.mean(f1s)) - 2.0 * miss_rate
        if score > best_score:
            best_score = score
            best_tau = tau

    bundle = {
        "model": rf,
        "classes": classes,
        "hazard_tau": best_tau,
        "feature_names": list(feat_df.columns),
    }
    return bundle, best_tau


# Predict both 4-class event types and 3-class operational decisions from a trained RF bundle.
def predict_rf_bundle(bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred_4class, pred_3class) applying the safety-calibrated hazard escalation rule."""
    rf = bundle["model"]
    classes = bundle["classes"]
    tau = bundle["hazard_tau"]
    X = feat_df[bundle["feature_names"]].to_numpy(dtype=np.float32)

    probs = rf.predict_proba(X)
    idx_clog = classes.index("clogging")
    idx_contam = classes.index("contamination")
    p_haz = probs[:, idx_clog] + probs[:, idx_contam]

    pred_4 = rf.predict(X).astype(object)
    # Escalate to clogging vs contamination when combined hazard probability crosses tau
    escalate = (p_haz >= tau) & (~np.isin(pred_4, ["clogging", "contamination"]))
    if np.any(escalate):
        pred_4[escalate] = np.where(
            probs[escalate, idx_contam] >= probs[escalate, idx_clog],
            "contamination",
            "clogging",
        )

    pred_3 = np.where(np.isin(pred_4, ["clogging", "contamination"]), "hazard", pred_4)
    return pred_4, pred_3


# Plot 3-model F1 comparison and Random Forest 4-class confusion matrix + subtype recall.
def plot_phase6_results(
    comp_df: pd.DataFrame,
    cm_4: np.ndarray,
    classes_4: list[str],
    subtype_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a 3-panel Phase 6 diagnostic figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel 1: 3-class F1 comparison across models
    models = comp_df["Model"].tolist()
    x = np.arange(len(models))
    w = 0.25
    axes[0].bar(x - w, comp_df["Normal F1_mean"], width=w, label="Normal F1", color="#94a3b8")
    axes[0].bar(x, comp_df["Fault F1_mean"], width=w, label="Sensor Fault F1", color="#f59e0b")
    axes[0].bar(x + w, comp_df["Hazard F1_mean"], width=w, label="Hazard F1", color="#ef4444")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Operational Decision F1 by Class (Test)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Random Forest 4-class Confusion Matrix
    cm_norm = cm_4 / np.maximum(1, cm_4.sum(axis=1, keepdims=True)) * 100.0
    axes[1].imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    axes[1].set_xticks(range(len(classes_4)))
    axes[1].set_yticks(range(len(classes_4)))
    axes[1].set_xticklabels(classes_4, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(classes_4, fontsize=8.5)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].set_title("Random Forest 4-Class Confusion (%)")
    for i in range(len(classes_4)):
        for j in range(len(classes_4)):
            col = "white" if cm_norm[i, j] > 55 else "#0f172a"
            axes[1].text(j, i, f"{cm_norm[i, j]:.1f}%\n({cm_4[i, j]})", ha="center", va="center", color=col, fontsize=7.5)

    # Panel 3: Recall by Fault Subtype & Contamination
    subs = subtype_df["Subtype"].tolist()
    xs = np.arange(len(subs))
    axes[2].bar(xs - 0.18, subtype_df["Rule Recall"], width=0.35, label="Rule Baseline", color="#cbd5e1")
    axes[2].bar(xs + 0.18, subtype_df["RF Recall"], width=0.35, label="Random Forest", color="#2563eb")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(subs, rotation=20, ha="right", fontsize=8.5)
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title("Detection Recall by Event Subtype (Test)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 6 (Simulation Only): Fault vs. Real Contamination Detection on Held-Out Test", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# Execute Phase 6 evaluation across 3 seeds for Rules, Isolation Forest, and Random Forest.
def run_phase6(seeds: tuple[int, ...] = SEEDS) -> None:
    """Train Isolation Forest and Random Forest, compare against rules, and save outputs."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SIM_DIR / "sim_hourly_all.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    feat_df = build_fault_window_features(df)

    valid_base = build_valid_eval_mask(df, lookback_h=48, max_horizon=24)
    split_arr = df["split"].to_numpy()
    train_mask = valid_base & (split_arr == "train")
    val_mask = valid_base & (split_arr == "val")
    test_mask = valid_base & (split_arr == "test")

    # 1. Deterministic Rule Baseline (from Phase 4)
    rule_preds = rule_based_fault_detector(df)
    rule_res = evaluate_fault_predictions(df, rule_preds, test_mask)

    # 2. Multi-seed Isolation Forest & Random Forest
    if_runs, rf_runs = [], []
    seed42_rf_4 = None
    seed42_if_3 = None

    for seed in seeds:
        if_bundle, if_preds = train_and_predict_isolation_forest(feat_df, df, train_mask, val_mask, seed=seed)
        if_res = evaluate_fault_predictions(df, if_preds, test_mask)
        if_runs.append(if_res)

        rf_bundle, best_tau = train_random_forest(feat_df, df, train_mask, val_mask, seed=seed)
        rf_pred4, rf_pred3 = predict_rf_bundle(rf_bundle, feat_df)
        rf_res = evaluate_fault_predictions(df, rf_pred3, test_mask)
        rf_runs.append(rf_res)

        print(f"  [Seed {seed}] IF Hazard F1={if_res['f1'][2]:.3f}, Fault F1={if_res['f1'][1]:.3f}, Contam->Fault={if_res['contam_as_fault_pct']:.2f}% | "
              f"RF (tau={best_tau}) Hazard F1={rf_res['f1'][2]:.3f}, Fault F1={rf_res['f1'][1]:.3f}, Contam->Fault={rf_res['contam_as_fault_pct']:.2f}%")

        if seed == seeds[0]:
            seed42_rf_4 = rf_pred4
            seed42_if_3 = if_preds
            joblib.dump(if_bundle, MODEL_DIR / "fault_iforest.joblib")
            joblib.dump(rf_bundle, MODEL_DIR / "fault_rf.joblib")

    # Aggregate mean +/- std across seeds for master comparison table
    def summarize_runs(name: str, runs: list[dict]) -> dict:
        n_f1 = [float(r["f1"][0]) for r in runs]
        f_p = [float(r["precision"][1]) for r in runs]
        f_r = [float(r["recall"][1]) for r in runs]
        f_f1 = [float(r["f1"][1]) for r in runs]
        h_p = [float(r["precision"][2]) for r in runs]
        h_r = [float(r["recall"][2]) for r in runs]
        h_f1 = [float(r["f1"][2]) for r in runs]
        miss = [float(r["contam_as_fault_pct"]) for r in runs]
        return {
            "Model": name,
            "Normal F1_mean": round(float(np.mean(n_f1)), 4),
            "Fault Prec": f"{np.mean(f_p):.3f} ± {np.std(f_p):.3f}" if len(runs) > 1 else f"{f_p[0]:.3f}",
            "Fault Rec": f"{np.mean(f_r):.3f} ± {np.std(f_r):.3f}" if len(runs) > 1 else f"{f_r[0]:.3f}",
            "Fault F1": f"{np.mean(f_f1):.3f} ± {np.std(f_f1):.3f}" if len(runs) > 1 else f"{f_f1[0]:.3f}",
            "Fault F1_mean": round(float(np.mean(f_f1)), 4),
            "Hazard Prec": f"{np.mean(h_p):.3f} ± {np.std(h_p):.3f}" if len(runs) > 1 else f"{h_p[0]:.3f}",
            "Hazard Rec": f"{np.mean(h_r):.3f} ± {np.std(h_r):.3f}" if len(runs) > 1 else f"{h_r[0]:.3f}",
            "Hazard F1": f"{np.mean(h_f1):.3f} ± {np.std(h_f1):.3f}" if len(runs) > 1 else f"{h_f1[0]:.3f}",
            "Hazard F1_mean": round(float(np.mean(h_f1)), 4),
            "Contam->Fault (%)": f"{np.mean(miss):.2f}% ± {np.std(miss):.2f}%" if len(runs) > 1 else f"{miss[0]:.2f}%",
        }

    comp_df = pd.DataFrame([
        summarize_runs("Rule Baseline", [rule_res]),
        summarize_runs("Isolation Forest (3 seeds)", if_runs),
        summarize_runs("Random Forest (3 seeds)", rf_runs),
    ])
    comp_df.to_csv(TABLE_DIR / "phase6_fault_comparison.csv", index=False)

    # Detailed 4-class evaluation for Random Forest (seed 42)
    classes_4 = ["normal", "clogging", "contamination", "sensor_fault"]
    yt_4 = df["label"].to_numpy()[test_mask]
    yp_4 = seed42_rf_4[test_mask]
    p4, r4, f14, sup4 = precision_recall_fscore_support(yt_4, yp_4, labels=classes_4, zero_division=0)
    cm_4 = confusion_matrix(yt_4, yp_4, labels=classes_4)
    per_type_df = pd.DataFrame({
        "Event Type": classes_4,
        "Precision": np.round(p4, 4),
        "Recall": np.round(r4, 4),
        "F1": np.round(f14, 4),
        "Support (hours)": sup4,
    })
    per_type_df.to_csv(TABLE_DIR / "phase6_rf_per_event_type.csv", index=False)

    # Subtype recall check (flatline, spike, drift, clogging, contamination)
    sub_test = df["fault_subtype"].to_numpy()[test_mask]
    lbl_test = df["label"].to_numpy()[test_mask]
    rule_test = rule_preds[test_mask]
    if_test = seed42_if_3[test_mask]
    rf3_test = np.where(np.isin(yp_4, ["clogging", "contamination"]), "hazard", yp_4)

    subtype_rows = []
    for st_name, mask_sub, target_cls in [
        ("flatline", sub_test == "flatline", "sensor_fault"),
        ("spike", sub_test == "spike", "sensor_fault"),
        ("drift", sub_test == "drift", "sensor_fault"),
        ("clogging", lbl_test == "clogging", "hazard"),
        ("contamination", lbl_test == "contamination", "hazard"),
    ]:
        subtype_rows.append({
            "Subtype": st_name,
            "Hours": int(np.sum(mask_sub)),
            "Rule Recall": round(float(np.mean(rule_test[mask_sub] == target_cls)), 3),
            "IF Recall": round(float(np.mean(if_test[mask_sub] == target_cls)), 3),
            "RF Recall": round(float(np.mean(rf3_test[mask_sub] == target_cls)), 3),
        })
    subtype_df = pd.DataFrame(subtype_rows)
    subtype_df.to_csv(TABLE_DIR / "phase6_subtype_recall.csv", index=False)

    plot_phase6_results(comp_df, cm_4, classes_4, subtype_df, FIG_DIR / "phase6_fault_detection.png")

    print("\n=== Phase 6 Operational Decision Comparison (Held-Out Test, Simulation Only) ===")
    disp_cols = ["Model", "Normal F1_mean", "Fault Prec", "Fault Rec", "Fault F1", "Hazard Prec", "Hazard Rec", "Hazard F1", "Contam->Fault (%)"]
    print(comp_df[disp_cols].to_string(index=False))
    print("\n=== Random Forest 4-Class Per-Type Metrics (Seed 42, Test) ===")
    print(per_type_df.to_string(index=False))
    print(f"4-Class Confusion Matrix (rows=true, cols=pred {classes_4}):")
    print(cm_4)
    print("\n=== Detection Recall by Subtype (Test) ===")
    print(subtype_df.to_string(index=False))


if __name__ == "__main__":
    run_phase6()
