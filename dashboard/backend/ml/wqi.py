"""
AquaTransit-ML: Water Quality Index (WQI) and Status Classifier
Matches the BIS IS 10500:2012 formula implemented in the ESP32 firmware (src/main.cpp).
Lower WQI means cleaner water (0 = ideal, 100 = worst).
"""

import math
import unittest
from typing import Optional, Tuple, Union
import numpy as np


# --- BIS IS 10500:2012 WQI Weights and Limits (exact match to src/main.cpp) ---
W_PH = 0.5752
W_TDS = 0.0098
W_TURB = 0.9778
SUM_W = W_PH + W_TDS + W_TURB  # 1.5628

PH_IDEAL = 7.0
PH_BAD_DEVIATION = 1.5          # Permissible band: 7.0 +/- 1.5 -> [5.5, 8.5] for q_ph=100; raw limit is [6.5, 8.5]
PH_MIN_SAFE = 6.5
PH_MAX_SAFE = 8.5
TDS_BAD_THRESHOLD_PPM = 2000.0  # BIS IS 10500:2012 permissible limit
TURB_BAD_THRESHOLD_NTU = 5.0    # BIS IS 10500:2012 permissible limit

WQI_CAUTION_LIMIT = 50.0
WQI_UNSAFE_LIMIT = 75.0
WQI_HYSTERESIS = 2.0            # Firmware deadband: exit UNSAFE only when WQI < 73.0


# Compute the normalized quality sub-index (0 to 100+) for pH, TDS, and turbidity.
def sub_indices(ph: float, tds: float, turb: float) -> Tuple[float, float, float]:
    """Return (q_ph, q_tds, q_turb) before weighting and clipping."""
    q_ph = (abs(float(ph) - PH_IDEAL) / PH_BAD_DEVIATION) * 100.0
    q_tds = (max(0.0, float(tds)) / TDS_BAD_THRESHOLD_PPM) * 100.0
    q_turb = (max(0.0, float(turb)) / TURB_BAD_THRESHOLD_NTU) * 100.0
    return q_ph, q_tds, q_turb


# Calculate the clipped weighted arithmetic WQI (0 to 100) matching ESP32 firmware.
def wqi(ph: float, tds: float, turb: float) -> float:
    """
    Compute BIS IS 10500:2012 weighted arithmetic Water Quality Index.

    Firmware fault sentinel: if ph < 0.0 (probe open/short fault), returns 100.0.
    Raises ValueError if any input is NaN.
    """
    if any(math.isnan(float(x)) for x in (ph, tds, turb)):
        raise ValueError("Sensor inputs to wqi() must not be NaN.")

    if float(ph) < 0.0:
        return 100.0

    q_ph, q_tds, q_turb = sub_indices(ph, tds, turb)
    raw_wqi = ((q_ph * W_PH) + (q_tds * W_TDS) + (q_turb * W_TURB)) / SUM_W
    return float(min(100.0, max(0.0, raw_wqi)))


# Classify water status into SAFE, CAUTION, UNSAFE, or FAULT matching ESP32 rules.
def status(
    ph: float,
    tds: float,
    turb: float,
    wqi_val: Optional[float] = None,
    prev_status: Optional[str] = None,
) -> str:
    """
    Determine water safety status from sensor values and WQI.

    Rules (matching src/main.cpp classifyStatus):
      - FAULT   : ph < 0.0 (probe fault sentinel)
      - UNSAFE  : WQI >= 75.0 or pH < 6.5 or pH > 8.5 or turb > 5.0 or tds > 2000.0
                  (If prev_status == 'UNSAFE', stays UNSAFE until WQI < 73.0)
      - CAUTION : 50.0 <= WQI < 75.0
      - SAFE    : WQI < 50.0
    """
    ph_f = float(ph)
    tds_f = float(tds)
    turb_f = float(turb)

    if any(math.isnan(x) for x in (ph_f, tds_f, turb_f)):
        raise ValueError("Sensor inputs to status() must not be NaN.")

    if ph_f < 0.0:
        return "FAULT"

    score = wqi(ph_f, tds_f, turb_f) if wqi_val is None else float(wqi_val)

    # Match firmware hysteresis when recovering from UNSAFE
    if prev_status == "UNSAFE":
        if score < (WQI_UNSAFE_LIMIT - WQI_HYSTERESIS):
            return "SAFE" if score < WQI_CAUTION_LIMIT else "CAUTION"
        return "UNSAFE"

    if (
        score >= WQI_UNSAFE_LIMIT
        or ph_f < PH_MIN_SAFE
        or ph_f > PH_MAX_SAFE
        or turb_f > TURB_BAD_THRESHOLD_NTU
        or tds_f > TDS_BAD_THRESHOLD_PPM
    ):
        return "UNSAFE"

    if score >= WQI_CAUTION_LIMIT:
        return "CAUTION"

    return "SAFE"


# Vectorized WQI calculation for NumPy arrays or Pandas Series.
def wqi_batch(
    ph: Union[np.ndarray, list],
    tds: Union[np.ndarray, list],
    turb: Union[np.ndarray, list],
) -> np.ndarray:
    """Vectorized version of wqi() for fast evaluation on full time-series arrays."""
    ph_arr = np.asarray(ph, dtype=float)
    tds_arr = np.maximum(0.0, np.asarray(tds, dtype=float))
    turb_arr = np.maximum(0.0, np.asarray(turb, dtype=float))

    q_ph = (np.abs(ph_arr - PH_IDEAL) / PH_BAD_DEVIATION) * 100.0
    q_tds = (tds_arr / TDS_BAD_THRESHOLD_PPM) * 100.0
    q_turb = (turb_arr / TURB_BAD_THRESHOLD_NTU) * 100.0

    raw = ((q_ph * W_PH) + (q_tds * W_TDS) + (q_turb * W_TURB)) / SUM_W
    clipped = np.clip(raw, 0.0, 100.0)
    return np.where(ph_arr < 0.0, 100.0, clipped)


# Vectorized stateless status classification for NumPy arrays or Pandas Series.
def status_batch(
    ph: Union[np.ndarray, list],
    tds: Union[np.ndarray, list],
    turb: Union[np.ndarray, list],
) -> np.ndarray:
    """Vectorized stateless version of status() returning an array of status strings."""
    ph_arr = np.asarray(ph, dtype=float)
    tds_arr = np.asarray(tds, dtype=float)
    turb_arr = np.asarray(turb, dtype=float)
    scores = wqi_batch(ph_arr, tds_arr, turb_arr)

    unsafe_mask = (
        (scores >= WQI_UNSAFE_LIMIT)
        | (ph_arr < PH_MIN_SAFE)
        | (ph_arr > PH_MAX_SAFE)
        | (turb_arr > TURB_BAD_THRESHOLD_NTU)
        | (tds_arr > TDS_BAD_THRESHOLD_PPM)
    )
    caution_mask = (scores >= WQI_CAUTION_LIMIT) & (~unsafe_mask)

    out = np.full(scores.shape, "SAFE", dtype=object)
    out[caution_mask] = "CAUTION"
    out[unsafe_mask] = "UNSAFE"
    out[ph_arr < 0.0] = "FAULT"
    return out


class TestWQI(unittest.TestCase):
    """Unit tests verifying WQI calculations, limits, overrides, and batch parity."""

    # Verify the reference check value from the specification (pH=7.2, TDS=300, turb=1.0 -> ~17.5).
    def test_check_value(self):
        val = wqi(ph=7.2, tds=300.0, turb=1.0)
        self.assertAlmostEqual(val, 17.5149, places=3)
        self.assertAlmostEqual(val, 17.5, delta=0.05)
        self.assertEqual(status(7.2, 300.0, 1.0), "SAFE")

    # Verify ideal potable water yields WQI = 0.0 and SAFE status.
    def test_ideal_water(self):
        self.assertEqual(wqi(7.0, 0.0, 0.0), 0.0)
        self.assertEqual(status(7.0, 0.0, 0.0), "SAFE")

    # Verify boundary transitions between SAFE (<50), CAUTION ([50, 75)), and UNSAFE (>=75).
    def test_wqi_thresholds(self):
        # Solve turbidity for exact WQI = 50.0 when pH=7.0, TDS=0:
        # 50 = ((turb / 5) * 100 * W_TURB) / SUM_W  -> turb = 50 * 5 * SUM_W / (100 * W_TURB)
        turb_50 = (50.0 * 5.0 * SUM_W) / (100.0 * W_TURB)
        self.assertEqual(status(7.0, 0.0, turb_50 - 0.05), "SAFE")
        self.assertEqual(status(7.0, 0.0, turb_50), "CAUTION")

        # Test CAUTION just under 75 while all individual thresholds are satisfied
        score_caution = wqi(7.5, 300.0, 4.8)
        self.assertGreaterEqual(score_caution, 50.0)
        self.assertLess(score_caution, 75.0)
        self.assertEqual(status(7.5, 300.0, 4.8), "CAUTION")

        # Test UNSAFE triggered by combined WQI >= 75 even when each single sensor is inside raw limits
        score_combined_unsafe = wqi(8.4, 300.0, 4.2)
        self.assertGreaterEqual(score_combined_unsafe, 75.0)
        self.assertEqual(status(8.4, 300.0, 4.2), "UNSAFE")

        # Upper clip at 100.0
        self.assertEqual(wqi(12.0, 5000.0, 50.0), 100.0)
        self.assertEqual(status(12.0, 5000.0, 50.0), "UNSAFE")

    # Verify individual sensor limits force UNSAFE even when composite WQI < 75.
    def test_individual_parameter_overrides(self):
        self.assertLess(wqi(6.4, 0.0, 0.0), 50.0)
        self.assertEqual(status(6.4, 0.0, 0.0), "UNSAFE")
        self.assertEqual(status(8.6, 0.0, 0.0), "UNSAFE")
        self.assertLess(wqi(7.0, 0.0, 5.1), 75.0)
        self.assertEqual(status(7.0, 0.0, 5.1), "UNSAFE")
        self.assertLess(wqi(7.0, 2001.0, 0.0), 50.0)
        self.assertEqual(status(7.0, 2001.0, 0.0), "UNSAFE")

    # Verify probe fault sentinel (pH < 0) returns WQI=100.0 and FAULT status.
    def test_fault_sentinel(self):
        self.assertEqual(wqi(-1.0, 150.0, 0.2), 100.0)
        self.assertEqual(status(-1.0, 150.0, 0.2), "FAULT")

    # Verify firmware hysteresis requires WQI < 73.0 to leave UNSAFE state.
    def test_hysteresis_recovery(self):
        self.assertEqual(status(7.0, 0.0, 4.5, wqi_val=74.0, prev_status="UNSAFE"), "UNSAFE")
        self.assertEqual(status(7.0, 0.0, 4.5, wqi_val=72.5, prev_status="UNSAFE"), "CAUTION")
        self.assertEqual(status(7.0, 0.0, 1.0, wqi_val=40.0, prev_status="UNSAFE"), "SAFE")

    # Verify NaN inputs raise ValueError rather than silently passing bad values.
    def test_nan_raises(self):
        with self.assertRaises(ValueError):
            wqi(float("nan"), 100.0, 0.5)
        with self.assertRaises(ValueError):
            status(7.0, float("nan"), 0.5)

    # Verify vectorized batch helpers match scalar functions across all states.
    def test_batch_parity(self):
        ph_list = [7.2, 7.0, 8.4, 6.4, -1.0, 11.0]
        tds_list = [300.0, 0.0, 300.0, 0.0, 150.0, 2500.0]
        turb_list = [1.0, 0.0, 4.2, 0.0, 0.2, 10.0]

        batch_scores = wqi_batch(ph_list, tds_list, turb_list)
        batch_labels = status_batch(ph_list, tds_list, turb_list)

        for i, (p, d, t) in enumerate(zip(ph_list, tds_list, turb_list)):
            self.assertAlmostEqual(float(batch_scores[i]), wqi(p, d, t), places=6)
            self.assertEqual(str(batch_labels[i]), status(p, d, t))


if __name__ == "__main__":
    print(f"Check value wqi(pH=7.2, TDS=300, turb=1.0) = {wqi(7.2, 300.0, 1.0):.4f} "
          f"| status = {status(7.2, 300.0, 1.0)}")
    unittest.main(verbosity=2)
