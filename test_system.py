import unittest
import math
import json
import sqlite3
import os
import sys
import threading
import time
import urllib.request
import urllib.error
import tempfile

# =====================================================================
# 1. PROTOTYPE FIRMWARE LOGIC VERIFICATION (Simulating src/main.cpp)
# =====================================================================
class PrototypeAlgorithmTests(unittest.TestCase):
    def setUp(self):
        # Calibration constants matching src/main.cpp
        self.ph_v7 = 1.650
        self.ph_v4 = 2.180
        self.ph_v10 = 1.120
        self.ph_slope_acid = (7.00 - 4.01) / (self.ph_v7 - self.ph_v4)  # ~ -5.6415
        self.ph_slope_alk = (10.01 - 7.00) / (self.ph_v10 - self.ph_v7) # ~ -5.6792
        self.tds_kfactor = 1.000
        self.turb_v_zero = 3.000
        self.w_ph = 0.5752
        self.w_tds = 0.0098
        self.w_turb = 0.9778
        self.w_sum = self.w_ph + self.w_tds + self.w_turb

    def median_sort(self, samples):
        arr = list(samples)
        arr.sort()
        return arr[len(arr) // 2]

    def ema_filter(self, current_val, prev_ema, alpha=0.30):
        return alpha * current_val + (1.0 - alpha) * prev_ema

    def calc_ph(self, v_ph):
        if v_ph >= self.ph_v7:
            return 7.00 + (v_ph - self.ph_v7) * self.ph_slope_acid
        else:
            return 7.00 + (v_ph - self.ph_v7) * self.ph_slope_alk

    def calc_tds(self, v_tds, temp_c):
        dt = temp_c - 25.0
        f_comp = 1.0 + 0.0191 * dt + 0.00008 * (dt ** 2)
        if f_comp < 0.1:
            f_comp = 0.1
        tds_raw = (v_tds / 3.3) * 2000.0 * self.tds_kfactor
        return max(0.0, tds_raw / f_comp)

    def calc_turbidity(self, v_turb):
        dv = max(0.0, self.turb_v_zero - v_turb)
        return max(0.0, 0.350 * (dv ** 2) + 2.800 * dv)

    def calc_wqi(self, ph, tds, turb):
        q_ph = (abs(ph - 7.00) / 1.50) * 100.0
        q_tds = (tds / 2000.0) * 100.0
        q_turb = (turb / 5.0) * 100.0
        return ((q_ph * self.w_ph) + (q_tds * self.w_tds) + (q_turb * self.w_turb)) / self.w_sum

    def evaluate_safety_and_relay(self, wqi, ph, tds, turb, v_ph, v_tds, v_turb):
        if v_ph < 0.05 or v_ph > 3.25 or v_tds < 0.05 or v_tds > 3.25 or v_turb < 0.05 or v_turb > 3.25:
            return "FAULT", False
        if wqi >= 75.0 or ph < 6.5 or ph > 8.5 or turb > 5.0 or tds > 2000.0:
            return "UNSAFE", False
        elif wqi >= 50.0:
            return "CAUTIOUS", True
        else:
            return "SAFE", True

    def test_nominal_clean_water(self):
        v_ph = self.ph_v7 + (7.20 - 7.00) / self.ph_slope_acid
        v_tds = (140.0 / 2000.0) * 3.3
        v_turb = 2.93
        ph = self.calc_ph(v_ph)
        tds = self.calc_tds(v_tds, 25.0)
        turb = self.calc_turbidity(v_turb)
        wqi = self.calc_wqi(ph, tds, turb)
        status, relay = self.evaluate_safety_and_relay(wqi, ph, tds, turb, v_ph, v_tds, v_turb)
        
        self.assertAlmostEqual(ph, 7.20, delta=0.05)
        self.assertAlmostEqual(tds, 140.0, delta=2.0)
        self.assertLess(turb, 1.0)
        self.assertLess(wqi, 50.0)
        self.assertEqual(status, "SAFE")
        self.assertTrue(relay, "Relay should be ENERGIZED OPEN for clean water")
        print(f"[TEST PASS] Nominal Water: pH={ph:.2f}, TDS={tds:.1f}, Turb={turb:.2f} NTU, WQI={wqi:.1f} -> {status}, Relay={relay}")

    def test_severe_contamination_trip(self):
        v_ph = self.ph_v7 + (9.20 - 7.00) / self.ph_slope_acid
        v_tds = (500.0 / 2000.0) * 3.3
        v_turb = 1.00
        ph = self.calc_ph(v_ph)
        tds = self.calc_tds(v_tds, 25.0)
        turb = self.calc_turbidity(v_turb)
        wqi = self.calc_wqi(ph, tds, turb)
        status, relay = self.evaluate_safety_and_relay(wqi, ph, tds, turb, v_ph, v_tds, v_turb)

        self.assertGreaterEqual(wqi, 75.0)
        self.assertEqual(status, "UNSAFE")
        self.assertFalse(relay, "Relay must TRIP LOW (<10ms) under contamination!")
        print(f"[TEST PASS] Contamination Spike: pH={ph:.2f}, Turb={turb:.2f} NTU, WQI={wqi:.1f} -> {status}, Relay={relay} (TRIPPED)")

    def test_probe_fault_detection(self):
        status, relay = self.evaluate_safety_and_relay(25.0, 7.0, 150.0, 0.5, 0.01, 1.5, 2.5)
        self.assertEqual(status, "FAULT")
        self.assertFalse(relay, "Relay must TRIP LOW on probe hardware fault!")
        print(f"[TEST PASS] Open-circuit fault: Status={status}, Relay={relay} (TRIPPED)")

    def test_dsp_median_impulse_rejection(self):
        samples = [1.65, 1.66, 1.64, 1.65, 3.29, 1.65, 0.02, 1.66, 1.65, 1.64, 1.65, 
                   1.66, 1.65, 1.64, 3.25, 1.65, 1.65, 1.64, 1.66, 1.65, 1.65]
        filtered = self.median_sort(samples)
        self.assertAlmostEqual(filtered, 1.65, delta=0.02, msg="Median filter must reject 3.29V and 0.02V impulse spikes")
        print(f"[TEST PASS] DSP 21-Sample Median Sort: Impulse noise eliminated. Filtered={filtered:.3f}V")


# =====================================================================
# 2. DASHBOARD SERVER & REST API VERIFICATION
# =====================================================================
class DashboardServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dashboard_backend = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard", "backend")
        if dashboard_backend not in sys.path:
            sys.path.insert(0, dashboard_backend)

        import server
        cls.server_mod = server
        cls.tmp_dir = tempfile.TemporaryDirectory()
        server.DB_FILE = os.path.join(cls.tmp_dir.name, "test_telemetry.db")
        server.PORT = 0
        server.init_db()

        handler = server.TelemetryHandler
        cls.httpd = server.socketserver.TCPServer(("127.0.0.1", 0), handler)
        server.PORT = cls.httpd.server_address[1]
        cls.server_thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.server_thread.start()
        time.sleep(0.2)
        cls.base_url = f"http://127.0.0.1:{server.PORT}"
        print(f"[DASHBOARD TEST] Server running on {cls.base_url}")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp_dir.cleanup()
        print("[DASHBOARD TEST] Server stopped.")

    def get_json(self, path):
        url = self.base_url + path
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=15) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode('utf-8'))

    def post_json(self, path, payload):
        url = self.base_url + path
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode('utf-8'))

    def test_01_static_pages(self):
        for page in ["/", "/privacy.html", "/terms.html", "/favicon.svg"]:
            url = self.base_url + page
            with urllib.request.urlopen(url, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                content = resp.read()
                self.assertGreater(len(content), 50)
                print(f"[TEST PASS] GET {page} -> 200 OK ({len(content)} bytes)")

    def test_02_nodes_registry(self):
        data = self.get_json("/api/v1/nodes")
        self.assertIn("AQ-NODE-MUMBAI-01", data)
        self.assertIn("AQ-NODE-CSMT-02", data)
        self.assertIn("AQ-NODE-DADAR-03", data)
        print(f"[TEST PASS] GET /api/v1/nodes -> {len(data)} nodes registered across Mumbai transit grid")

    def test_03_telemetry_live(self):
        data = self.get_json("/api/v1/telemetry/live")
        self.assertIn("wqi", data)
        self.assertIn("status", data)
        self.assertIn("sha256_hash", data)
        self.assertIn("predictive_ml", data)
        print(f"[TEST PASS] GET /api/v1/telemetry/live -> WQI={data['wqi']}, Status={data['status']}, CRI Score={data['predictive_ml']['cri_score']}")

    def test_04_telemetry_history(self):
        data = self.get_json("/api/v1/telemetry/history")
        self.assertIsInstance(data, list)
        self.assertGreater(len(data), 0, "History should be populated with pre-seeded data")
        print(f"[TEST PASS] GET /api/v1/telemetry/history -> {len(data)} historical records retrieved for dynamic charts")

    def test_05_telemetry_export_csv(self):
        url = self.base_url + "/api/v1/telemetry/export"
        with urllib.request.urlopen(url, timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/csv", resp.headers.get("Content-Type", ""))
            csv_content = resp.read().decode("utf-8")
            self.assertIn("SHA256_Block_Hash", csv_content)
            print(f"[TEST PASS] GET /api/v1/telemetry/export -> CSV Audit Log verified ({len(csv_content)} bytes)")

    def test_06_post_telemetry_ingest(self):
        payload = {
            "node": "AQ-NODE-MUMBAI-01",
            "event": "ROUTINE_TELEMETRY",
            "time_sec": 1250,
            "ph": 7.22,
            "tds": 142.5,
            "turb": 0.31,
            "temp": 25.2,
            "wqi": 13.8,
            "status": "SAFE"
        }
        resp = self.post_json("/api/v1/telemetry", payload)
        self.assertEqual(resp["status"], "success")
        self.assertIn("sha256_hash", resp)
        self.assertIn("valve_status", resp)
        print(f"[TEST PASS] POST /api/v1/telemetry -> Ingested! Block Hash={resp['sha256_hash'][:16]}..., Valve Directive={resp['valve_status']}")

    def test_07_bidirectional_cli_valve_control(self):
        # 1. Issue emergency lockdown command via CLI
        lockdown_payload = {"command": "VALVE_LOCKDOWN", "operator": "Chief_Medical_Officer"}
        resp = self.post_json("/api/v1/cli", lockdown_payload)
        self.assertEqual(resp["status"], "success")
        self.assertEqual(resp["valve_status"], "INTERLOCKED")

        # 2. Ingest telemetry from ESP32 to verify server passes INTERLOCKED directive back in HTTP response
        telemetry = {
            "node": "AQ-NODE-MUMBAI-01",
            "event": "SAFETY_POLL",
            "time_sec": 1260,
            "ph": 7.2, "tds": 140, "turb": 0.3, "temp": 25, "wqi": 13.5, "status": "SAFE"
        }
        node_resp = self.post_json("/api/v1/telemetry", telemetry)
        self.assertEqual(node_resp["valve_status"], "INTERLOCKED", "Bidirectional downlink must enforce valve interlock on the ESP32 node!")

        # 3. Restore valve via CLI
        restore_payload = {"command": "VALVE_RESTORE", "operator": "Chief_Medical_Officer"}
        resp_restore = self.post_json("/api/v1/cli", restore_payload)
        self.assertEqual(resp_restore["status"], "success")
        self.assertEqual(resp_restore["valve_status"], "OPEN")
        print(f"[TEST PASS] Bidirectional SCADA Control: Lockdown & Restore cycle executed successfully")

    def test_08_civic_dispatch(self):
        payload = {"node": "AQ-NODE-MUMBAI-01", "operator": "Senior Section Engineer (Health)"}
        resp = self.post_json("/api/v1/dispatch", payload)
        self.assertEqual(resp["status"], "success")
        self.assertIn("dispatch_id", resp)
        print(f"[TEST PASS] POST /api/v1/dispatch -> Emergency dispatch alert sent ({resp['dispatch_id']})")

    def test_09_cli_cal_reset_and_network_modes(self):
        for cmd, expected_substr in [
            ("CAL_RESET", "default calibration registers restored"),
            ("OFFLINE", "marked OFFLINE"),
            ("ONLINE", "marked ONLINE"),
        ]:
            resp = self.post_json("/api/v1/cli", {"command": cmd, "node": "AQ-NODE-MUMBAI-01"})
            self.assertEqual(resp["status"], "success")
            self.assertIn(expected_substr, resp["output"])
        print("[TEST PASS] CLI CAL_RESET, OFFLINE, and ONLINE handlers verified")

    def test_10_per_node_downlink_and_hash_chain_restart(self):
        # Lock node 01 while sending telemetry for node 02; node 02 should stay OPEN
        self.post_json("/api/v1/cli", {"command": "VALVE_LOCKDOWN", "node": "AQ-NODE-MUMBAI-01"})
        node2_resp = self.post_json("/api/v1/telemetry", {
            "node": "AQ-NODE-CSMT-02",
            "event": "ROUTINE_SYNC",
            "time_sec": 1300,
            "pH": 7.1, "tds": 150.0, "turb": 0.3, "temp": 25.0, "wqi": 14.0, "status": "SAFE"
        })
        self.assertEqual(node2_resp["valve_status"], "OPEN")
        self.post_json("/api/v1/cli", {"command": "VALVE_RESTORE", "node": "AQ-NODE-MUMBAI-01"})

        # Simulate server restart by resetting last_block_hash and calling init_db()
        expected_last = node2_resp["sha256_hash"]
        self.server_mod.last_block_hash = self.server_mod.GENESIS_HASH
        self.server_mod.init_db()
        self.assertEqual(self.server_mod.last_block_hash, expected_last)
        print("[TEST PASS] Per-node downlink isolation & SHA-256 chain persistence across restart verified")

    # Verify GET /api/v1/forecast response schema, unknown-node 404, and warm-up unavailable state.
    def test_11_forecast_endpoint_schema_and_error_handling(self):
        # 1. Pre-seeded safe baseline on AQ-NODE-MUMBAI-01
        fc = self.get_json("/api/v1/forecast?node=AQ-NODE-MUMBAI-01")
        self.assertTrue(fc["available"])
        self.assertTrue(fc["simulation_based"])
        self.assertEqual(fc["node"], "AQ-NODE-MUMBAI-01")
        for hk in ("+6h", "+12h", "+24h"):
            self.assertIn(hk, fc["horizons"])
            for k in ("ph", "tds", "turb", "wqi", "status"):
                self.assertIn(k, fc["horizons"][hk])
        self.assertFalse(fc["fault_suspected"])
        self.assertEqual(fc["predicted_status"], "SAFE")

        # 2. Node with too few readings returns graceful unavailable message
        bandra_fc = self.get_json("/api/v1/forecast?node=AQ-NODE-BANDRA-04")
        self.assertFalse(bandra_fc["available"])
        self.assertEqual(bandra_fc["message"], "forecast unavailable")

        # 3. Unknown node returns 404 JSON error
        err_url = self.base_url + "/api/v1/forecast?node=AQ-NODE-UNKNOWN-99"
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(err_url, timeout=10)
        self.assertEqual(ctx.exception.code, 404)
        err_body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertEqual(err_body["message"], "forecast unavailable")
        print("[TEST PASS] GET /api/v1/forecast schema, warm-up fallback, and 404 guard verified")

    # Compute firmware-matching WQI and categorical status for synthetic test telemetry.
    def _wqi_and_status(self, ph_v, tds_v, turb_v):
        q_ph = (abs(ph_v - 7.0) / 1.5) * 100.0
        q_tds = (tds_v / 2000.0) * 100.0
        q_turb = (turb_v / 5.0) * 100.0
        wqi_v = min(max((q_ph * 0.5752 + q_tds * 0.0098 + q_turb * 0.9778) / 1.5628, 0.0), 100.0)
        if wqi_v >= 75.0 or ph_v < 6.5 or ph_v > 8.5 or turb_v > 5.0 or tds_v > 2000.0:
            st = "UNSAFE"
        elif wqi_v >= 50.0:
            st = "CAUTION"
        else:
            st = "SAFE"
        return round(wqi_v, 2), st

    # Verify early warning appears before observed WQI crosses 50 during gradual filter clogging.
    def test_12_forecast_early_warning_on_clogging_ramp(self):
        import math
        node_id = "AQ-NODE-DADAR-03"
        # Seed 36 hours of normal potable baseline via POST /api/v1/telemetry
        for h in range(36):
            ph_v = 7.12 + 0.08 * math.sin(2.0 * math.pi * h / 24.0)
            tds_v = 148.0 + 12.0 * math.cos(2.0 * math.pi * h / 24.0)
            turb_v = 0.35 + 0.05 * math.sin(2.0 * math.pi * h / 12.0)
            wqi_v, st_v = self._wqi_and_status(ph_v, tds_v, turb_v)
            self.post_json("/api/v1/telemetry", {
                "node": node_id, "event": "TEST_BASE", "time_sec": h * 3600,
                "pH": ph_v, "ph": ph_v, "tds": tds_v, "turb": turb_v, "temp": 24.8,
                "wqi": wqi_v, "status": st_v, "valve": "OPEN",
            })

        # Inject 4 hours of coordinated filter clogging while observed WQI is still < 50 (SAFE)
        clog_steps = [
            (7.18, 220.0, 0.95),
            (7.24, 330.0, 1.55),
            (7.30, 460.0, 2.25),
            (7.36, 610.0, 2.95),
        ]
        for idx, (ph_v, tds_v, turb_v) in enumerate(clog_steps, start=36):
            wqi_v, st_v = self._wqi_and_status(ph_v, tds_v, turb_v)
            self.assertLess(wqi_v, 50.0)
            self.post_json("/api/v1/telemetry", {
                "node": node_id, "event": "TEST_CLOG", "time_sec": idx * 3600,
                "pH": ph_v, "ph": ph_v, "tds": tds_v, "turb": turb_v, "temp": 24.9,
                "wqi": wqi_v, "status": st_v, "valve": "OPEN",
            })

        fc = self.get_json(f"/api/v1/forecast?node={node_id}")
        self.assertTrue(fc["available"])
        self.assertFalse(fc["fault_suspected"])
        self.assertTrue(fc["early_warning"] or fc["predicted_wqi"] >= 50.0)
        self.assertGreater(fc["predicted_wqi"], fc["current_wqi"])
        print(f"[TEST PASS] Early warning verified before WQI>=50: cur={fc['current_wqi']} -> peak={fc['predicted_wqi']}, eta={fc['hours_until_wqi_50']}h")

    # Verify fault detector flags single-sensor faults (never hiding them) and separates real contamination.
    def test_13_fault_suspected_vs_real_contamination_logic(self):
        import math
        # 1. End-to-end API flatline fault on AQ-NODE-BANDRA-04
        node_id = "AQ-NODE-BANDRA-04"
        for h in range(36):
            ph_v = 7.15 + 0.10 * math.sin(2.0 * math.pi * h / 24.0)
            tds_v = 155.0 + 15.0 * math.cos(2.0 * math.pi * h / 24.0)
            turb_v = 0.32 + 0.06 * math.sin(2.0 * math.pi * h / 12.0)
            wqi_v, st_v = self._wqi_and_status(ph_v, tds_v, turb_v)
            self.post_json("/api/v1/telemetry", {
                "node": node_id, "event": "TEST_NORM", "time_sec": h * 3600,
                "pH": ph_v, "ph": ph_v, "tds": tds_v, "turb": turb_v, "temp": 25.0,
                "wqi": wqi_v, "status": st_v, "valve": "OPEN",
            })

        # Inject single-sensor probe drift/spike on pH only while TDS & Turbidity remain normal
        for h, ph_v in enumerate([8.85, 9.35, 9.80], start=36):
            tds_v = 160.0 + 18.0 * math.cos(2.0 * math.pi * h / 24.0)
            turb_v = 0.34 + 0.05 * math.sin(2.0 * math.pi * h / 12.0)
            wqi_v, st_v = self._wqi_and_status(ph_v, tds_v, turb_v)
            self.post_json("/api/v1/telemetry", {
                "node": node_id, "event": "TEST_SINGLE_FAULT", "time_sec": h * 3600,
                "pH": ph_v, "ph": ph_v, "tds": tds_v, "turb": turb_v, "temp": 25.1,
                "wqi": wqi_v, "status": st_v, "valve": "OPEN",
            })

        fc_fault = self.get_json(f"/api/v1/forecast?node={node_id}")
        self.assertTrue(fc_fault["available"])
        self.assertTrue(fc_fault["fault_suspected"])
        self.assertEqual(fc_fault["operational_state"], "FAULT_CHECK")
        self.assertEqual(fc_fault["operational_message"], "Sensor check in progress, status not verified")

        # 2. Direct unit check of serve_model.detect_fault for single-sensor spike vs multi-sensor contamination
        bundled_ml = os.path.abspath(os.path.join(os.path.dirname(__file__), "dashboard", "backend", "ml"))
        ext_ml = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "aquatransit-ml", "src"))
        ml_src = bundled_ml if os.path.exists(bundled_ml) else ext_ml
        if os.path.exists(ml_src) and ml_src not in sys.path:
            sys.path.insert(0, ml_src)
        import serve_model

        base = [
            {"ph": 7.1 + 0.04 * math.sin(i), "tds": 150.0 + 5.0 * math.cos(i), "turb": 0.30 + 0.03 * math.sin(i), "temp": 25.0, "time_sec": i * 3600}
            for i in range(44)
        ]
        # Single-sensor sudden spike on pH only while TDS/Turb remain normal
        spike_seq = base + [{"ph": 10.2, "tds": 152.0, "turb": 0.31, "temp": 25.0, "time_sec": 44 * 3600}]
        res_spike = serve_model.detect_fault(spike_seq)
        self.assertTrue(res_spike["fault_suspected"])
        self.assertEqual(res_spike["status_text"], "Sensor check in progress, status not verified")

        # Multi-sensor coordinated real contamination shift across pH, TDS, and Turbidity
        contam_seq = base[:-4]
        for k, (dp, dt, du) in enumerate([(0.4, 180.0, 1.5), (0.8, 380.0, 3.2), (1.2, 600.0, 5.1), (1.5, 780.0, 6.4)]):
            idx_t = len(contam_seq) * 3600
            contam_seq.append({"ph": 7.1 - dp, "tds": 150.0 + dt, "turb": 0.30 + du, "temp": 25.3, "time_sec": idx_t})
        res_contam = serve_model.detect_fault(contam_seq)
        self.assertFalse(res_contam["fault_suspected"])
        self.assertIn(res_contam["predicted_event_type"], ("contamination", "clogging"))
        print("[TEST PASS] Flatline, single-sensor spike, and multi-sensor contamination logic verified")

    # Verify /api/v1/forecast fails gracefully with 'forecast unavailable' when ML backend is absent/disabled.
    def test_14_forecast_graceful_fallback_when_ml_disabled(self):
        prev_flag = self.server_mod._ML_DISABLED
        try:
            self.server_mod._ML_DISABLED = True
            fc = self.get_json("/api/v1/forecast?node=AQ-NODE-MUMBAI-01")
            self.assertFalse(fc["available"])
            self.assertEqual(fc["message"], "forecast unavailable")
            self.assertEqual(fc["predicted_status"], "UNAVAILABLE")
        finally:
            self.server_mod._ML_DISABLED = prev_flag
        print("[TEST PASS] Graceful 'forecast unavailable' fallback when ML disabled verified")

    # Verify updated index.html renders Predictive Insights panel wired to /api/v1/forecast.
    def test_15_dashboard_predictive_insights_markup(self):
        with urllib.request.urlopen(self.base_url + "/", timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        self.assertIn("predictive-insights-panel", html)
        self.assertIn("/api/v1/forecast?node=", html)
        self.assertIn("Sensor check in progress, status not verified", html)
        self.assertIn("SIMULATION-BASED ML", html)
        self.assertIn("pred-cadence-select", html)
        print("[TEST PASS] Dashboard Predictive Insights panel markup & wiring verified")

    # Verify Wokwi 10s cadence time-lapse vs explicit 30s and 3600s time-bucket resampling modes.
    def test_16_time_bucket_resampling_modes(self):
        node_id = "AQ-NODE-KALYAN-05"
        # Post 18 samples spaced 10s apart (simulating 3 minutes of live Wokwi 10s cadence)
        for i in range(18):
            ph_v = 7.10 + 0.04 * math.sin(i * 0.4)
            tds_v = 145.0 + 4.0 * i
            turb_v = 0.25 + 0.05 * i
            wqi_v, st_v = self._wqi_and_status(ph_v, tds_v, turb_v)
            self.post_json("/api/v1/telemetry", {
                "node": node_id, "event": "ROUTINE_SYNC", "time_sec": 10000 + i * 10,
                "pH": ph_v, "ph": ph_v, "tds": tds_v, "turb": turb_v, "temp": 25.0,
                "wqi": wqi_v, "status": st_v, "valve": "OPEN",
            })

        # 1. Auto / Wokwi Time-Lapse: immediately usable + labels Wokwi time-lapse cadence
        fc_auto = self.get_json(f"/api/v1/forecast?node={node_id}")
        self.assertTrue(fc_auto["available"])
        self.assertEqual(fc_auto["cadence_mode"], "timelapse")
        self.assertIn("time-lapse", fc_auto["cadence_note"].lower())

        # 2. 30s smoothed buckets (18 x 10s = 180s -> 6 buckets of 30s -> runs cleanly)
        fc_30 = self.get_json(f"/api/v1/forecast?node={node_id}&bucket_sec=30")
        self.assertTrue(fc_30["available"])
        self.assertEqual(fc_30["cadence_mode"], "bucketed_timelapse")
        self.assertEqual(fc_30["history_hours"], 6)

        # 3. True 3600s hourly aggregation (180s collapses to 1 hourly bucket -> honestly unavailable)
        fc_3600 = self.get_json(f"/api/v1/forecast?node={node_id}&bucket_sec=3600")
        self.assertFalse(fc_3600["available"])
        self.assertEqual(fc_3600["message"], "forecast unavailable")
        self.assertIn("1/6 buckets collected", fc_3600["reason"])

        # 4. Invalid bucket_sec guard returns HTTP 400
        err_url = self.base_url + f"/api/v1/forecast?node={node_id}&bucket_sec=-5"
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(err_url, timeout=10)
        self.assertEqual(ctx.exception.code, 400)
        print("[TEST PASS] Time-scale bridging (Auto Wokwi time-lapse vs 30s vs 3600s hourly buckets) verified")

    # Verify hardware pH=-1.0 / FAULT sentinel detection and BOOT_SYNC session isolation in serve_model.
    def test_17_hardware_fault_sentinel_and_boot_session_isolation(self):
        bundled_ml = os.path.abspath(os.path.join(os.path.dirname(__file__), "dashboard", "backend", "ml"))
        ext_ml = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "aquatransit-ml", "src"))
        ml_src = bundled_ml if os.path.exists(bundled_ml) else ext_ml
        if os.path.exists(ml_src) and ml_src not in sys.path:
            sys.path.insert(0, ml_src)
        import serve_model

        # Pre-boot normal seed followed by BOOT_SYNC + 6 clean readings + hardware probe fault (-1.0)
        seq = [{"ph": 7.1, "tds": 135.0, "turb": 0.2, "temp": 25.0, "time_sec": i * 5, "event": "TELEMETRY"} for i in range(10)]
        seq.append({"ph": 7.2, "tds": 240.0, "turb": 0.3, "temp": 26.0, "time_sec": 100, "event": "BOOT_SYNC", "status": "SAFE"})
        for i in range(1, 6):
            seq.append({"ph": 7.2, "tds": 242.0, "turb": 0.3, "temp": 26.0, "time_sec": 100 + i * 10, "event": "ROUTINE_SYNC", "status": "SAFE"})

        ok_res = serve_model.analyze_node_readings("AQ-NODE-MUMBAI-01", seq)
        self.assertTrue(ok_res["available"])
        self.assertEqual(ok_res["history_hours"], 6)  # Isolated post-BOOT_SYNC session cleanly
        self.assertFalse(ok_res["fault_suspected"])

        # Open/short-circuit pH hardware sentinel (-1.0, status="FAULT")
        seq_fault = seq + [{"ph": -1.0, "tds": 242.0, "turb": 0.3, "temp": 26.0, "time_sec": 160, "event": "SENSOR_FAULT", "status": "FAULT"}]
        hw_res = serve_model.analyze_node_readings("AQ-NODE-MUMBAI-01", seq_fault)
        self.assertTrue(hw_res["available"])
        self.assertTrue(hw_res["fault_suspected"])
        self.assertEqual(hw_res["operational_state"], "FAULT_CHECK")
        self.assertEqual(hw_res["operational_message"], "Sensor check in progress, status not verified")

        # Explicit ISO timestamp inputs (DatetimeIndex path)
        iso_seq = [
            {"ph": 7.12, "tds": 145.0, "turb": 0.25, "temp": 25.0, "timestamp": f"2025-07-01T{h:02d}:00:00Z"}
            for h in range(8)
        ]
        iso_res = serve_model.analyze_node_readings("AQ-NODE-MUMBAI-01", iso_seq)
        self.assertTrue(iso_res["available"])
        self.assertEqual(iso_res["cadence_mode"], "hourly")
        print("[TEST PASS] Hardware ADC fault sentinel (-1.0/FAULT), BOOT_SYNC & ISO timestamp paths verified")

    # Verify per-node CRI window isolation and thread-safe SHA-256 hash chaining under concurrent POSTs.
    def test_18_per_node_cri_isolation_and_concurrent_hash_chain(self):
        import concurrent.futures
        # Flood Dadar with high delta vs CSMT low delta; verify CSMT CRI stays low (no cross-node leak)
        for tds_v in (120.0, 900.0):
            self.server_mod.calculate_predictive_ml_risk(25.0, tds_v, 0.5, 7.1, node_id="AQ-NODE-DADAR-03")
        cri_csmt, _, lvl_csmt = self.server_mod.calculate_predictive_ml_risk(12.0, 140.0, 0.2, 7.1, node_id="AQ-NODE-CSMT-02")
        self.assertLess(cri_csmt, 20.0)
        self.assertEqual(lvl_csmt, "LOW")

        # Concurrent telemetry ingest across threads must produce strict sequential prev_hash -> sha256_hash linkage
        def _send(idx):
            return self.post_json("/api/v1/telemetry", {
                "node": "AQ-NODE-CSMT-02", "event": "CONCURRENT_TEST", "time_sec": 5000 + idx * 10,
                "pH": 7.15, "ph": 7.15, "tds": 150.0, "turb": 0.3, "temp": 25.0, "wqi": 14.0, "status": "SAFE",
            })

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_send, range(12)))
        self.assertEqual(len({r["sha256_hash"] for r in results}), 12)

        conn = sqlite3.connect(self.server_mod.DB_FILE)
        chain_rows = conn.execute("SELECT id, prev_hash, sha256_hash FROM telemetry ORDER BY id ASC").fetchall()
        conn.close()
        for prev_r, curr_r in zip(chain_rows[:-1], chain_rows[1:]):
            self.assertEqual(curr_r[1], prev_r[2])
        print("[TEST PASS] Per-node CRI window isolation & concurrent SHA-256 hash chain verified")

    # Verify classifyStatus acidic recovery stability, firmware downlink whitespace fix, and per-node UI history.
    def test_19_firmware_safety_and_ui_node_history_fixes(self):
        # 1. Verify dashboard HTML passes ?node= to /api/v1/telemetry/history
        with urllib.request.urlopen(self.base_url + "/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        self.assertIn("/api/v1/telemetry/history?node=${encodeURIComponent(state.activeNode)}", html)

        # 2. Verify main.cpp hysteresis & JSON whitespace fix + diagram.json neutral boot pot_ph
        main_cpp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "main.cpp")
        with open(main_cpp_path, "r", encoding="utf-8") as f:
            cpp_txt = f.read()
        self.assertIn("singleParamSafe && wqi < (75.0 - HYST)", cpp_txt)
        self.assertIn('\\"valve_status\\": \\"INTERLOCKED\\"', cpp_txt)
        self.assertIn('\\"valve_status\\": \\"OPEN\\"', cpp_txt)

        # 3. Verify server returns spaced JSON matching main.cpp parser and keeps valve OPEN on SAFE water
        res = self.post_json("/api/v1/telemetry", {
            "node": "AQ-NODE-DADAR-03", "event": "ROUTINE_SYNC", "time_sec": 7700,
            "pH": 7.12, "ph": 7.12, "tds": 145.0, "turb": 0.25, "temp": 25.0, "wqi": 13.0, "status": "SAFE",
        })
        self.assertEqual(res["valve_status"], "OPEN")
        print("[TEST PASS] Firmware hysteresis fix, downlink JSON compatibility & node history filter verified")

    # Verify Option B cloud bundle completeness (self-contained models, Render URL, slim requirements).
    def test_20_bundled_cloud_ml_deployment_ready(self):
        root_dir = os.path.dirname(os.path.abspath(__file__))
        required = [
            os.path.join(root_dir, "dashboard", "backend", "ml", "serve_model.py"),
            os.path.join(root_dir, "dashboard", "backend", "ml", "wqi.py"),
            os.path.join(root_dir, "dashboard", "backend", "ml", "features.py"),
            os.path.join(root_dir, "dashboard", "backend", "ml", "baselines.py"),
            os.path.join(root_dir, "dashboard", "backend", "ml", "fault_detect.py"),
            os.path.join(root_dir, "dashboard", "backend", "ml", "models", "xgb_forecaster_tuned.joblib"),
            os.path.join(root_dir, "dashboard", "backend", "ml", "models", "fault_rf.joblib"),
        ]
        for p in required:
            self.assertTrue(os.path.exists(p), f"Missing Option B artifact: {p}")

        with open(os.path.join(root_dir, "dashboard", "backend", "requirements.txt"), encoding="utf-8") as f:
            req_txt = f.read()
        for pkg in ("xgboost", "scikit-learn", "joblib", "pandas", "numpy"):
            self.assertIn(pkg, req_txt)
        self.assertNotIn("torch", req_txt)

        with open(os.path.join(root_dir, "src", "main.cpp"), encoding="utf-8") as f:
            cpp_txt = f.read()
        self.assertIn("https://aquatransit-wireless-node-1.onrender.com/api/v1/telemetry", cpp_txt)
        print("[TEST PASS] Option B standalone cloud ML bundle & Render firmware target verified")


if __name__ == "__main__":
    unittest.main(verbosity=2)
