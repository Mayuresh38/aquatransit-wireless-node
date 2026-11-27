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
        dashboard_backend = os.path.abspath(r"c:\Users\asus\OneDrive\Desktop\water_sensor\aquatransit-wireless-node\dashboard\backend")
        if dashboard_backend not in sys.path:
            sys.path.insert(0, dashboard_backend)

        import server
        cls.server_mod = server
        server.PORT = 5055
        server.init_db()

        handler = server.TelemetryHandler
        cls.httpd = server.socketserver.TCPServer(("", server.PORT), handler)
        cls.server_thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.server_thread.start()
        time.sleep(0.5)
        cls.base_url = f"http://localhost:{server.PORT}"
        print(f"[DASHBOARD TEST] Server running on {cls.base_url}")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        print("[DASHBOARD TEST] Server stopped.")

    def get_json(self, path):
        url = self.base_url + path
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode('utf-8'))

    def post_json(self, path, payload):
        url = self.base_url + path
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=3) as resp:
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
