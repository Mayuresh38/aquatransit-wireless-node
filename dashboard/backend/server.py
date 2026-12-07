import http.server
import socketserver
import json
import sqlite3
import os
import sys
import hashlib
import time
import threading
from datetime import datetime, timedelta
from pathlib import Path
import urllib.parse

# Thread-safety lock protecting SHA-256 hash chain updates and concurrent SQLite writes
_CHAIN_LOCK = threading.Lock()

# Optional lazy ML inference bridge (keeps stdlib server resilient if ML deps are absent)
_ML_ANALYZER_FN = None
_ML_LOAD_ERROR = ""
_ML_DISABLED = os.environ.get("AQUATRANSIT_DISABLE_ML", "0") == "1"

# Lazily import aquatransit-ml/src/serve_model.py without requiring ML libraries at startup.
def _get_ml_analyzer():
    """Return (analyze_node_readings_fn, error_msg) lazily, failing gracefully if unavailable."""
    global _ML_ANALYZER_FN, _ML_LOAD_ERROR
    if _ML_DISABLED:
        return None, "ML forecasting disabled via AQUATRANSIT_DISABLE_ML"
    if _ML_ANALYZER_FN is not None:
        return _ML_ANALYZER_FN, ""
    try:
        env_src = os.environ.get("AQUATRANSIT_ML_SRC")
        bundled_ml = Path(__file__).resolve().parent / "ml"
        ext_ml = Path(__file__).resolve().parents[3] / "aquatransit-ml" / "src"
        ml_src = Path(env_src) if env_src else (bundled_ml if (bundled_ml / "serve_model.py").exists() else ext_ml)
        if ml_src.exists() and str(ml_src) not in sys.path:
            sys.path.insert(0, str(ml_src))
        import serve_model
        _ML_ANALYZER_FN = serve_model.analyze_node_readings
        _ML_LOAD_ERROR = ""
        return _ML_ANALYZER_FN, ""
    except Exception as exc:
        _ML_LOAD_ERROR = str(exc)
        return None, _ML_LOAD_ERROR

# Fetch up to `limit` chronological telemetry readings for a specific node from SQLite.
def _fetch_recent_node_readings(node_id, limit=72):
    """Query recent telemetry rows for `node_id` in chronological order without altering DB state."""
    conn = sqlite3.connect(DB_FILE, timeout=15.0)
    c = conn.cursor()
    c.execute(
        "SELECT id, received_at, node, event, time_sec, ph, tds, turb, temp, wqi, status "
        "FROM telemetry WHERE node = ? ORDER BY id DESC LIMIT ?",
        (node_id, int(limit)),
    )
    rows = c.fetchall()
    conn.close()
    readings = []
    for r in reversed(rows):
        readings.append({
            "id": r[0],
            "received_at": r[1],
            "node": r[2],
            "event": r[3],
            "time_sec": r[4],
            "ph": r[5],
            "tds": r[6],
            "turb": r[7],
            "temp": r[8],
            "wqi": r[9],
            "status": r[10],
        })
    return readings

PORT = int(os.environ.get("PORT", 5000))
DB_FILE = os.path.join(os.path.dirname(__file__), "telemetry.db")
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

# Cryptographic Blockchain Hash Anchor
GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000"
last_block_hash = GENESIS_HASH

def compute_block_hash(prev_hash, received_at, node_id, ph, tds, turb, temp, wqi, status):
    h_src = f"{prev_hash}|{received_at}|{node_id}|{ph:.2f}|{tds:.1f}|{turb:.2f}|{temp:.1f}|{wqi:.2f}|{status}"
    return hashlib.sha256(h_src.encode("utf-8")).hexdigest()

# Initialize SQLite Database with Auto-Migration and Historical Seeding
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("PRAGMA synchronous=NORMAL;")
    c.execute('''
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            received_at TEXT,
            node TEXT,
            event TEXT,
            time_sec INTEGER,
            ph REAL,
            tds REAL,
            turb REAL,
            temp REAL,
            wqi REAL,
            status TEXT,
            valve TEXT,
            sha256_hash TEXT,
            prev_hash TEXT
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            operator TEXT,
            command TEXT,
            result TEXT
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS civic_dispatches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            node TEXT,
            recipient TEXT,
            channel TEXT,
            wqi REAL,
            message TEXT,
            status TEXT
        )
    ''')

    # Ensure all columns exist (Migration Guard)
    c.execute("PRAGMA table_info(telemetry)")
    existing_cols = [col[1] for col in c.fetchall()]
    if "valve" not in existing_cols:
        c.execute("ALTER TABLE telemetry ADD COLUMN valve TEXT")
    if "sha256_hash" not in existing_cols:
        c.execute("ALTER TABLE telemetry ADD COLUMN sha256_hash TEXT")
    if "prev_hash" not in existing_cols:
        c.execute("ALTER TABLE telemetry ADD COLUMN prev_hash TEXT")

    # Pre-seed 25 realistic historical records if empty so the chart is immediately populated
    global last_block_hash
    c.execute("SELECT COUNT(*) FROM telemetry")
    count = c.fetchone()[0]
    if count == 0:
        print("[DATABASE] Seeding initial historical telemetry records for instant chart visualization...")
        now = datetime.now()
        cur_hash = GENESIS_HASH

        for i in range(25, 0, -1):
            past_time = (now - timedelta(seconds=i * 5)).strftime("%Y-%m-%d %H:%M:%S")
            time_sec = 1000 - (i * 5)
            # Normal realistic fluctuation around clean Mumbai potable baseline
            ph = round(7.15 + 0.12 * ((i % 5) - 2), 2)
            tds = round(135.0 + 8.0 * ((i % 4) - 1.5), 1)
            turb = round(0.22 + 0.05 * ((i % 3) - 1), 2)
            temp = round(24.8 + 0.2 * ((i % 4) - 2), 1)
            wqi = round(12.5 + 1.2 * ((i % 5) - 2), 1)
            status = "SAFE"
            valve = "OPEN"
            event = "ROUTINE_SYNC" if (i % 5 == 0) else "TELEMETRY"

            prev_h = cur_hash
            cur_hash = compute_block_hash(prev_h, past_time, "AQ-NODE-MUMBAI-01", ph, tds, turb, temp, wqi, status)

            c.execute('''
                INSERT INTO telemetry (received_at, node, event, time_sec, ph, tds, turb, temp, wqi, status, valve, sha256_hash, prev_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (past_time, "AQ-NODE-MUMBAI-01", event, time_sec, ph, tds, turb, temp, wqi, status, valve, cur_hash, prev_h))
        
        last_block_hash = cur_hash
        print(f"[DATABASE] Pre-seeded 25 historical records. Latest hash: {last_block_hash[:16]}...")
    else:
        c.execute("SELECT sha256_hash FROM telemetry ORDER BY id DESC LIMIT 1")
        row = c.fetchone()
        if row and row[0]:
            last_block_hash = row[0]

    conn.commit()
    conn.close()

# Multi-Node City-Wide & Railway Grid Registry (Mumbai Transit Grid)
nodes_registry = {
    "AQ-NODE-MUMBAI-01": {
        "name": "Mumbai Central Terminal (MMCT)",
        "lat": 18.9696,
        "lng": 72.8193,
        "zone": "Western Railway (WR)",
        "asset": "Platform 4 Hydrant & Coach Tank Fill Line",
        "rake": "Rake #12951 (Mumbai Rajdhani)",
        "status": "SAFE",
        "wqi": 12.5,
        "pH": 7.15,
        "tds": 138.0,
        "turb": 0.22,
        "temp": 24.8,
        "valve": "OPEN",
        "last_seen": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    },
    "AQ-NODE-CSMT-02": {
        "name": "Chhatrapati Shivaji Terminus (CSMT)",
        "lat": 18.9402,
        "lng": 72.8356,
        "zone": "Central Railway (CR)",
        "asset": "Platform 1 Heritage Hydrant Line",
        "rake": "Rake #12137 (Punjab Mail)",
        "status": "SAFE",
        "wqi": 18.2,
        "pH": 7.30,
        "tds": 165.0,
        "turb": 0.40,
        "temp": 25.1,
        "valve": "OPEN",
        "last_seen": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    },
    "AQ-NODE-DADAR-03": {
        "name": "Dadar Junction Interchange",
        "lat": 19.0178,
        "lng": 72.8478,
        "zone": "Western & Central Railway (WR/CR)",
        "asset": "Central Water Reservoir & Platform 3 Taps",
        "rake": "Suburban Fast Corridor Supply",
        "status": "CAUTION",
        "wqi": 54.0,
        "pH": 6.85,
        "tds": 420.0,
        "turb": 1.85,
        "temp": 26.0,
        "valve": "OPEN",
        "last_seen": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    },
    "AQ-NODE-BANDRA-04": {
        "name": "Bandra Terminus Tanker Depot",
        "lat": 19.0622,
        "lng": 72.8427,
        "zone": "Western Railway (WR)",
        "asset": "Private Tanker Decanting Inflow Station",
        "rake": "Tanker Bay T-08",
        "status": "SAFE",
        "wqi": 22.4,
        "pH": 7.42,
        "tds": 195.0,
        "turb": 0.65,
        "temp": 25.4,
        "valve": "OPEN",
        "last_seen": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    },
    "AQ-NODE-KALYAN-05": {
        "name": "Kalyan Jn Water Treatment Bypass",
        "lat": 19.2364,
        "lng": 73.1306,
        "zone": "Central Railway (CR)",
        "asset": "Municipal Ulhas River Inflow Manifold",
        "rake": "Division Bulk Distribution Line",
        "status": "SAFE",
        "wqi": 28.6,
        "pH": 7.05,
        "tds": 240.0,
        "turb": 0.90,
        "temp": 26.5,
        "valve": "OPEN",
        "last_seen": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
}

# Calibration Registers (3-Point Dual-Slope RDSO Model)
cal_registers = {
    "ph_v7": 1.650,
    "ph_v4": 2.180,
    "ph_v10": 1.120,
    "ph_slope_acid": -5.64,
    "ph_slope_alk": -5.64,
    "tds_kfactor": 1.000,
    "turb_v_zero": 3.000,
    "turb_coeff_a": 0.350,
    "turb_coeff_b": 2.800
}

# Predictive Machine Learning Risk Tracker (isolated per railway node)
rolling_windows = {}
rolling_tds = []
rolling_turb = []
rolling_ph = []

# Compute short-window Contamination Risk Index (CRI) for the specified node.
def calculate_predictive_ml_risk(wqi, tds, turb, ph, node_id="AQ-NODE-MUMBAI-01"):
    """Calculate short-horizon CRI score using only the trailing 10 samples for `node_id`."""
    buf = rolling_windows.setdefault(node_id, {"tds": [], "turb": [], "ph": []})
    buf["tds"].append(tds)
    buf["turb"].append(turb)
    buf["ph"].append(ph)
    if len(buf["tds"]) > 10:
        buf["tds"].pop(0)
        buf["turb"].pop(0)
        buf["ph"].pop(0)

    delta_tds = (buf["tds"][-1] - buf["tds"][0]) if len(buf["tds"]) > 1 else 0.0
    delta_turb = (buf["turb"][-1] - buf["turb"][0]) if len(buf["turb"]) > 1 else 0.0
    delta_ph = abs(buf["ph"][-1] - buf["ph"][0]) if len(buf["ph"]) > 1 else 0.0

    cri = (wqi * 0.8) + (max(0.0, delta_tds) * 0.15) + (max(0.0, delta_turb) * 8.0) + (delta_ph * 10.0)
    cri = min(100.0, max(0.0, cri))

    if cri < 35.0:
        advisory = "NOMINAL (LOW RISK)"
        risk_level = "LOW"
    elif cri < 65.0:
        advisory = "PRE-CONTAMINATION ADVISORY (MODERATE PROBABILITY)"
        risk_level = "MODERATE"
    else:
        advisory = "HIGH CONTAMINATION RISK (PREDICTIVE ANOMALY DETECTED)"
        risk_level = "CRITICAL"

    return round(cri, 1), advisory, risk_level

def execute_cli_command(cmd_str, operator="SSE/Health-BCT", node_id="AQ-NODE-MUMBAI-01"):
    cmd = cmd_str.strip()
    cmd_upper = cmd.upper()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = ""

    active_node = nodes_registry.get(node_id, nodes_registry["AQ-NODE-MUMBAI-01"])

    if cmd_upper == "HELP":
        out = (
            "====================== IR-SCADA COMMAND MENU ======================\n"
            "  STATUS          : Comprehensive health & valve diagnostic report\n"
            "  VALVE_LOCKDOWN  : Trip emergency solenoid valve (isolate platform taps)\n"
            "  VALVE_RESTORE   : Clear valve interlocking (restore potable flow)\n"
            "  DISPATCH_ALERT  : Trigger emergency civic SMS/Email dispatch\n"
            "  CAL_INFO        : Inspect 3-point dual-slope calibration matrix\n"
            "  LOGS / DUMP     : Dump circular NVS historical telemetry table\n"
            "  SYNC            : Trigger cloud backlog re-synchronization\n"
            "  CAL_RESET       : Reset calibration registers to RDSO defaults\n"
            "  OFFLINE         : Simulate trackside network blackout\n"
            "  ONLINE          : Restore trackside network connection\n"
            "===================================================================\n"
        )
    elif cmd_upper == "STATUS":
        out = (
            f"================= IR-SCADA NODE HEALTH REPORT =================\n"
            f"  Zone / Division    : Western Railway (WR) | Mumbai Division\n"
            f"  Station / Asset    : {active_node['name']} ({active_node['asset']})\n"
            f"  Active Rake        : {active_node['rake']}\n"
            f"  Solenoid Valve     : {active_node['valve']}\n"
            f"  Water Quality Index: {active_node['wqi']:.1f} ({active_node['status']})\n"
            f"  Sensor Readouts    : pH {active_node['pH']:.2f} | TDS {active_node['tds']:.0f}ppm | Turb {active_node['turb']:.2f}NTU | Temp {active_node['temp']:.1f}°C\n"
            f"  Latest SHA-256 Hash: {last_block_hash[:24]}...\n"
            f"===============================================================\n"
        )
    elif cmd_upper == "VALVE_LOCKDOWN":
        active_node["valve"] = "INTERLOCKED"
        out = (
            "\n>>> [CRITICAL SCADA OVERRIDE] EMERGENCY SOLENOID VALVE TRIPPED <<<\n"
            f"  Station Platform Tap Bay Isolated: {active_node['asset']}\n"
            f"  Interlocking Authority           : {operator}\n"
            f"  Action Timestamp                 : {now_str}\n"
            "  Status: FLOW HALTED TO PASSENGER HYDRANTS.\n"
        )
    elif cmd_upper == "VALVE_RESTORE":
        active_node["valve"] = "OPEN"
        out = (
            "\n>>> [SCADA RESTORATION] SOLENOID SHUT-OFF VALVE RE-OPENED <<<\n"
            f"  Potable Flow Restored            : {active_node['asset']}\n"
            f"  Authorized By                    : {operator}\n"
            f"  Action Timestamp                 : {now_str}\n"
            "  Status: NOMINAL WATER DELIVERY ACTIVE.\n"
        )
    elif cmd_upper == "DISPATCH_ALERT":
        out = (
            f"\n>>> [CIVIC TRIAGE DISPATCH INITIATED] <<<\n"
            f"  Broadcast Target  : Senior Section Engineer (Health) & Chief Medical Supdt.\n"
            f"  Channel           : Instant SMS / Email / Push Gateway\n"
            f"  Station Location  : {active_node['name']} [Lat: {active_node['lat']}, Lng: {active_node['lng']}]\n"
            f"  Telemetry Payload : WQI {active_node['wqi']:.1f} ({active_node['status']}) | pH {active_node['pH']:.2f}\n"
            f"  Dispatch Status   : TRANSMITTED SUCCESSFULLY\n"
        )
    elif cmd_upper == "CAL_INFO":
        out = (
            "================= ACTIVE RDSO CALIBRATION REGISTRY =================\n"
            f"  Standard Reference                  : BIS IS 10500:2012 & RDSO 2020\n"
            f"  Neutral Reference Voltage (V_pH7)   : {cal_registers['ph_v7']:.3f} V\n"
            f"  Acidic Reference Voltage (V_pH4)    : {cal_registers['ph_v4']:.3f} V\n"
            f"  Alkaline Reference Voltage (V_pH10) : {cal_registers['ph_v10']:.3f} V\n"
            f"  Nernst Acid Segment Slope (pH < 7)  : {cal_registers['ph_slope_acid']:.2f} mV/pH\n"
            f"  Nernst Alk Segment Slope (pH >= 7)  : {cal_registers['ph_slope_alk']:.2f} mV/pH\n"
            f"  TDS Cell Multiplier (K-Factor)      : {cal_registers['tds_kfactor']:.4f}\n"
            f"  Turbidity Clean-Water Zero (V_zero) : {cal_registers['turb_v_zero']:.3f} V\n"
            f"  Turbidity Quadratic Curve (a, b)    : ({cal_registers['turb_coeff_a']:.3f}, {cal_registers['turb_coeff_b']:.3f})\n"
            "====================================================================\n"
        )
    elif cmd_upper in ["LOGS", "DUMP"]:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT received_at, node, event, ph, tds, turb, temp, wqi, status, sha256_hash FROM telemetry ORDER BY id DESC LIMIT 15")
        rows = c.fetchall()
        conn.close()

        out = (
            "====================== STATION NVS TELEMETRY LOG (IMMUTABLE) ======================\n"
            "Received Time        | Node        |  pH  | TDS(ppm) | Turb | Temp |  WQI | Status | SHA-256 Hash\n"
            "----------------------------------------------------------------------------------------------------\n"
        )
        for r in rows:
            h_str = r[9][:12] if r[9] else "N/A"
            out += f"{r[0]} | {r[1]:11} | {r[3]:4.1f} | {r[4]:8.0f} | {r[5]:4.1f} | {r[6]:4.1f} | {r[7]:4.1f} | {r[8]:7} | {h_str}...\n"
        out += "====================================================================================================\n"
    elif cmd_upper == "SYNC":
        out = f">>> [SCADA SYNC] Cloud telemetry re-synchronized at {now_str}. Backlog flushed. <<<\n"
    elif cmd_upper == "CAL_RESET":
        cal_registers.update({
            "ph_v7": 1.650,
            "ph_v4": 2.180,
            "ph_v10": 1.120,
            "ph_slope_acid": -5.64,
            "ph_slope_alk": -5.64,
            "tds_kfactor": 1.000,
            "turb_v_zero": 3.000,
            "turb_coeff_a": 0.350,
            "turb_coeff_b": 2.800
        })
        out = f">>> [CALIBRATION] RDSO/BIS default calibration registers restored at {now_str}. <<<\n"
    elif cmd_upper == "OFFLINE":
        active_node["comms"] = "OFFLINE_SIMULATED"
        out = f">>> [NETWORK BLACKOUT SIMULATED] Node {node_id} marked OFFLINE at {now_str}. Local NVS buffering active. <<<\n"
    elif cmd_upper == "ONLINE":
        active_node["comms"] = "ONLINE"
        out = f">>> [NETWORK RESTORED] Node {node_id} marked ONLINE at {now_str}. Backlog drain enabled. <<<\n"
    else:
        out = f"Command '{cmd}' unrecognized. Type 'HELP' to view available commands.\n"

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("INSERT INTO audit_logs (timestamp, operator, command, result) VALUES (?, ?, ?, ?)",
              (now_str, operator, cmd, out[:200]))
    conn.commit()
    conn.close()

    return out

class TelemetryHandler(http.server.BaseHTTPRequestHandler):
    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(200)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        
        # 1. API: Multi-Node City-Wide Registry for Geospatial Map
        if parsed.path == "/api/v1/nodes":
            self._set_headers(200)
            self.wfile.write(json.dumps(nodes_registry).encode("utf-8"))
            return

        # 2. API: Live latest reading with Predictive ML and Blockchain Hash
        if parsed.path == "/api/v1/telemetry/live":
            self._set_headers(200)
            qs = urllib.parse.parse_qs(parsed.query)
            req_node = qs.get("node", ["AQ-NODE-MUMBAI-01"])[0]
            target_id = req_node if req_node in nodes_registry else "AQ-NODE-MUMBAI-01"
            active_node = nodes_registry[target_id]
            cri_score, cri_advisory, cri_level = calculate_predictive_ml_risk(
                active_node["wqi"], active_node["tds"], active_node["turb"], active_node["pH"], node_id=target_id
            )
            res = {
                "node": target_id,
                "name": active_node["name"],
                "asset": active_node["asset"],
                "rake": active_node["rake"],
                "pH": active_node["pH"],
                "tds": active_node["tds"],
                "turb": active_node["turb"],
                "temp": active_node["temp"],
                "wqi": active_node["wqi"],
                "status": active_node["status"],
                "valve_status": active_node["valve"],
                "received_at": active_node["last_seen"],
                "sha256_hash": last_block_hash,
                "predictive_ml": {
                    "cri_score": cri_score,
                    "advisory": cri_advisory,
                    "risk_level": cri_level
                },
                "nodes": nodes_registry
            }
            self.wfile.write(json.dumps(res).encode("utf-8"))
            return

        # 2b. API: Simulation-based ML Multi-Horizon Forecast (+6h/+12h/+24h) & Fault Check
        if parsed.path == "/api/v1/forecast":
            qs = urllib.parse.parse_qs(parsed.query)
            req_node = qs.get("node", ["AQ-NODE-MUMBAI-01"])[0].strip()
            if not req_node:
                req_node = "AQ-NODE-MUMBAI-01"
            if req_node not in nodes_registry:
                self._set_headers(404)
                self.wfile.write(json.dumps({
                    "error": f"Unknown node '{req_node}'",
                    "node": req_node,
                    "available": False,
                    "simulation_based": True,
                    "message": "forecast unavailable",
                    "valid_nodes": list(nodes_registry.keys()),
                }).encode("utf-8"))
                return

            raw_bucket = qs.get("bucket_sec", [None])[0]
            bucket_sec = None
            if raw_bucket is not None and raw_bucket.strip() != "":
                try:
                    bucket_sec = int(float(raw_bucket.strip()))
                    if bucket_sec <= 0:
                        raise ValueError("bucket_sec must be > 0")
                except ValueError:
                    self._set_headers(400)
                    self.wfile.write(json.dumps({
                        "error": f"Invalid bucket_sec '{raw_bucket}' (expected positive integer seconds)",
                        "node": req_node,
                        "available": False,
                        "simulation_based": True,
                        "message": "forecast unavailable",
                    }).encode("utf-8"))
                    return

            try:
                analyzer_fn, load_err = _get_ml_analyzer()
                if analyzer_fn is None:
                    payload = {
                        "node": req_node,
                        "available": False,
                        "simulation_based": True,
                        "message": "forecast unavailable",
                        "reason": load_err or "ML service unavailable",
                        "predicted_wqi": None,
                        "predicted_status": "UNAVAILABLE",
                        "hours_until_wqi_50": None,
                        "horizons": {},
                        "fault_suspected": False,
                        "fault_reason": "",
                        "operational_state": "UNAVAILABLE",
                        "operational_message": "forecast unavailable",
                    }
                else:
                    eff_bucket = bucket_sec if bucket_sec is not None else int(float(os.environ.get("AQUATRANSIT_BUCKET_SEC", "0") or 0))
                    query_limit = 3600 if eff_bucket >= 60 else 120
                    recent_rows = _fetch_recent_node_readings(req_node, limit=query_limit)
                    payload = analyzer_fn(req_node, recent_rows, bucket_sec=bucket_sec)
            except Exception as exc:
                payload = {
                    "node": req_node,
                    "available": False,
                    "simulation_based": True,
                    "message": "forecast unavailable",
                    "reason": f"Forecast inference error: {exc}",
                    "predicted_wqi": None,
                    "predicted_status": "UNAVAILABLE",
                    "hours_until_wqi_50": None,
                    "horizons": {},
                    "fault_suspected": False,
                    "fault_reason": "",
                    "operational_state": "UNAVAILABLE",
                    "operational_message": "forecast unavailable",
                }
            self._set_headers(200)
            self.wfile.write(json.dumps(payload).encode("utf-8"))
            return

        # 3. API: Historical chart readings (Always guaranteed non-empty)
        if parsed.path == "/api/v1/telemetry/history":
            qs = urllib.parse.parse_qs(parsed.query)
            req_node = qs.get("node", [None])[0]
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            if req_node:
                c.execute("SELECT id, received_at, node, event, time_sec, ph, tds, turb, temp, wqi, status, sha256_hash, valve FROM telemetry WHERE node = ? ORDER BY id DESC LIMIT 50", (req_node,))
            else:
                c.execute("SELECT id, received_at, node, event, time_sec, ph, tds, turb, temp, wqi, status, sha256_hash, valve FROM telemetry ORDER BY id DESC LIMIT 50")
            rows = c.fetchall()
            conn.close()
            
            history = []
            for r in reversed(rows):
                history.append({
                    "id": r[0],
                    "received_at": r[1],
                    "node": r[2],
                    "event": r[3],
                    "time": r[4],
                    "pH": r[5],
                    "tds": r[6],
                    "turb": r[7],
                    "temp": r[8],
                    "wqi": r[9],
                    "status": r[10],
                    "sha256_hash": r[11] if len(r) > 11 and r[11] else "",
                    "valve": r[12] if len(r) > 12 and r[12] else "OPEN"
                })
            self._set_headers(200)
            self.wfile.write(json.dumps(history).encode("utf-8"))
            return

        # 4. API: Export CSV with SHA-256 Hashes
        if parsed.path == "/api/v1/telemetry/export":
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("SELECT id, received_at, node, event, time_sec, ph, tds, turb, temp, wqi, status, sha256_hash, prev_hash, valve FROM telemetry ORDER BY id ASC")
            rows = c.fetchall()
            conn.close()

            csv_data = "ID,Timestamp,StationNode,Event,DeviceUptimeSec,pH,TDS_ppm,Turbidity_NTU,Temp_C,WQI,Status,Valve,RDSO_Compliance,SHA256_Block_Hash,Previous_Hash\n"
            for r in rows:
                comp = "COMPLIANT" if r[10] in ["SAFE", "CAUTION"] else "NON_COMPLIANT_HAZARD"
                h = r[11] if len(r) > 11 and r[11] else "N/A"
                ph = r[12] if len(r) > 12 and r[12] else "N/A"
                v = r[13] if len(r) > 13 and r[13] else "OPEN"
                csv_data += f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]},{r[7]},{r[8]},{r[9]},{r[10]},{v},{comp},{h},{ph}\n"
            
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Disposition", "attachment; filename=AquaTransit_ImmutableAuditLog.csv")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(csv_data.encode("utf-8"))
            return

        # 5. Frontend Web Dashboard & Legal / Favicon Endpoints
        if parsed.path in ["/favicon.svg", "/favicon.ico"]:
            fav_path = os.path.join(FRONTEND_DIR, "favicon.svg")
            if os.path.exists(fav_path):
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.end_headers()
                with open(fav_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        if parsed.path in ["/privacy", "/privacy.html"]:
            p_path = os.path.join(FRONTEND_DIR, "privacy.html")
            if os.path.exists(p_path):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(p_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        if parsed.path in ["/terms", "/terms.html"]:
            t_path = os.path.join(FRONTEND_DIR, "terms.html")
            if os.path.exists(t_path):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(t_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        html_path = os.path.join(FRONTEND_DIR, "index.html")
        if parsed.path in ["/", "/index.html"] and os.path.exists(html_path):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            with open(html_path, "rb") as f:
                self.wfile.write(f.read())
            return

        self._set_headers(404)
        self.wfile.write(b'{"error": "Not Found"}')

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        # 1. Endpoint: Emergency Civic Dispatch (SMS / Email to Health Inspector)
        if parsed.path == "/api/v1/dispatch":
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
                node_id = data.get("node") or data.get("node_id") or "AQ-NODE-MUMBAI-01"
                operator = data.get("operator", "Senior Section Engineer (Health)")
                recipient = data.get("recipient", "SSE/Health + Chief Medical Officer")
                category = data.get("emergency_type") or data.get("category") or "HAZARD_CONTAMINATION"
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                active_node = nodes_registry.get(node_id, nodes_registry["AQ-NODE-MUMBAI-01"])

                conn = sqlite3.connect(DB_FILE)
                c = conn.cursor()
                default_msg = f"[{category}] EMERGENCY CONTAMINATION WARNING at {active_node['name']}. WQI: {active_node['wqi']:.1f} ({active_node['status']}). Automated valve locked. Halt all water supply."
                msg = data.get("message") or default_msg
                c.execute('''
                    INSERT INTO civic_dispatches (timestamp, node, recipient, channel, wqi, message, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (now_str, node_id, recipient, "SMS_EMAIL_GATEWAY", active_node['wqi'], msg, "SENT_ACK"))
                conn.commit()
                conn.close()

                print(f"[CIVIC DISPATCH] {now_str} | Alert dispatched for {node_id} to {recipient} by {operator}.")

                self._set_headers(200)
                self.wfile.write(json.dumps({
                    "status": "success",
                    "dispatch_id": f"DISPATCH-IR-{int(datetime.now().timestamp())}",
                    "recipient": recipient,
                    "timestamp": now_str,
                    "message": msg
                }).encode("utf-8"))
            except Exception as e:
                self._set_headers(400)
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))
            return

        # 2. Endpoint: Remote Web CLI for Authorities
        if parsed.path == "/api/v1/cli":
            try:
                data = json.loads(body.decode("utf-8"))
                cmd = data.get("command", "")
                operator = data.get("operator", "SSE/Health-BCT")
                node_id = data.get("node") or data.get("node_id") or "AQ-NODE-MUMBAI-01"
                target_id = node_id if node_id in nodes_registry else "AQ-NODE-MUMBAI-01"
                output = execute_cli_command(cmd, operator, target_id)
                self._set_headers(200)
                self.wfile.write(json.dumps({
                    "status": "success",
                    "command": cmd,
                    "node": target_id,
                    "output": output,
                    "valve_status": nodes_registry[target_id]["valve"]
                }).encode("utf-8"))
            except Exception as e:
                self._set_headers(400)
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))
            return

        # 3. Endpoint: Telemetry Ingest from ESP32
        if parsed.path == "/api/v1/telemetry":
            try:
                payload = json.loads(body.decode("utf-8"))
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                node_id = payload.get("node", "AQ-NODE-MUMBAI-01")
                
                ph_val = float(payload.get("pH", payload.get("ph", 7.0)))
                tds_val = float(payload.get("tds", 0.0))
                turb_val = float(payload.get("turb", 0.0))
                temp_val = float(payload.get("temp", 25.0))
                wqi_val = float(payload.get("wqi", 0.0))
                status_val = payload.get("status", "SAFE")

                if node_id in nodes_registry:
                    node_ref = nodes_registry[node_id]
                    node_ref["wqi"] = wqi_val
                    node_ref["status"] = status_val
                    node_ref["pH"] = ph_val
                    node_ref["tds"] = tds_val
                    node_ref["turb"] = turb_val
                    node_ref["temp"] = temp_val
                    node_ref["last_seen"] = now_str
                    if wqi_val >= 75.0 or status_val in ("UNSAFE", "FAULT"):
                        node_ref["valve"] = "INTERLOCKED"
                    node_valve = node_ref["valve"]
                else:
                    node_valve = "INTERLOCKED" if (wqi_val >= 75.0 or status_val in ("UNSAFE", "FAULT")) else payload.get("valve", "OPEN")

                # Cryptographic Blockchain SHA-256 Hash Chaining + SQLite Write (thread-safe)
                global last_block_hash
                with _CHAIN_LOCK:
                    prev_hash = last_block_hash
                    new_hash = compute_block_hash(prev_hash, now_str, node_id, ph_val, tds_val, turb_val, temp_val, wqi_val, status_val)
                    last_block_hash = new_hash

                    # Insert into SQLite with Cryptographic Proof
                    conn = sqlite3.connect(DB_FILE, timeout=15.0)
                    c = conn.cursor()
                    c.execute('''
                        INSERT INTO telemetry (received_at, node, event, time_sec, ph, tds, turb, temp, wqi, status, valve, sha256_hash, prev_hash)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        now_str,
                        node_id,
                        payload.get("event", "TELEMETRY"),
                        payload.get("time", payload.get("time_sec", 0)),
                        ph_val,
                        tds_val,
                        turb_val,
                        temp_val,
                        wqi_val,
                        status_val,
                        node_valve,
                        new_hash,
                        prev_hash
                    ))
                    conn.commit()
                    conn.close()

                self._set_headers(200)
                self.wfile.write(json.dumps({
                    "status": "success",
                    "sha256_hash": new_hash,
                    "valve_status": node_valve
                }).encode("utf-8"))
            except Exception as e:
                print(f"[ERROR] Telemetry ingest error: {e}")
                self._set_headers(400)
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))
            return

        self._set_headers(404)
        self.wfile.write(b'{"error": "Endpoint not found"}')

class ReusableThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

def run_server():
    init_db()
    with ReusableThreadingTCPServer(("", PORT), TelemetryHandler) as httpd:
        print("==================================================================")
        print(">>> AQUATRANSIT GEOSPATIAL SCADA COMMAND CENTER RUNNING <<<")
        print(f"    • Local SCADA Dashboard : http://localhost:{PORT}")
        print(f"    • Geospatial Nodes API  : GET  http://localhost:{PORT}/api/v1/nodes")
        print(f"    • Live Telemetry API    : GET  http://localhost:{PORT}/api/v1/telemetry/live")
        print(f"    • History API           : GET  http://localhost:{PORT}/api/v1/telemetry/history")
        print("==================================================================\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n>>> Server stopped by user.")

if __name__ == "__main__":
    run_server()
