# AquaTransit: Autonomous Edge-Computing IoT SCADA Node & Central Command Center

AquaTransit is a decentralized, edge-computing cyber-physical SCADA system engineered for real-time potable water quality assurance and instantaneous contamination isolation at railway transit hubs.

The system couples an autonomous ESP32 dual-core edge node with a centralized SCADA command center, providing multi-parameter electrochemical analysis, automated sub-10ms solenoid valve fail-safe isolation, and an immutable SHA-256 cryptographic audit ledger compliant with BIS IS 10500:2012 potable water standards.

---

## 1. System Architecture

```
+-----------------------------------------------------------------------------------+
|                            PHYSICAL SENSOR ARRAY                                 |
|   pH Probe (GPIO 34) | TDS Probe (GPIO 35) | Turbidity (GPIO 32) | DS18B20 (33)   |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        ESP32 EDGE CONTROLLER (240MHz)                             |
|  - Cascaded DSP: 21-Sample Median Sort + Exponential Moving Average (alpha = 0.3) |
|  - Analytical Models: Dual-Slope Nernstian pH, ISO 7888 Temp Comp, Quadratic Turb |
|  - Weighted Arithmetic Water Quality Index (WQI) Engine [BIS IS 10500:2012]       |
|  - Automated Hardware Interlock: Direct GPIO 26 trigger to NC Solenoid Valve      |
|  - Standalone Captive Web Portal (192.168.4.1) & In-Browser Web OTA Flasher       |
|  - Non-Volatile Flash (NVS) 50-Record Circular Ring Buffer                        |
+-----------------------------------------+-----------------------------------------+
                                          |  HTTP POST /api/v1/telemetry
                                          v
+-----------------------------------------------------------------------------------+
|                        CENTRAL SCADA COMMAND CENTER                               |
|  - Python Backend: Port 5000, Multi-Threaded HTTP API, SQLite Database            |
|  - Cryptographic Audit: SHA-256 Hash Chaining on Every Ingested Telemetry Block   |
|  - Trackside Diagnostic CLI Terminal: Direct execution of SCADA commands         |
|  - Real-Time Frontend: Midnight Elegance SCADA UI with multi-param sparklines     |
|  - Civic Emergency Dispatch: Instant alert dispatch to health authorities         |
+-----------------------------------------------------------------------------------+
```

---

## 2. Repository Structure

This repository is organized strictly into the edge prototype firmware and the central SCADA dashboard:

```text
aquatransit-wireless-node/
├── src/
│   └── main.cpp                # ESP32 C++ firmware (DSP, WQI, Captive Portal, Solenoid Relay)
├── dashboard/
│   ├── backend/
│   │   ├── server.py           # SCADA backend API, SQLite database, CLI engine & SHA-256 ledger
│   │   └── requirements.txt    # Backend dependencies
│   ├── frontend/
│   │   ├── index.html          # Central SCADA Command Center UI (Midnight Elegance)
│   │   ├── privacy.html        # Privacy policy compliance page
│   │   ├── terms.html          # Terms of operation and fail-safe notices
│   │   └── favicon.svg         # SCADA vector favicon
│   ├── deploy/
│   │   ├── nginx.conf          # Nginx reverse proxy production configuration
│   │   └── Caddyfile           # Caddy reverse proxy configuration
│   └── start_dashboard.bat     # One-click Windows launch script
├── diagram.json                # Wokwi circuit simulation wiring diagram
├── wokwi.toml                  # Wokwi simulation configuration
├── platformio.ini              # PlatformIO environments (esp32dev, hardware, ota)
├── flash.ps1                   # Over-The-Air / Serial firmware flash utility
├── test_system.py              # Automated 12-test validation suite
├── .gitignore                  # Git ignore rules for build artifacts
└── README.md                   # System documentation
```

---

## 3. Hardware Interfacing & Pinout

All analog sensors are mapped strictly to **ADC1** channels to prevent hardware conflicts during active Wi-Fi radio transmission:

| Peripheral | ESP32 GPIO Pin | Signal Type | Function / Specification |
| :--- | :--- | :--- | :--- |
| **Analog pH Probe** | **GPIO 34** (ADC1_CH6) | Analog Input | 0.00 to 14.00 pH range, Dual-Slope Nernst calibration |
| **Analog TDS Probe** | **GPIO 35** (ADC1_CH7) | Analog Input | 0 to 2000 ppm range, ISO 7888 temp compensation |
| **Turbidity Optical Sensor** | **GPIO 32** (ADC1_CH4) | Analog Input | 0 to 100 NTU, quadratic photodiode voltage fitting |
| **Temperature Sensor** | **GPIO 33** (ADC1_CH5) | Digital / 1-Wire | DS18B20 waterproof stainless probe (4.7k pull-up) |
| **Solenoid Relay Driver** | **GPIO 26** | Digital Output | Active-HIGH optocoupled relay to NC brass valve (<10ms trip) |
| **SSD1306 OLED Display (SDA)**| **GPIO 21** | I2C Data | 0.96 inch 128x64 display (Address: 0x3C) |
| **SSD1306 OLED Display (SCL)**| **GPIO 22** | I2C Clock | 0.96 inch 128x64 display (Address: 0x3C) |

---

## 4. Analytical Formulations & Algorithms

### A. Cascaded DSP Noise Filtering
To reject severe 25kV AC catenary electromagnetic interference and ADC jitter, raw voltage samples pass through a cascaded two-stage filter:

1. **21-Sample Median Sort**: Rejects transient voltage spikes and impulse outliers.
   $$\text{V}_{\text{med}} = \text{Median}(x_1, x_2, \dots, x_{21})$$
2. **Exponential Moving Average (EMA)**: Low-pass filter smoothing thermal drift ($\alpha = 0.30$).
   $$\text{V}_{\text{ema}}[k] = \alpha \cdot \text{V}_{\text{med}}[k] + (1 - \alpha) \cdot \text{V}_{\text{ema}}[k-1]$$

### B. Two-Point Dual-Slope Nernstian pH Model
Using $V_7 = 1.650\,\text{V}$ as the isopotential point, acid and alkaline slopes are evaluated separately:
$$\text{pH}(V) = 7.00 + (V - V_7) \cdot S$$
$$S_{\text{acid}} = \frac{7.00 - 4.01}{V_4 - V_7}, \quad S_{\text{alk}} = \frac{10.01 - 7.00}{V_{10} - V_7}$$

### C. ISO 7888 Temperature Compensation
$$\text{f}_{\text{comp}} = 1.0 + 0.0191 \cdot \Delta T + 0.00008 \cdot (\Delta T)^2, \quad \Delta T = T_{\text{meas}} - 25.0$$

### D. Weighted Arithmetic Water Quality Index (WQI)
$$\text{WQI} = \frac{\sum (q_i \cdot w_i)}{\sum w_i}$$
* **WQI < 50**: Potable / Safe (Valve open, Green status)
* **50 <= WQI < 75**: Cautious / Advisory (Valve open, Amber warning)
* **WQI >= 75**: Contaminated / Unsafe (Automated hardware interlock trips valve shut in <10ms, Red alert)

---

## 5. Getting Started

### Prerequisites
* Python 3.9+
* PlatformIO Core (CLI) or VS Code with the PlatformIO and Wokwi extensions
* Git

### A. Running the Central SCADA Command Center
1. Navigate to the dashboard backend folder:
   ```powershell
   cd dashboard/backend
   ```
2. Start the SCADA server:
   ```powershell
   python server.py
   ```
   Or double-click `dashboard/start_dashboard.bat`.
3. Open your browser and navigate to:
   ```text
   http://localhost:5000
   ```
   The dashboard displays live node status, real-time multi-parameter sparklines, solenoid valve interlocks, the trackside diagnostic CLI terminal, and the cryptographic audit ledger.

### B. Building & Flashing the Edge Prototype Firmware
1. Build the firmware binary:
   ```powershell
   pio run -e esp32dev
   ```
2. For physical hardware with DS18B20 probe:
   ```powershell
   pio run -e hardware --target upload
   ```
3. Over-The-Air (OTA) wireless flashing:
   ```powershell
   pio run -e ota --target upload
   ```

### C. Running Wokwi Circuit Simulation
1. Install the Wokwi extension in VS Code.
2. Open `diagram.json`.
3. Press `F1` and select **Wokwi: Start Simulator**. The ESP32 boots, runs signal conditioning, displays readings on the OLED screen, and activates the web portal.

### D. Running the Automated Validation Test Suite
Execute the comprehensive end-to-end test suite:
```powershell
python test_system.py
```
This tests:
* Static pages (`/`, `/privacy.html`, `/terms.html`, `/favicon.svg`)
* 5-node transit registry and live telemetry endpoints
* Bidirectional SCADA CLI valve lockdown and restore cycles
* Civic emergency alert dispatch pipeline
* DSP median impulse rejection algorithms
* Probe open-circuit fault detection
* Severe contamination interlock trip response
* Simulation-based ML multi-horizon forecast (`GET /api/v1/forecast?node=<id>`), fault check, time-bucket resampling, and standalone cloud bundle

### E. Simulation-Based Predictive ML & Cloud Deployment (Option B)
1. Install backend + lightweight ML inference dependencies (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`):
   ```powershell
   pip install -r dashboard/backend/requirements.txt
   ```
2. Self-contained serving modules and `joblib` models live inside `dashboard/backend/ml/`.
   *(All ML forecasts and fault diagnostics are strictly **simulation-based** using public USGS river data and injected fault/clogging simulations; `server.py` falls back gracefully to `"forecast unavailable"` if ML packages are omitted.)*
3. Deploy via `Dockerfile` or `render.yaml` to match the firmware cloud endpoint (`https://aquatransit-wireless-node-1.onrender.com/api/v1/telemetry`).

---

## 6. Standards Compliance

* **Potable Water Specifications**: Complies with Bureau of Indian Standards **BIS IS 10500:2012**.
* **Electrical Safety**: Optocoupled galvanic isolation between 3.3V logic and 230V AC / 12V DC solenoid actuators.
* **Tamper-Evident Ledger**: Cryptographic SHA-256 blockchain hash chaining prevents historical record falsification.
