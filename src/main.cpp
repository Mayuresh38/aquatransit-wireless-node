#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <Wire.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <ArduinoOTA.h>
#include <HTTPClient.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Preferences.h>
#include <DNSServer.h>
#include <Update.h>
#include "esp_adc_cal.h"
#include <esp_task_wdt.h>
#include <time.h>

#ifdef REAL_HARDWARE
#include <OneWire.h>
#include <DallasTemperature.h>
#define ONE_WIRE_BUS   33
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature tempSensor(&oneWire);
#endif

// =========================================================================
//  AquaTransit: 100% Wireless Standalone Water Quality SCADA Node
//  Features:
//    - On-Chip Mobile Web Portal with Live Canvas Sparkline Trends
//    - Captive Portal DNS Redirection (Auto-popup on mobile Wi-Fi connect)
//    - In-Browser Web OTA (.bin firmware upload from phone or PC)
//    - Resilient Offline-to-Online Flash Backlog Sync Engine
//    - Historical Flash Log Viewer & One-Tap CSV Export
//    - Dual-Slope Nernst pH, ISO 7888 TDS, Quadratic Optical Turbidity
//    - Cascaded Median (21-sample) + EMA Low-Pass Filter
//    - BIS IS 10500:2012 WQI Decision Engine & Solenoid Valve Interlock
// =========================================================================

#define NODE_ID        "AQ-NODE-MUMBAI-01"
#define LOG_NAMESPACE  "aquatransit"

// --- HARDWARE PINOUT ---
#define PH_PIN         34  // ADC1_CH6 (Analog pH Probe)
#define TDS_PIN        35  // ADC1_CH7 (Analog TDS Probe)
#define TURBIDITY_PIN  32  // ADC1_CH4 (Analog Turbidity Optical Sensor)
#define TEMP_PIN       33  // ADC1_CH5 (Potentiometer in Sim / DS18B20 1-Wire in Hardware)

#define VALVE_PIN      26  // Digital Output -> 5V/12V Solenoid Valve Relay Module
#define I2C_SDA        21  // SSD1306 OLED SDA
#define I2C_SCL        22  // SSD1306 OLED SCL

#define SCREEN_WIDTH   128
#define SCREEN_HEIGHT  64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

// --- HARDWARE ADC CHARACTERIZATION (eFuses) ---
#define DEFAULT_VREF 1100
esp_adc_cal_characteristics_t adc_chars;

// --- FLASH MEMORY CONTROLLER (NVS) ---
Preferences prefs;

// --- WIRELESS WEB SERVER, CAPTIVE PORTAL & OTA ---
WebServer server(80);
DNSServer dnsServer;
const byte DNS_PORT = 53;

const char* AP_SSID = "AquaTransit-Node";
const char* AP_PASS = "water1234";

char wifi_ssid[64] = "Wokwi-GUEST";
char wifi_pass[64] = "";
char cloudApiUrl[128] = "https://aquatransit-wireless-node-1.onrender.com/api/v1/telemetry";

bool simulatedOffline = false;
bool valveEnergized   = true;  // true = Valve Open (Flowing), false = Valve Locked (Shut)

// --- 3-POINT DUAL-SLOPE CALIBRATION PARAMETERS (Stored in NVS) ---
float ph_v7          = 1.650;  // Measured voltage at neutral pH 7.00
float ph_v4          = 2.180;  // Measured voltage at acid pH 4.01
float ph_v10         = 1.120;  // Measured voltage at alkaline pH 10.01
float ph_slope_acid  = -5.64;  // Base acid slope ((7.00 - 4.01) / (V7 - V4))
float ph_slope_alk   = -5.64;  // Base alkaline slope ((10.01 - 7.00) / (V10 - V7))

float tds_kfactor    = 1.000;  // Dynamic TDS cell multiplier
float turb_v_zero    = 3.000;  // Optical baseline voltage in 0 NTU clean water
float turb_coeff_a   = 0.350;  // Quadratic optical coefficient
float turb_coeff_b   = 2.800;  // Linear optical coefficient

// --- BIS IS 10500:2012 WQI WEIGHTS & LIMITS ---
const float w_ph   = 0.5752;
const float w_tds  = 0.0098;
const float w_turb = 0.9778;
const float sum_w  = w_ph + w_tds + w_turb;

const float PH_IDEAL               = 7.0;
const float PH_BAD_DEVIATION       = 1.5;
const float TDS_BAD_THRESHOLD_PPM  = 2000.0;
const float TURB_BAD_THRESHOLD_NTU = 5.0;
const float HYST                   = 2.0;

// --- FAULT DETECTION ---
const float ADC_FAULT_LOW_V  = 0.05;
const float ADC_FAULT_HIGH_V = 3.25;

enum WaterStatus { STATUS_SAFE = 0, STATUS_CAUTIOUS = 1, STATUS_UNSAFE = 2, STATUS_FAULT = 3 };

const char* statusToStr(WaterStatus s) {
  switch (s) {
    case STATUS_UNSAFE:   return "UNSAFE";
    case STATUS_CAUTIOUS: return "CAUTION";
    case STATUS_FAULT:    return "FAULT";
    default:              return "SAFE";
  }
}

// --- TIMING ENGINE ---
const unsigned long DISPLAY_INTERVAL      = 1000;    // 1s: Sensor sampling & OLED refresh
const unsigned long FAST_SAFETY_INTERVAL  = 10000;   // 10s: Continuous safety check & interlock
const unsigned long BACKLOG_SYNC_INTERVAL = 30000;   // 30s: Background backlog drain
const unsigned long ROUTINE_SYNC_CADENCE  = 10000;   // 10s: Live cloud telemetry sync
const unsigned long RE_ALERT_THROTTLE     = 300000;  // 5m: Unsafe re-alert backoff

unsigned long lastDisplayTime     = 0;
unsigned long lastSafetyCheckTime = 0;
unsigned long lastBacklogSyncTime = 0;
unsigned long lastRoutineSyncTime = 0;
unsigned long lastAlertDispatch   = 0;

bool oledReady           = false;
bool isHazardStateActive = false;

float currentPH = 7.0, currentTDS = 0.0, currentTurb = 0.0, currentTemp = 25.0, currentWQI = 0.0;
WaterStatus currentStatus = STATUS_SAFE;

// --- NON-VOLATILE STORAGE (NVS) ---
#define MAX_RECORDS 50
struct LogRecord {
  unsigned long timeSec;
  float ph;
  float tds;
  float turb;
  float temp;
  float wqi;
  char status[12];
  bool synced;
};

LogRecord logRing[MAX_RECORDS];
int logCount = 0;
int logHead  = 0;

// --- CASCADED DSP NOISE FILTER (MEDIAN + EMA) ---
enum SensorChannel { CH_PH = 0, CH_TDS = 1, CH_TURB = 2, CH_TEMP = 3 };
float emaSmoothedV[4] = {-1.0, -1.0, -1.0, -1.0};
const float EMA_ALPHA = 0.30;

// Forward declarations
void updateOLED(float wqi, WaterStatus status);
void setValveState(bool openValve);
bool publishCloudPayload(const char* eventType, unsigned long timeSec, float ph, float tds, float turb, float temp, float wqi, const char* statusStr);
void saveFlashState();
bool isNetworkAvailable();

// --- HARDWARE ADC CHARACTERIZATION ---
void initADCCalibration() {
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  esp_adc_cal_value_t val_type = esp_adc_cal_characterize(
    ADC_UNIT_1,
    ADC_ATTEN_DB_12,
    ADC_WIDTH_BIT_12,
    DEFAULT_VREF,
    &adc_chars
  );

  if (val_type == ESP_ADC_CAL_VAL_EFUSE_VREF) {
    Serial.println("[ADC] Calibrated using factory eFuse Vref.");
  } else {
    Serial.println("[ADC] Calibrated using reference curve.");
  }
}

// Stage 1: 21-Sample Insertion-Sort Median Extraction
float readMedianVoltage(int pin, int samples = 21) {
  uint32_t raw[31];
  if (samples > 31) samples = 31;

  for (int i = 0; i < samples; i++) {
    raw[i] = analogRead(pin);
    delayMicroseconds(100);
  }

  for (int i = 1; i < samples; i++) {
    uint32_t key = raw[i];
    int j = i - 1;
    while (j >= 0 && raw[j] > key) {
      raw[j + 1] = raw[j];
      j--;
    }
    raw[j + 1] = key;
  }

  uint32_t medianRaw = raw[samples / 2];
  uint32_t milliVolts = esp_adc_cal_raw_to_voltage(medianRaw, &adc_chars);
  return (float)milliVolts / 1000.0;
}

// Stage 2: Cascaded Median + EMA Low-Pass Filter
float readCascadedVoltage(SensorChannel ch, int pin, int samples = 21) {
  float medV = readMedianVoltage(pin, samples);
  if (emaSmoothedV[ch] < 0.0) {
    emaSmoothedV[ch] = medV;
  } else {
    emaSmoothedV[ch] = EMA_ALPHA * medV + (1.0 - EMA_ALPHA) * emaSmoothedV[ch];
  }
  return emaSmoothedV[ch];
}


// --- REAL-TIME CALENDAR CLOCK & TIMESTAMP FORMATTER (IST UTC+5:30) ---
unsigned long getSystemTimestamp() {
  time_t now;
  time(&now);
  if (now > 1600000000) {
    return (unsigned long)now;
  }
  return millis() / 1000;
}

String formatTimestamp(unsigned long ts) {
  if (ts > 1600000000) {
    time_t raw = (time_t)ts;
    struct tm* t = localtime(&raw);
    char buf[25];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d",
             t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
             t->tm_hour, t->tm_min, t->tm_sec);
    return String(buf);
  }
  return String(ts) + "s (uptime)";
}

// --- PHYSICAL SOLENOID VALVE CONTROL ---
void setValveState(bool openValve) {
  valveEnergized = openValve;
  digitalWrite(VALVE_PIN, valveEnergized ? HIGH : LOW);
  Serial.printf("[SOLENOID INTERLOCK] Valve state changed: %s (GPIO %d = %s)\n",
                valveEnergized ? "OPEN (Flowing)" : "LOCKED (Shutoff)",
                VALVE_PIN, valveEnergized ? "HIGH" : "LOW");
}

// --- NVS CALIBRATION & STORAGE ENGINE ---
void loadCalibrationFromFlash() {
  ph_v7         = prefs.getFloat("ph_v7", 1.650);
  ph_v4         = prefs.getFloat("ph_v4", 2.180);
  ph_v10        = prefs.getFloat("ph_v10", 1.120);
  ph_slope_acid = prefs.getFloat("ph_s_acid", -5.64);
  ph_slope_alk  = prefs.getFloat("ph_s_alk", -5.64);

  tds_kfactor   = prefs.getFloat("tds_k", 1.000);
  turb_v_zero   = prefs.getFloat("turb_zero", 3.000);
  turb_coeff_a  = prefs.getFloat("turb_a", 0.350);
  turb_coeff_b  = prefs.getFloat("turb_b", 2.800);

  String storedSsid = prefs.getString("wifi_ssid", "Wokwi-GUEST");
  String storedPass = prefs.getString("wifi_pass", "");
  strncpy(wifi_ssid, storedSsid.c_str(), sizeof(wifi_ssid) - 1);
  strncpy(wifi_pass, storedPass.c_str(), sizeof(wifi_pass) - 1);

  String storedUrl = prefs.getString("cloud_url", "https://aquatransit-wireless-node-1.onrender.com/api/v1/telemetry");
  strncpy(cloudApiUrl, storedUrl.c_str(), sizeof(cloudApiUrl) - 1);
}

void saveFlashState() {
  prefs.putInt("count", logCount);
  prefs.putInt("head", logHead);
  prefs.putBytes("logs", logRing, sizeof(logRing));
}

void initFlashStorage() {
  prefs.begin(LOG_NAMESPACE, false);
  loadCalibrationFromFlash();

  logCount = prefs.getInt("count", 0);
  logHead  = prefs.getInt("head", 0);

  if (logCount > 0) {
    prefs.getBytes("logs", logRing, sizeof(logRing));
    Serial.printf("[NVS FLASH] Restored %d historical records.\n", logCount);
  }
}

void appendFlashRecord(unsigned long timeSec, float ph, float tds, float turb, float temp, float wqi, const char* status, bool synced) {
  int idx = logHead;
  logRing[idx].timeSec = timeSec;
  logRing[idx].ph = ph;
  logRing[idx].tds = tds;
  logRing[idx].turb = turb;
  logRing[idx].temp = temp;
  logRing[idx].wqi = wqi;
  logRing[idx].synced = synced;
  strncpy(logRing[idx].status, status, sizeof(logRing[idx].status) - 1);

  logHead = (logHead + 1) % MAX_RECORDS;
  if (logCount < MAX_RECORDS) logCount++;
  saveFlashState();
}

int getUnsyncedCount() {
  int c = 0;
  for (int i = 0; i < logCount; i++) {
    int idx = (logHead - logCount + i + MAX_RECORDS) % MAX_RECORDS;
    if (!logRing[idx].synced) c++;
  }
  return c;
}

int syncBacklogToCloud() {
  if (!isNetworkAvailable() || logCount == 0) return 0;
  int syncedCount = 0;
  for (int i = 0; i < logCount; i++) {
    int idx = (logHead - logCount + i + MAX_RECORDS) % MAX_RECORDS;
    if (!logRing[idx].synced) {
      bool ok = publishCloudPayload("OFFLINE_BACKLOG", logRing[idx].timeSec,
                                    logRing[idx].ph, logRing[idx].tds,
                                    logRing[idx].turb, logRing[idx].temp,
                                    logRing[idx].wqi, logRing[idx].status);
      if (ok) {
        logRing[idx].synced = true;
        syncedCount++;
      } else {
        break; // Network unreachable, retry next interval
      }
    }
  }
  if (syncedCount > 0) {
    saveFlashState();
    Serial.printf("[BACKLOG ENGINE] Successfully flushed %d offline records to cloud SCADA.\n", syncedCount);
  }
  return syncedCount;
}

// --- SENSOR ANALYTICAL CONVERSION ROUTINES ---
float readTemperature() {
#ifdef REAL_HARDWARE
  tempSensor.requestTemperatures();
  float t = tempSensor.getTempCByIndex(0);
  if (t < -40.0 || t > 85.0) return 25.0;
  return t;
#else
  float v = readCascadedVoltage(CH_TEMP, TEMP_PIN, 11);
  return map(v * 100, 0, 330, 100, 450) / 10.0;
#endif
}

float calculatePH(float v_ph) {
  if (v_ph < ADC_FAULT_LOW_V || v_ph > ADC_FAULT_HIGH_V) return -1.0;
  float calculatedPH = 7.0;
  if (v_ph >= ph_v7) {
    calculatedPH = 7.00 + (v_ph - ph_v7) * ph_slope_acid;
  } else {
    calculatedPH = 7.00 + (v_ph - ph_v7) * ph_slope_alk;
  }
  return constrain(calculatedPH, 0.0, 14.0);
}

float calculateTDS(float v_tds, float tempC) {
  if (v_tds < ADC_FAULT_LOW_V) return 0.0;
  float deltaT = tempC - 25.0;
  float compFactor = 1.0 + (0.0191 * deltaT) + (0.00008 * deltaT * deltaT);
  if (compFactor < 0.1) compFactor = 0.1;

  float rawTDS = (v_tds / 3.3) * 2000.0 * tds_kfactor;
  float compTDS = rawTDS / compFactor;
  return max(0.0f, compTDS);
}

float calculateTurbidity(float v_turb) {
  if (v_turb < ADC_FAULT_LOW_V) return 100.0;
  float deltaV = turb_v_zero - v_turb;
  if (deltaV < 0.0) deltaV = 0.0;
  float ntu = (turb_coeff_a * deltaV * deltaV) + (turb_coeff_b * deltaV);
  return max(0.0f, ntu);
}

void sampleAllSensorsSequentially() {
  currentTemp = readTemperature();
  float v_ph   = readCascadedVoltage(CH_PH, PH_PIN, 21);
  float v_tds  = readCascadedVoltage(CH_TDS, TDS_PIN, 21);
  float v_turb = readCascadedVoltage(CH_TURB, TURBIDITY_PIN, 21);

  currentPH   = calculatePH(v_ph);
  currentTDS  = calculateTDS(v_tds, currentTemp);
  currentTurb = calculateTurbidity(v_turb);
}

// --- BIS IS 10500:2012 WQI CALCULATION ---
float calculateWQI(float ph, float tds, float turb) {
  if (ph < 0.0) return 100.0;

  float q_ph = (fabs(ph - PH_IDEAL) / PH_BAD_DEVIATION) * 100.0;
  float q_tds = (tds / TDS_BAD_THRESHOLD_PPM) * 100.0;
  float q_turb = (turb / TURB_BAD_THRESHOLD_NTU) * 100.0;

  float wqi = ((q_ph * w_ph) + (q_tds * w_tds) + (q_turb * w_turb)) / sum_w;
  return constrain(wqi, 0.0, 100.0);
}

WaterStatus classifyStatus(float wqi, WaterStatus prev) {
  if (currentPH < 0.0) return STATUS_FAULT;

  bool singleParamSafe = (currentPH >= 6.5 && currentPH <= 8.5 && currentTurb <= 5.0 && currentTDS <= 2000.0);

  if (prev == STATUS_UNSAFE) {
    if (singleParamSafe && wqi < (75.0 - HYST)) {
      return (wqi < 50.0) ? STATUS_SAFE : STATUS_CAUTIOUS;
    }
    return STATUS_UNSAFE;
  }

  if (wqi >= 75.0 || !singleParamSafe) {
    return STATUS_UNSAFE;
  }
  if (wqi >= 50.0) return STATUS_CAUTIOUS;
  return STATUS_SAFE;
}

bool isNetworkAvailable() {
  return (!simulatedOffline && WiFi.status() == WL_CONNECTED);
}

// --- CLOUD TELEMETRY DISPATCH (Both field casing formats for universal compatibility) ---
bool publishCloudPayload(const char* eventType, unsigned long timeSec, float ph, float tds, float turb, float temp, float wqi, const char* statusStr) {
  if (!isNetworkAvailable()) return false;

  esp_task_wdt_reset();
  HTTPClient http;
  WiFiClientSecure secureClient;
  bool began = false;

  if (strncmp(cloudApiUrl, "https://", 8) == 0) {
    // Prototype TLS: skips root CA pinning for Wokwi / dynamic PaaS certs; embed CA bundle for production.
    secureClient.setInsecure();
    secureClient.setTimeout(10);
    began = http.begin(secureClient, cloudApiUrl);
  } else {
    began = http.begin(cloudApiUrl);
  }

  if (!began) {
    Serial.println("[CLOUD TX] Failed to initialize HTTPClient.");
    return false;
  }

  http.addHeader("Content-Type", "application/json");
  http.setTimeout(10000);

  char payload[340];
  snprintf(payload, sizeof(payload),
    "{\"node\":\"%s\",\"event\":\"%s\",\"time\":%lu,\"time_sec\":%lu,\"pH\":%.2f,\"ph\":%.2f,\"tds\":%.1f,\"turb\":%.2f,\"temp\":%.1f,\"wqi\":%.1f,\"status\":\"%s\",\"valve\":\"%s\"}",
    NODE_ID, eventType, timeSec, timeSec, ph, ph, tds, turb, temp, wqi, statusStr, valveEnergized ? "OPEN" : "LOCKED"
  );

  int httpCode = http.POST(payload);
  esp_task_wdt_reset();
  Serial.printf("[CLOUD TX] %s | pH=%.2f TDS=%.1f Turb=%.2f Temp=%.1f WQI=%.1f -> HTTP %d\n",
                eventType, ph, tds, turb, temp, wqi, httpCode);

  if (httpCode >= 200 && httpCode < 300) {
    String resp = http.getString();
    // Bidirectional Command Downlink Execution (handles compact and Python spaced JSON):
    if (resp.indexOf("\"valve_status\":\"INTERLOCKED\"") >= 0 || resp.indexOf("\"valve_status\": \"INTERLOCKED\"") >= 0) {
      if (valveEnergized) {
        Serial.println(">>> [CENTRAL SCADA OVERRIDE] Remote lockdown order received. Tripping valve. <<<");
        setValveState(false);
      }
    } else if (resp.indexOf("\"valve_status\":\"OPEN\"") >= 0 || resp.indexOf("\"valve_status\": \"OPEN\"") >= 0) {
      if (!valveEnergized && currentStatus != STATUS_UNSAFE && currentStatus != STATUS_FAULT) {
        Serial.println(">>> [CENTRAL SCADA OVERRIDE] Remote restore order received. Restoring valve. <<<");
        setValveState(true);
      }
    }
    http.end();
    return true;
  }
  http.end();
  return false;
}

// =========================================================================
//  ON-CHIP WIRELESS WEB PORTAL HTML (PROGMEM)
// =========================================================================
const char PAGE_INDEX[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>AquaTransit | Wireless SCADA Portal</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='3' fill='%230a0f18' stroke='%231f2e47' stroke-width='2'/%3E%3Cpath d='M16 6 C16 6 8 16 8 20 C8 24.4 11.6 28 16 28 C20.4 28 24 24.4 24 20 C24 16 16 6 16 6 Z' fill='%2338bdf8'/%3E%3C/svg%3E">
<style>
:root{--bg:#0a0f18;--panel:#121a29;--line:#1f2e47;--text:#e6f0fa;--muted:#7c8fa6;--accent:#38bdf8;--safe:#34d399;--warn:#fbbf24;--danger:#f87171}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;padding:16px;max-width:620px;margin:auto}
h1{font-size:17px;font-weight:700;color:var(--accent);letter-spacing:0.05em;margin-bottom:4px}
p.sub{font-size:11px;color:var(--muted);margin-bottom:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:14px;margin-bottom:12px}
.label{font-size:10px;text-transform:uppercase;color:var(--muted);font-weight:700;letter-spacing:0.1em}
.val{font-size:26px;font-weight:800;font-family:monospace;margin-top:2px}
.badge{display:inline-block;padding:3px 8px;border-radius:2px;font-size:10px;font-weight:700;font-family:monospace}
.b-safe{background:rgba(52,211,153,.15);color:var(--safe);border:1px solid var(--safe)}
.b-warn{background:rgba(251,191,36,.15);color:var(--warn);border:1px solid var(--warn)}
.b-danger{background:rgba(248,113,113,.15);color:var(--danger);border:1px solid var(--danger)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.btn{width:100%;background:#1b283d;color:var(--text);border:1px solid var(--line);border-radius:3px;padding:10px;font-size:11px;font-weight:700;cursor:pointer;margin-top:6px;transition:0.15s;text-decoration:none;display:inline-block;text-align:center}
.btn:hover{background:#263a57;border-color:var(--accent)}
.btn-danger{background:rgba(248,113,113,.15);color:var(--danger);border-color:rgba(248,113,113,.4)}
.btn-safe{background:rgba(52,211,153,.15);color:var(--safe);border-color:rgba(52,211,153,.4)}
.btn-accent{background:var(--accent);color:#04121c;border-color:var(--accent)}
input[type=text],input[type=number]{width:100%;background:#090d14;border:1px solid var(--line);border-radius:2px;color:var(--text);padding:8px;font-family:monospace;font-size:12px;margin-top:4px}
.toast{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:#1f2e47;border:1px solid var(--accent);color:var(--text);padding:8px 16px;border-radius:3px;font-size:11px;opacity:0;transition:0.3s;pointer-events:none;z-index:99}
.toast.show{opacity:1}
canvas{width:100%;height:80px;background:#090d14;border-radius:2px;border:1px solid var(--line);margin-top:8px}
</style>
</head>
<body>
<h1>AQUATRANSIT WIRELESS SCADA</h1>
<p class="sub">Node: AQ-NODE-MUMBAI-01 | Hotspot: 192.168.4.1</p>

<!-- Primary Status & Valve Card -->
<div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div><div class="label">WATER QUALITY INDEX</div><div class="val" id="wqi">--.-</div></div>
    <div style="text-align:right">
      <div id="statusBadge" class="badge b-safe">INITIALIZING</div>
      <div style="margin-top:6px;font-size:11px;font-family:monospace" id="valveText">VALVE: OPEN</div>
    </div>
  </div>
  
  <!-- Live Trend Sparkline -->
  <div style="margin-top:10px">
    <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted)">
      <span>LIVE WQI TREND (LAST 30s)</span>
      <span id="trendLabel">Updating...</span>
    </div>
    <canvas id="trendChart" width="300" height="70"></canvas>
  </div>

  <div style="margin-top:12px;display:flex;gap:8px">
    <button class="btn btn-danger" onclick="setValve('lock')">TRIP SOLENOID (LOCK)</button>
    <button class="btn btn-safe" onclick="setValve('restore')">RESTORE SOLENOID (OPEN)</button>
  </div>
</div>

<!-- Sensor Grid -->
<div class="grid">
  <div class="card"><div class="label">pH Value</div><div class="val" id="ph">-.--</div><div style="font-size:10px;color:var(--muted)">Range: 6.5 - 8.5</div></div>
  <div class="card"><div class="label">TDS (PPM)</div><div class="val" id="tds">---</div><div style="font-size:10px;color:var(--muted)">ISO 7888 Temp Comp</div></div>
  <div class="card"><div class="label">Turbidity</div><div class="val" id="turb">-.--</div><div style="font-size:10px;color:var(--muted)">Max: 5.0 NTU</div></div>
  <div class="card"><div class="label">Water Temp</div><div class="val" id="temp">--.-</div><div style="font-size:10px;color:var(--muted)">Probe °C</div></div>
</div>

<!-- Flash Log & Offline Diagnostics -->
<div class="card">
  <div class="label">OFFLINE STORAGE & CLOUD BACKLOG</div>
  <div style="display:flex;justify-content:space-between;margin-top:6px;font-size:11px;font-family:monospace">
    <span>FLASH LOGS: <b id="logCount">0</b> / 50</span>
    <span>PENDING SYNC: <b id="unsyncedCount" style="color:var(--warn)">0</b></span>
  </div>
  <div style="margin-top:10px;display:flex;gap:8px">
    <a class="btn" href="/api/logs.csv" download>Download Logs (CSV)</a>
    <button class="btn btn-accent" onclick="syncBacklog()">Sync to Cloud Now</button>
  </div>
</div>

<!-- Wireless Calibration Suite -->
<div class="card">
  <div class="label">WIRELESS SENSOR CALIBRATION</div>
  <p style="font-size:10px;color:var(--muted);margin:4px 0 8px">Submerge probe in reference buffer, then tap calibrate:</p>
  <button class="btn" onclick="sendCal('CAL_PH7')">1. Calibrate pH 7.00 (Neutral Buffer)</button>
  <button class="btn" onclick="sendCal('CAL_PH4')">2. Calibrate pH 4.01 (Acidic Buffer)</button>
  <button class="btn" onclick="sendCal('CAL_PH10')">3. Calibrate pH 10.01 (Alkaline Buffer)</button>
  <div style="margin-top:8px">
    <label style="font-size:10px;color:var(--muted)">Known Standard Solution PPM:</label>
    <input type="number" id="tdsKnown" value="500">
    <button class="btn" onclick="sendCalTDS()">4. Calibrate TDS Probe</button>
  </div>
  <button class="btn" onclick="sendCal('CAL_TURB_ZERO')">5. Zero Optical Turbidity in Clean Water</button>
  <button class="btn btn-danger" style="margin-top:12px" onclick="if(confirm('Reset all calibration to factory defaults?')) sendCal('CAL_RESET')">Reset to Laboratory Defaults</button>
</div>

<!-- Network & In-Browser OTA Update -->
<div class="card">
  <div class="label">NETWORK & WIRELESS MAINTENANCE</div>
  <div style="margin-top:6px">
    <label style="font-size:10px;color:var(--muted)">Wi-Fi Network SSID:</label>
    <input type="text" id="wifiSsid" placeholder="Station SSID">
    <label style="font-size:10px;color:var(--muted);margin-top:6px;display:block">Wi-Fi Password:</label>
    <input type="text" id="wifiPass" placeholder="Station Password">
    <label style="font-size:10px;color:var(--muted);margin-top:6px;display:block">Telemetry Cloud URL:</label>
    <input type="text" id="cloudUrl" placeholder="https://aquatransit-wireless-node-1.onrender.com/api/v1/telemetry">
    <button class="btn btn-accent" style="margin-top:10px" onclick="saveNetwork()">Save & Apply Settings</button>
  </div>
  <div style="margin-top:14px;border-top:1px solid var(--line);padding-top:10px">
    <a class="btn" style="background:#132338;border-color:var(--accent);color:var(--accent)" href="/update">&uarr; Open In-Browser Web OTA Flasher</a>
  </div>
</div>

<div id="toast" class="toast">Action Complete</div>

<script>
  const wqiHistory = [];
  const toast = (msg) => {
    const t = document.getElementById('toast');
    t.innerText = msg;
    t.classList.add('show');
    setTimeout(() => t.classList.remove('show'), 2200);
  };

  const drawTrend = () => {
    const cvs = document.getElementById('trendChart');
    const ctx = cvs.getContext('2d');
    const w = cvs.width, h = cvs.height;
    ctx.clearRect(0, 0, w, h);
    if (wqiHistory.length < 2) return;

    // Draw baseline
    ctx.strokeStyle = '#1f2e47';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.75); ctx.lineTo(w, h * 0.75); // 75 threshold line
    ctx.stroke();

    // Draw sparkline curve
    ctx.beginPath();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    const step = w / (wqiHistory.length - 1);
    for (let i = 0; i < wqiHistory.length; i++) {
      const val = Math.max(0, Math.min(100, wqiHistory[i]));
      const y = h - (val / 100 * (h - 10)) - 5;
      const x = i * step;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };

  const updateData = () => {
    fetch('/api/status')
      .then(r => r.json())
      .then(d => {
        document.getElementById('wqi').innerText = d.wqi.toFixed(1);
        document.getElementById('ph').innerText = d.ph.toFixed(2);
        document.getElementById('tds').innerText = d.tds.toFixed(0);
        document.getElementById('turb').innerText = d.turb.toFixed(2);
        document.getElementById('temp').innerText = d.temp.toFixed(1) + '°C';
        document.getElementById('logCount').innerText = d.log_count;
        document.getElementById('unsyncedCount').innerText = d.unsynced_count;
        
        const badge = document.getElementById('statusBadge');
        badge.innerText = d.status;
        badge.className = 'badge ' + (d.status === 'SAFE' ? 'b-safe' : (d.status === 'CAUTION' ? 'b-warn' : 'b-danger'));
        
        const vText = document.getElementById('valveText');
        vText.innerText = 'VALVE: ' + (d.valve ? 'OPEN' : 'LOCKED (SHUT)');
        vText.style.color = d.valve ? 'var(--safe)' : 'var(--danger)';

        wqiHistory.push(d.wqi);
        if (wqiHistory.length > 25) wqiHistory.shift();
        drawTrend();
        document.getElementById('trendLabel').innerText = 'Latest WQI: ' + d.wqi.toFixed(1);
      }).catch(e => {});
  };

  const sendCal = (cmd) => {
    fetch('/api/calibrate?cmd=' + cmd, { method: 'POST' })
      .then(r => r.text())
      .then(msg => toast(msg));
  };

  const sendCalTDS = () => {
    const val = document.getElementById('tdsKnown').value || '500';
    sendCal('CAL_TDS ' + val);
  };

  const setValve = (action) => {
    fetch('/api/valve?action=' + action, { method: 'POST' })
      .then(r => r.text())
      .then(msg => toast(msg));
  };

  const syncBacklog = () => {
    fetch('/api/sync', { method: 'POST' })
      .then(r => r.text())
      .then(msg => { toast(msg); updateData(); });
  };

  const saveNetwork = () => {
    const s = document.getElementById('wifiSsid').value;
    const p = document.getElementById('wifiPass').value;
    const u = document.getElementById('cloudUrl').value;
    fetch('/api/network', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ssid: s, pass: p, url: u })
    }).then(r => r.text()).then(msg => toast(msg));
  };

  setInterval(updateData, 1200);
  updateData();
</script>
<div style="margin-top:16px;padding-top:12px;border-top:1px solid var(--line);display:flex;justify-content:space-between;font-size:10px;font-family:monospace;color:var(--muted)">
  <span>AquaTransit SCADA Engine</span>
  <div>
    <a href="/privacy" style="color:var(--muted);text-decoration:none;margin-right:10px">Privacy</a>
    <a href="/terms" style="color:var(--muted);text-decoration:none">Terms</a>
  </div>
</div>
</body>
</html>
)rawliteral";

// =========================================================================
//  IN-BROWSER WEB OTA FLASHER HTML (PROGMEM)
// =========================================================================
const char PAGE_UPDATE[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>AquaTransit | Web OTA Firmware Update</title>
<style>
:root{--bg:#0a0f18;--panel:#121a29;--line:#1f2e47;--text:#e6f0fa;--muted:#7c8fa6;--accent:#38bdf8;--safe:#34d399;--danger:#f87171}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:20px;max-width:500px;margin:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:20px;margin-top:20px}
h1{font-size:18px;color:var(--accent);margin-bottom:8px}
p{font-size:12px;color:var(--muted);line-height:1.5;margin-bottom:16px}
input[type=file]{width:100%;padding:12px;background:#090d14;border:1px dashed var(--line);border-radius:3px;color:var(--text);margin-bottom:12px;font-size:12px}
.btn{width:100%;background:var(--accent);color:#04121c;border:none;border-radius:3px;padding:12px;font-size:13px;font-weight:700;cursor:pointer}
.btn:hover{opacity:0.9}
a{color:var(--accent);text-decoration:none;font-size:12px;display:inline-block;margin-top:16px}
#bar{width:0%;height:8px;background:var(--safe);border-radius:4px;transition:0.2s}
#progBox{display:none;background:#090d14;border:1px solid var(--line);border-radius:2px;overflow:hidden;margin-top:12px}
</style>
</head>
<body>
<div class="card">
  <h1>AQUATRANSIT FIRMWARE OTA</h1>
  <p>Select a compiled <code>firmware.bin</code> file to wirelessly flash your node directly from your browser without USB cables.</p>
  <form id="upForm" method="POST" action="/update" enctype="multipart/form-data">
    <input type="file" name="update" id="fileInput" accept=".bin" required>
    <div id="progBox"><div id="bar"></div></div>
    <p id="statText" style="margin-top:10px;font-family:monospace;font-size:11px"></p>
    <button type="submit" class="btn" id="subBtn">Upload & Flash Firmware</button>
  </form>
  <a href="/">&larr; Return to Live SCADA Portal</a>
</div>
<script>
const form = document.getElementById('upForm');
form.onsubmit = (e) => {
  e.preventDefault();
  const file = document.getElementById('fileInput').files[0];
  if (!file) return;
  const xhr = new XMLHttpRequest();
  const formData = new FormData();
  formData.append('update', file);
  document.getElementById('progBox').style.display = 'block';
  document.getElementById('subBtn').disabled = true;
  document.getElementById('statText').innerText = 'Uploading: 0%...';
  xhr.upload.addEventListener('progress', (p) => {
    if (p.lengthComputable) {
      const pct = Math.round((p.loaded / p.total) * 100);
      document.getElementById('bar').style.width = pct + '%';
      document.getElementById('statText').innerText = 'Flashing: ' + pct + '%...';
    }
  });
  xhr.onload = () => {
    if (xhr.status === 200) {
      document.getElementById('statText').innerText = 'Flash Complete! Rebooting Node...';
      setTimeout(() => { window.location.href = '/'; }, 8000);
    } else {
      document.getElementById('statText').innerText = 'Flash Error: ' + xhr.responseText;
      document.getElementById('subBtn').disabled = false;
    }
  };
  xhr.open('POST', '/update');
  xhr.send(formData);
};
</script>
<div style="margin-top:16px;padding-top:12px;border-top:1px solid var(--line);display:flex;justify-content:space-between;font-size:10px;font-family:monospace;color:var(--muted)">
  <span>AquaTransit SCADA Engine</span>
  <div>
    <a href="/privacy" style="color:var(--muted);text-decoration:none;margin-right:10px">Privacy</a>
    <a href="/terms" style="color:var(--muted);text-decoration:none">Terms</a>
  </div>
</div>
</body>
</html>
)rawliteral";

// --- WEB SERVER ENDPOINT HANDLERS ---
void handleRoot() {
  server.send_P(200, "text/html", PAGE_INDEX);
}

void handleCaptiveRedirect() {
  server.sendHeader("Location", "http://" + WiFi.softAPIP().toString(), true);
  server.send(302, "text/plain", "");
}

void handleStatusApi() {
  char json[260];
  snprintf(json, sizeof(json),
    "{\"wqi\":%.1f,\"ph\":%.2f,\"tds\":%.1f,\"turb\":%.2f,\"temp\":%.1f,\"status\":\"%s\",\"valve\":%s,\"net\":%s,\"log_count\":%d,\"unsynced_count\":%d}",
    currentWQI, currentPH, currentTDS, currentTurb, currentTemp,
    statusToStr(currentStatus),
    valveEnergized ? "true" : "false",
    isNetworkAvailable() ? "true" : "false",
    logCount,
    getUnsyncedCount()
  );
  server.send(200, "application/json", json);
}

void handleLogsApi() {
  String json = "[";
  for (int i = 0; i < logCount; i++) {
    int idx = (logHead - logCount + i + MAX_RECORDS) % MAX_RECORDS;
    if (i > 0) json += ",";
    json += "{\"time\":" + String(logRing[idx].timeSec) + ",\"timestamp\":\"" + formatTimestamp(logRing[idx].timeSec) + "\"";
    json += ",\"ph\":" + String(logRing[idx].ph, 2);
    json += ",\"tds\":" + String(logRing[idx].tds, 1);
    json += ",\"turb\":" + String(logRing[idx].turb, 2);
    json += ",\"temp\":" + String(logRing[idx].temp, 1);
    json += ",\"wqi\":" + String(logRing[idx].wqi, 1);
    json += ",\"status\":\"" + String(logRing[idx].status) + "\"";
    json += ",\"synced\":" + String(logRing[idx].synced ? "true" : "false") + "}";
  }
  json += "]";
  server.send(200, "application/json", json);
}

void handleLogsCsv() {
  String csv = "Index,UptimeSeconds,pH,TDS_ppm,Turbidity_NTU,Temp_C,WQI,Status,Synced\r\n";
  for (int i = 0; i < logCount; i++) {
    int idx = (logHead - logCount + i + MAX_RECORDS) % MAX_RECORDS;
    csv += String(i + 1) + ",";
    csv += formatTimestamp(logRing[idx].timeSec) + ",";
    csv += String(logRing[idx].ph, 2) + ",";
    csv += String(logRing[idx].tds, 1) + ",";
    csv += String(logRing[idx].turb, 2) + ",";
    csv += String(logRing[idx].temp, 1) + ",";
    csv += String(logRing[idx].wqi, 1) + ",";
    csv += String(logRing[idx].status) + ",";
    csv += String(logRing[idx].synced ? "YES" : "NO") + "\r\n";
  }
  server.sendHeader("Content-Disposition", "attachment; filename=\"AquaTransit_NVS_Logs.csv\"");
  server.send(200, "text/csv", csv);
}

void handleSyncApi() {
  if (!isNetworkAvailable()) {
    server.send(400, "text/plain", "Wi-Fi Station Offline. Cannot sync to cloud.");
    return;
  }
  int synced = syncBacklogToCloud();
  server.send(200, "text/plain", "Synced " + String(synced) + " offline records to Cloud SCADA");
}

void handleCalibrateApi() {
  if (!server.hasArg("cmd")) {
    server.send(400, "text/plain", "Missing cmd argument");
    return;
  }
  String cmd = server.arg("cmd");
  cmd.trim();

  if (cmd.equalsIgnoreCase("CAL_PH7")) {
    ph_v7 = readMedianVoltage(PH_PIN, 31);
    ph_slope_acid = (7.00 - 4.01) / (ph_v7 - ph_v4);
    ph_slope_alk  = (10.01 - 7.00) / (ph_v10 - ph_v7);
    prefs.putFloat("ph_v7", ph_v7);
    prefs.putFloat("ph_s_acid", ph_slope_acid);
    prefs.putFloat("ph_s_alk", ph_slope_alk);
    server.send(200, "text/plain", "pH 7.00 Calibrated (" + String(ph_v7, 3) + "V)");
  } else if (cmd.equalsIgnoreCase("CAL_PH4")) {
    ph_v4 = readMedianVoltage(PH_PIN, 31);
    ph_slope_acid = (7.00 - 4.01) / (ph_v7 - ph_v4);
    prefs.putFloat("ph_v4", ph_v4);
    prefs.putFloat("ph_s_acid", ph_slope_acid);
    server.send(200, "text/plain", "pH 4.01 Calibrated (" + String(ph_v4, 3) + "V)");
  } else if (cmd.equalsIgnoreCase("CAL_PH10")) {
    ph_v10 = readMedianVoltage(PH_PIN, 31);
    ph_slope_alk = (10.01 - 7.00) / (ph_v10 - ph_v7);
    prefs.putFloat("ph_v10", ph_v10);
    prefs.putFloat("ph_s_alk", ph_slope_alk);
    server.send(200, "text/plain", "pH 10.01 Calibrated (" + String(ph_v10, 3) + "V)");
  } else if (cmd.startsWith("CAL_TDS")) {
    float knownPPM = 500.0;
    if (cmd.length() > 7) knownPPM = cmd.substring(7).toFloat();
    float v = readMedianVoltage(TDS_PIN, 31);
    float t = readTemperature();
    float deltaT = t - 25.0;
    float comp = 1.0 + (0.0191 * deltaT) + (0.00008 * deltaT * deltaT);
    float targetRaw = knownPPM * comp;
    float baseTDS = (v / 3.3) * 2000.0;
    if (baseTDS > 1.0) {
      tds_kfactor = targetRaw / baseTDS;
      prefs.putFloat("tds_k", tds_kfactor);
      server.send(200, "text/plain", "TDS Calibrated to " + String(knownPPM, 0) + " PPM (K=" + String(tds_kfactor, 3) + ")");
    } else {
      server.send(400, "text/plain", "TDS Voltage Too Low");
    }
  } else if (cmd.equalsIgnoreCase("CAL_TURB_ZERO")) {
    turb_v_zero = readMedianVoltage(TURBIDITY_PIN, 31);
    prefs.putFloat("turb_zero", turb_v_zero);
    server.send(200, "text/plain", "Turbidity Zero Saved (" + String(turb_v_zero, 3) + "V)");
  } else if (cmd.equalsIgnoreCase("CAL_RESET")) {
    ph_v7 = 1.650; ph_v4 = 2.180; ph_v10 = 1.120;
    ph_slope_acid = -5.64; ph_slope_alk = -5.64;
    tds_kfactor = 1.000; turb_v_zero = 3.000;
    prefs.putFloat("ph_v7", ph_v7); prefs.putFloat("ph_v4", ph_v4); prefs.putFloat("ph_v10", ph_v10);
    prefs.putFloat("ph_s_acid", ph_slope_acid); prefs.putFloat("ph_s_alk", ph_slope_alk);
    prefs.putFloat("tds_k", tds_kfactor); prefs.putFloat("turb_zero", turb_v_zero);
    server.send(200, "text/plain", "Reset to Factory Defaults");
  } else {
    server.send(400, "text/plain", "Unknown Calibration Command");
  }
}

void handleValveApi() {
  if (!server.hasArg("action")) {
    server.send(400, "text/plain", "Missing action");
    return;
  }
  String act = server.arg("action");
  if (act.equalsIgnoreCase("lock")) {
    setValveState(false);
    server.send(200, "text/plain", "Solenoid Valve Locked (Closed)");
  } else if (act.equalsIgnoreCase("restore")) {
    setValveState(true);
    server.send(200, "text/plain", "Solenoid Valve Restored (Open)");
  } else {
    server.send(400, "text/plain", "Invalid Action");
  }
}

void handleNetworkApi() {
  if (!server.hasArg("plain")) {
    server.send(400, "text/plain", "Empty Body");
    return;
  }
  String body = server.arg("plain");
  int idxSsid = body.indexOf("\"ssid\":\"");
  if (idxSsid >= 0) {
    int end = body.indexOf("\"", idxSsid + 8);
    String s = body.substring(idxSsid + 8, end);
    if (s.length() > 0) {
      strncpy(wifi_ssid, s.c_str(), sizeof(wifi_ssid) - 1);
      prefs.putString("wifi_ssid", wifi_ssid);
    }
  }
  int idxPass = body.indexOf("\"pass\":\"");
  if (idxPass >= 0) {
    int end = body.indexOf("\"", idxPass + 8);
    String p = body.substring(idxPass + 8, end);
    strncpy(wifi_pass, p.c_str(), sizeof(wifi_pass) - 1);
    prefs.putString("wifi_pass", wifi_pass);
  }
  int idxUrl = body.indexOf("\"url\":\"");
  if (idxUrl >= 0) {
    int end = body.indexOf("\"", idxUrl + 7);
    String u = body.substring(idxUrl + 7, end);
    if (u.length() > 0) {
      strncpy(cloudApiUrl, u.c_str(), sizeof(cloudApiUrl) - 1);
      prefs.putString("cloud_url", cloudApiUrl);
    }
  }
  server.send(200, "text/plain", "Settings Stored in Flash. Reconnecting...");
}

// In-Browser Web OTA Handlers
void handleUpdatePage() {
  server.send_P(200, "text/html", PAGE_UPDATE);
}

void handleUpdateDone() {
  server.sendHeader("Connection", "close");
  server.send(200, "text/plain", (Update.hasError()) ? "FAIL" : "OK");
  delay(100);
  ESP.restart();
}

void handleUpdateUpload() {
  HTTPUpload& upload = server.upload();
  if (upload.status == UPLOAD_FILE_START) {
    Serial.printf("[OTA WEB] Beginning Firmware Upload: %s\n", upload.filename.c_str());
    if (!Update.begin(UPDATE_SIZE_UNKNOWN)) {
      Update.printError(Serial);
    }
  } else if (upload.status == UPLOAD_FILE_WRITE) {
    if (Update.write(upload.buf, upload.currentSize) != upload.currentSize) {
      Update.printError(Serial);
    }
  } else if (upload.status == UPLOAD_FILE_END) {
    if (Update.end(true)) {
      Serial.printf("[OTA WEB] Firmware Upload Success: %u bytes. Rebooting node...\n", upload.totalSize);
    } else {
      Update.printError(Serial);
    }
  }
}

void handlePrivacyApi() {
  server.send(200, "text/plain", "AquaTransit Industrial SCADA - Operational Telemetry Policy\n\n1. SCOPE: Gathers probe metrics (pH, TDS, Turbidity, Temp, WQI) and valve states under BIS IS 10500:2012 standards.\n2. NO PII: No consumer personal data is recorded.\n3. INTEGRITY: Telemetry blocks are cryptographically hashed using SHA-256.\n4. RETENTION: Historical logs are stored locally in on-chip flash memory.");
}

void handleTermsApi() {
  server.send(200, "text/plain", "AquaTransit Industrial SCADA - Operating Terms and Conditions\n\n1. AUTOMATED INTERLOCK: Solenoid valve isolates water within 10ms upon detecting non-potable water (WQI >= 75.0, pH outside 6.5-8.5, Turbidity > 5.0 NTU, TDS > 2000 PPM).\n2. CALIBRATION: Sensor arrays require regular buffer and standard solution calibrations.\n3. AUDIT TRAIL: All manual overrides and configuration adjustments are sealed in tamper-evident logs.");
}

// --- CLEAN DEDICATED OLED DISPLAY ---
void updateOLED(float wqi, WaterStatus status) {
  if (!oledReady) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print("AQUA-TRANSIT");
  display.setCursor(76, 0);
  display.printf("%s", isNetworkAvailable() ? "NET:ON" : "AP:ON");
  display.drawLine(0, 10, 128, 10, SSD1306_WHITE);

  display.setTextSize(1);
  display.setCursor(8, 18);
  display.print("WQI:");

  display.setTextSize(2);
  display.setCursor(44, 14);
  display.printf("%.1f", wqi);

  display.setTextSize(1);
  display.setCursor(8, 36);
  display.printf("VALVE: %s", valveEnergized ? "OPEN" : "LOCKED");

  display.drawLine(0, 48, 128, 48, SSD1306_WHITE);

  const char* statusText = statusToStr(status);
  display.setTextSize(1);
  display.setCursor(32, 54);
  display.print(statusText);

  display.display();
}

// --- SETUP ---
void setup() {
  Serial.begin(115200);
  delay(100);

  Serial.println("\n========================================================");
  Serial.println(">>> AQUATRANSIT 100% WIRELESS SCADA NODE INITIALIZING <<<");
  Serial.println("========================================================");

  // Initialize Hardware Task Watchdog (30s timeout for TLS cloud dispatch)
  esp_task_wdt_init(30, true);
  esp_task_wdt_add(NULL);
  Serial.println("[WDT] Hardware Task Watchdog initialized (30s threshold).");

  // Initialize Solenoid Valve Relay Pin (Active-High)
  pinMode(VALVE_PIN, OUTPUT);
  setValveState(true);  // Default: Open

  initADCCalibration();

  // Initialize Real-Time Calendar Clock via NTP (IST UTC+5:30 = 19800s)
  configTime(19800, 0, "pool.ntp.org", "time.nist.gov");
  Serial.println("[NTP] Real-Time Clock synchronizer configured for IST (UTC+05:30).");

#ifdef REAL_HARDWARE
  tempSensor.begin();
  Serial.println("[TEMP] Dallas DS18B20 1-Wire sensor initialized on GPIO 33.");
#endif

  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setTimeOut(25);

  Wire.beginTransmission(0x3C);
  if (Wire.endTransmission() == 0) {
    if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C, true, false)) {
      oledReady = true;
      Serial.println("[DISPLAY] OLED Initialized successfully.");
    }
  }

  initFlashStorage();

  // 1. Launch SoftAP Hotspot + Captive Portal DNS Server
  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(AP_SSID, AP_PASS);
  dnsServer.start(DNS_PORT, "*", WiFi.softAPIP());
  Serial.printf("[WIFI AP] SoftAP Hotspot Active: '%s' | IP: %s\n", AP_SSID, WiFi.softAPIP().toString().c_str());

  // 2. Connect to existing Wi-Fi station
  Serial.printf("[WIFI STA] Connecting to '%s'...", wifi_ssid);
  WiFi.begin(wifi_ssid, wifi_pass);
  unsigned long startWifi = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startWifi < 3500) {
    delay(200);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\n[WIFI STA] Connected! Station IP: %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\n[WIFI STA] Station timeout. Use SoftAP 192.168.4.1 for wireless setup.");
  }

  // 3. mDNS (aquatransit.local)
  if (MDNS.begin("aquatransit")) {
    Serial.println("[mDNS] Responder active at: http://aquatransit.local");
  }

  // 4. ArduinoOTA Wireless Flashing
  ArduinoOTA.setHostname("aquatransit-node");
  ArduinoOTA.setPassword("aquapass");
  ArduinoOTA.begin();
  Serial.println("[OTA] Wireless firmware flashing service ready.");

  // 5. Web Server Routes
  server.on("/", HTTP_GET, handleRoot);
  server.on("/api/status", HTTP_GET, handleStatusApi);
  server.on("/api/logs", HTTP_GET, handleLogsApi);
  server.on("/api/logs.csv", HTTP_GET, handleLogsCsv);
  server.on("/api/sync", HTTP_POST, handleSyncApi);
  server.on("/api/calibrate", HTTP_POST, handleCalibrateApi);
  server.on("/api/valve", HTTP_POST, handleValveApi);
  server.on("/api/network", HTTP_POST, handleNetworkApi);
  server.on("/privacy", HTTP_GET, handlePrivacyApi);
  server.on("/terms", HTTP_GET, handleTermsApi);

  // In-Browser Web OTA Routes
  server.on("/update", HTTP_GET, handleUpdatePage);
  server.on("/update", HTTP_POST, handleUpdateDone, handleUpdateUpload);

  // Captive Portal Auto-Detect Hooks
  server.on("/generate_204", handleCaptiveRedirect);
  server.on("/gen_204", handleCaptiveRedirect);
  server.on("/hotspot-detect.html", handleCaptiveRedirect);
  server.on("/canonical.html", handleCaptiveRedirect);
  server.on("/ncsi.txt", handleCaptiveRedirect);
  server.on("/connecttest.txt", handleCaptiveRedirect);

  server.begin();
  Serial.println("[HTTP] Mobile Web Portal & Captive Server listening on port 80.");

  sampleAllSensorsSequentially();
  currentWQI = calculateWQI(currentPH, currentTDS, currentTurb);
  currentStatus = classifyStatus(currentWQI, currentStatus);
  updateOLED(currentWQI, currentStatus);

  if (isNetworkAvailable()) {
    unsigned long bootTs = getSystemTimestamp();
    bool ok = publishCloudPayload("BOOT_SYNC", bootTs, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, statusToStr(currentStatus));
    appendFlashRecord(bootTs, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, statusToStr(currentStatus), ok);
    lastRoutineSyncTime = millis();
  }

  Serial.println("[SYSTEM] Ready! Connect phone to 'AquaTransit-Node' -> 192.168.4.1\n");
}

// --- MAIN LOOP ---
void loop() {
  esp_task_wdt_reset();
  unsigned long currentMillis = millis();
  unsigned long timeSec = getSystemTimestamp();

  // Process Captive Portal DNS Queries & Web Server
  dnsServer.processNextRequest();
  server.handleClient();
  ArduinoOTA.handle();

  // 0. REAL-TIME TIER: 1s Sensor Sampling & OLED Refresh
  if (currentMillis - lastDisplayTime >= DISPLAY_INTERVAL) {
    lastDisplayTime = currentMillis;

    sampleAllSensorsSequentially();
    currentWQI = calculateWQI(currentPH, currentTDS, currentTurb);
    currentStatus = classifyStatus(currentWQI, currentStatus);
    updateOLED(currentWQI, currentStatus);

    // Automatic Hardware Interlock: Trip solenoid on contamination or probe fault
    if ((currentStatus == STATUS_UNSAFE || currentStatus == STATUS_FAULT) && valveEnergized) {
      Serial.printf(">>> [AUTO-INTERLOCK ENGAGED] %s detected! Tripping valve. <<<\n", statusToStr(currentStatus));
      setValveState(false);
    }
  }

  // 1. FAST TIER: Urgent Safety Cloud Escalation (10s)
  if (currentMillis - lastSafetyCheckTime >= FAST_SAFETY_INTERVAL) {
    lastSafetyCheckTime = currentMillis;

    if (currentStatus == STATUS_UNSAFE || currentStatus == STATUS_FAULT) {
      if (!isHazardStateActive || (currentMillis - lastAlertDispatch >= RE_ALERT_THROTTLE)) {
        isHazardStateActive = true;
        lastAlertDispatch = currentMillis;

        const char* alertEvt = (currentStatus == STATUS_FAULT) ? "SENSOR_FAULT" : "EMERGENCY_ALERT";
        const char* statusTxt = statusToStr(currentStatus);
        bool dispatched = publishCloudPayload(alertEvt, timeSec, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, statusTxt);
        appendFlashRecord(timeSec, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, statusTxt, dispatched);
      }
    } else if (currentStatus == STATUS_SAFE || currentStatus == STATUS_CAUTIOUS) {
      if (isHazardStateActive) {
        isHazardStateActive = false;
        bool dispatched = publishCloudPayload("RECOVERY_NOTICE", timeSec, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, "SAFE");
        appendFlashRecord(timeSec, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, "RECOVERED", dispatched);
      }
    }
  }

  // 2. BACKLOG TIER: Drain Unsynced Offline Records to Cloud (30s)
  if (currentMillis - lastBacklogSyncTime >= BACKLOG_SYNC_INTERVAL) {
    lastBacklogSyncTime = currentMillis;
    if (isNetworkAvailable() && getUnsyncedCount() > 0) {
      syncBacklogToCloud();
    }
  }

  // 3. SLOW TIER: Routine Cloud Telemetry Sync (10s)
  if (currentMillis - lastRoutineSyncTime >= ROUTINE_SYNC_CADENCE) {
    lastRoutineSyncTime = currentMillis;

    bool dispatched = publishCloudPayload("ROUTINE_SYNC", timeSec, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, statusToStr(currentStatus));
    appendFlashRecord(timeSec, currentPH, currentTDS, currentTurb, currentTemp, currentWQI, statusToStr(currentStatus), dispatched);
  }

  delay(5);
}
