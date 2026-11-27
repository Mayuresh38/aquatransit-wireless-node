# AquaTransit: Wireless Node Flashing Script
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host ">>> AQUATRANSIT WIRELESS STANDALONE NODE FLASH UTILITY <<<" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

# 1. Detect Available COM Ports
Write-Host "`n[STEP 1] Scanning for connected USB Serial Devices..." -ForegroundColor Yellow
$ports = [System.IO.Ports.SerialPort]::GetPortNames()

if ($ports.Count -eq 0) {
    Write-Host "[WARNING] No COM ports detected! Connect your ESP32 via USB." -ForegroundColor Red
    exit 1
}

Write-Host "Detected COM Port(s):" -ForegroundColor Green
for ($i = 0; $i -lt $ports.Count; $i++) {
    Write-Host "  [$i] $($ports[$i])" -ForegroundColor White
}

$selectedPort = $ports[0]
if ($ports.Count -gt 1) {
    $choice = Read-Host "`nEnter port number to flash (default 0 for $($ports[0]))"
    if ($choice -ne "" -and $choice -lt $ports.Count) {
        $selectedPort = $ports[[int]$choice]
    }
}
Write-Host "Target Port Selected: $selectedPort" -ForegroundColor Cyan

# 2. Locate PlatformIO executable
$pioPath = "C:\Users\asus\.platformio\penv\Scripts\platformio.exe"
if (-not (Test-Path $pioPath)) {
    $pioPath = "platformio"
}

# 3. Compile & Upload
Write-Host "`n[STEP 2] Compiling & Uploading firmware to $selectedPort..." -ForegroundColor Yellow
& $pioPath run -d "$PSScriptRoot" -e hardware --target upload --upload-port $selectedPort
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n[ERROR] Upload failed! Hold the 'BOOT' button on your ESP32 board while connecting." -ForegroundColor Red
    exit 1
}

Write-Host "`n==================================================================" -ForegroundColor Green
Write-Host ">>> FLASHING COMPLETED SUCCESSFULLY! <<<" -ForegroundColor Green
Write-Host ">>> Connect to Wi-Fi 'AquaTransit-Node' (pass: water1234) -> http://192.168.4.1 <<<" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Green

# 4. Open Serial Monitor
$openMonitor = Read-Host "`nDo you want to start the Serial Monitor now? (Y/n)"
if ($openMonitor -eq "" -or $openMonitor.ToLower() -eq "y") {
    & $pioPath device monitor -d "$PSScriptRoot" --port $selectedPort -b 115200
}
