# Easy one-command launcher for AI Smart Spectacles (no manual venv activation or URL typing needed)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalVenv = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$ParentVenv = Join-Path (Split-Path -Parent $ProjectRoot) ".venv\Scripts\python.exe"
if (Test-Path $LocalVenv) {
    $VenvPython = $LocalVenv
} elseif (Test-Path $ParentVenv) {
    $VenvPython = $ParentVenv
} else {
    $VenvPython = "python"
}

Write-Host "`n=== AI Smart Spectacles Launcher ===" -ForegroundColor Cyan
Write-Host "1. Live ESP32-CAM (Auto-Connect + Detect + OCR + Voice)"
Write-Host "2. Live Laptop Webcam (No ESP32 needed)"
Write-Host "3. Analyze an Image File (Detect + OCR)"
Write-Host "4. Interactive PDF Reader (Live page viewer + Voice)"
Write-Host "5. Run All Automated Tests"
Write-Host "6. Run Object Detection FPS Benchmark"
Write-Host "7. Live ESP32-CAM with Custom IP"

$choice = Read-Host "Pick [1-7] (default 1)"
if ([string]::IsNullOrWhiteSpace($choice)) { $choice = "1" }

Push-Location $ProjectRoot
try {
    switch ($choice) {
        "1" { & $VenvPython "app.py" }
        "2" { & $VenvPython "app.py" --webcam }
        "3" {
            $img = (Read-Host "Enter image path").Trim('"')
            & $VenvPython "app.py" --image $img
        }
        "4" {
            $pdf = (Read-Host "Enter PDF path").Trim('"')
            & $VenvPython "app.py" --pdf $pdf
        }
        "5" { & $VenvPython "app.py" --test }
        "6" { & $VenvPython "detection/object_detection.py" --benchmark }
        "7" {
            $url = (Read-Host "Enter ESP32 stream URL (e.g. http://10.99.45.71:81/stream)").Trim()
            & $VenvPython "app.py" --source $url
        }
        default { Write-Host "Invalid choice: $choice" -ForegroundColor Red }
    }
} finally {
    Pop-Location
}
