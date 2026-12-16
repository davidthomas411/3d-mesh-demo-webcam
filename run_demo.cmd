@echo off
rem Webcam-only demo launcher (Windows, single NVIDIA GPU).
rem Runs without an Orbbec Femto Bolt depth camera (USE_DEPTH=0 by default):
rem ordinary webcam in -> 3D body mesh, SKEL/CT skeleton, deformed CT MPR, clinical DRR, reference shifts.
rem
rem Usage:
rem   run_demo.cmd           start server and auto-open browser when model is ready
rem   run_demo.cmd --fast    skip early intermediate decoder layers for lower latency
rem   run_demo.cmd --check   run pre-flight checks only and exit
setlocal EnableExtensions
set "DEMO=%~dp0"
set "FAST=%~dp0..\Fast-SAM-3D-Body"
if not exist "%FAST%\.venv\Scripts\python.exe" (
  if exist "C:\Users\DT\Documents\Thomas-lab\web-demo-skel\Fast-SAM-3D-Body\.venv\Scripts\python.exe" (
    set "FAST=C:\Users\DT\Documents\Thomas-lab\web-demo-skel\Fast-SAM-3D-Body"
  )
)
set "PY=%FAST%\.venv\Scripts\python.exe"
if not defined HOST set HOST=127.0.0.1
if not defined PORT set PORT=8097
if not defined USE_DEPTH set USE_DEPTH=0
set "ENGINE=%FAST%\checkpoints\sam-3d-body-dinov3\backbone_trt\backbone_dinov3_fp16_384.engine"

set "BODY_LAYERS=0,1,2"
set "CHECK_ONLY=0"
set "NO_OPEN=0"
for %%A in (%*) do (
  if /I "%%~A"=="--fast" set "BODY_LAYERS=2"
  if /I "%%~A"=="--check" set "CHECK_ONLY=1"
  if /I "%%~A"=="--no-open" set "NO_OPEN=1"
)

echo.
echo === Webcam Demo: Pre-flight Checks ===

if not exist "%PY%" (
  echo [STOP] No Python environment found at %PY%
  echo        See INSTALL.md section 2 to set up Fast-SAM-3D-Body.
  exit /b 1
)
if not exist "%FAST%\checkpoints\sam-3d-body-dinov3\model.ckpt" (
  echo [STOP] Missing %FAST%\checkpoints\sam-3d-body-dinov3\model.ckpt
  exit /b 1
)
if not exist "%FAST%\checkpoints\sam-3d-body-dinov3\assets\mhr_model.pt" (
  echo [STOP] Missing %FAST%\checkpoints\sam-3d-body-dinov3\assets\mhr_model.pt
  exit /b 1
)
if not exist "%FAST%\checkpoints\yolo\yolo11m-pose.pt" (
  echo [note] No YOLO weights at checkpoints\yolo\yolo11m-pose.pt; ultralytics will download them on startup.
) else (
  echo [ok]   YOLO pose weights found.
)

netstat -ano | findstr /R /C:":%PORT% .*LISTENING" >nul
if not errorlevel 1 (
  echo [STOP] Port %PORT% is already in use. Close the existing server or set PORT to another number.
  exit /b 1
)

if exist "%DEMO%atlas\skel.json" (echo [ok]   SKEL whole-body skeleton atlas found.) else (echo [note] No atlas\skel.json: showing CT-atlas bones.)
if exist "%DEMO%atlas\subjects\e0279\ct_volume.json" (echo [ok]   Real deformed CT volume found.) else (echo [note] No real CT volume: showing label CT slice.)
if exist "%DEMO%atlas\subjects\e0279\ct_pet.json" (echo [ok]   PET volume found.)

powershell -NoProfile -Command "try { $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop; $f = [math]::Round($os.FreeVirtualMemory/1MB,1); if($f -lt 10){Write-Host ('[WARN] Only '+$f+' GB of free system commit. Close heavy apps if CUDA load fails.')} else {Write-Host ('[ok]   Free system commit: '+$f+' GB')} } catch { Write-Host '[note] Could not query free system commit.' }"

if exist "%ENGINE%" (
  set USE_TRT_BACKBONE=1
  echo [ok]   TensorRT FP16 384 backbone engine found.
) else (
  set USE_TRT_BACKBONE=0
  echo [note] No TensorRT 384 engine found: running PyTorch backbone ^(~150-200 ms/frame^).
)
echo [ok]   Mode: USE_DEPTH=%USE_DEPTH% ^| decoder layers=%BODY_LAYERS%

if "%CHECK_ONLY%"=="1" exit /b 0

echo.
echo Starting server on http://%HOST%:%PORT% ...
echo Loading Fast SAM 3D Body takes ~30-90 seconds; your browser will open automatically when ready.
echo Press Ctrl+C in this window to stop the demo.
if "%NO_OPEN%"=="0" (
  start "" /B powershell -NoProfile -ExecutionPolicy Bypass -File "%DEMO%tools\open_when_ready.ps1" -Port %PORT%
)

cd /d "%FAST%"
set PYTHONPATH=%FAST%
set PYTHONIOENCODING=utf-8
set OMP_NUM_THREADS=8
set MKL_NUM_THREADS=8
set IMG_SIZE=384
set TRT_BACKBONE_PATH=./checkpoints/sam-3d-body-dinov3/backbone_trt/backbone_dinov3_fp16_384.engine
set USE_COMPILE=0
set BODY_INTERM_PRED_LAYERS=%BODY_LAYERS%
set HAND_INTERM_PRED_LAYERS=0,1
set KEYPOINT_PROMPT_INTERM_INTERVAL=999
set SKIP_KEYPOINT_PROMPT=1
set GPU_HAND_PREP=1
set MHR_NO_CORRECTIVES=1
set MHR_USE_CUDA_GRAPH=0
set FOV_MODEL=s
set FOV_LEVEL=0
set FOV_SIZE=512
set FOV_FAST=1
set FOV_TRT=0
set TRACK_BOX=1
set DETECT_EVERY=30
set CALIBRATION_FRAMES=15
set QUIET=1
"%PY%" "%DEMO%webcam_server.py"
