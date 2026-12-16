@echo off
rem Webcam-only demo launcher (Windows). No Femto Bolt, no point cloud, no depth fit: an ordinary webcam in, the body mesh,
rem the skeleton, the DRR and the CT slice out. It is run_local.cmd plus pre-flight checks, and it opens the page for you.
rem
rem Needs, next to this repository: Fast-SAM-3D-Body with its .venv, checkpoints\sam-3d-body-dinov3 and checkpoints\yolo.
rem Uses the 384 TensorRT engine when it has been built, and runs without it when it has not (slower, same pictures).
rem Usage: run_demo.cmd            then wait for the page to open, and press "Start webcam and inference".
rem        run_demo.cmd --check  prints what the checks looked at and stops.
setlocal EnableExtensions
set "DEMO=%~dp0"
set "FAST=%~dp0..\Fast-SAM-3D-Body"
set "PY=%FAST%\.venv\Scripts\python.exe"
if not defined HOST set HOST=127.0.0.1
if not defined PORT set PORT=8097
set "ENGINE=%FAST%\checkpoints\sam-3d-body-dinov3\backbone_trt\backbone_dinov3_fp16_384.engine"

echo.
echo === Webcam demo: pre-flight checks ===

if not exist "%PY%" (
  echo [STOP] No Python environment at %PY%
  echo        Create it as described in INSTALL.md section 2, then run this again.
  exit /b 1
)
if not exist "%FAST%\checkpoints\sam-3d-body-dinov3\model.ckpt" (
  echo [STOP] Missing %FAST%\checkpoints\sam-3d-body-dinov3\model.ckpt
  echo        The SAM 3D Body checkpoint comes from Hugging Face, see INSTALL.md section 3.
  exit /b 1
)
if not exist "%FAST%\checkpoints\sam-3d-body-dinov3\assets\mhr_model.pt" (
  echo [STOP] Missing %FAST%\checkpoints\sam-3d-body-dinov3\assets\mhr_model.pt
  exit /b 1
)
if not exist "%FAST%\checkpoints\yolo\yolo11m-pose.pt" echo [note] No YOLO weights at checkpoints\yolo\yolo11m-pose.pt; ultralytics will try to download them.

rem another copy of the server still running would hold the GPU and the port
netstat -ano | findstr /R /C:":%PORT% .*LISTENING" >nul
if not errorlevel 1 (
  echo [STOP] Port %PORT% is already in use. Is an earlier demo still running? Close it, or set PORT to another number.
  exit /b 1
)

rem what is present decides what the page can show
if exist "%DEMO%atlas\skel.json" (echo [ok]   SKEL skeleton atlas found.) else (echo [note] No atlas\skel.json: the page shows the CT-atlas bones instead of SKEL.)
if exist "%DEMO%atlas\subjects\e0279\ct_volume.json" (echo [ok]   Real CT volume found.) else (echo [note] No atlas\subjects\e0279\ct_volume.json: the CT panel shows the flat label slice.)

rem Windows needs system commit as well as GPU memory to load the model; a small page file makes the load fail with "CUDA out of memory"
powershell -NoProfile -Command "$f=[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB,1); if($f -lt 12){Write-Host ('[WARN] Only '+$f+' GB of system commit is free. Close other apps or enlarge the page file, or the model may fail to load.')} else {Write-Host ('[ok]   System commit free: '+$f+' GB')}"

if exist "%ENGINE%" (
  set USE_TRT_BACKBONE=1
  echo [ok]   TensorRT engine found: using it.
) else (
  set USE_TRT_BACKBONE=0
  echo [note] No TensorRT engine: running without it, expect roughly 150-200 ms per frame.
)
if /I "%~1"=="--check" exit /b 0

echo.
echo Starting the server. Loading the model takes a minute or two; the page opens by itself when it is ready.
echo Leave this window open. Press Ctrl+C in it to stop the demo.
start "" /B powershell -NoProfile -ExecutionPolicy Bypass -File "%DEMO%tools\open_when_ready.ps1" -Port %PORT%

cd /d "%FAST%"
set PYTHONPATH=%FAST%
set PYTHONIOENCODING=utf-8
set OMP_NUM_THREADS=8
set MKL_NUM_THREADS=8
rem model: 384 input, all three intermediate body predictions (accuracy)
set IMG_SIZE=384
set TRT_BACKBONE_PATH=./checkpoints/sam-3d-body-dinov3/backbone_trt/backbone_dinov3_fp16_384.engine
set USE_COMPILE=0
set BODY_INTERM_PRED_LAYERS=0,1,2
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
rem server: person box from the previous mesh, detector only every 30 frames, no per-frame debug prints
set TRACK_BOX=1
set DETECT_EVERY=30
set QUIET=1
"%PY%" "%DEMO%webcam_server.py"
