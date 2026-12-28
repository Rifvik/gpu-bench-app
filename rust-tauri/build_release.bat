@echo off
cd /d "%~dp0src-tauri"
echo Building GPU Bench v2 (Rust + wgpu + Tauri v2) release binary...
cargo build --release
if errorlevel 1 (
    echo Build failed!
    pause
    exit /b 1
)
echo.
echo Built native binary: %~dp0src-tauri\target\release\gpu-bench.exe
