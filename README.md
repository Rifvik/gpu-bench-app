<h1 align="center">GPU Telemetry & Benchmarking Desktop App</h1>

<p align="center">
  <strong>NEW in v2 (<code>rust-tauri/</code>):</strong> Native <strong>Rust + <code>wgpu</code> + Tauri v2</strong> rewrite (<strong>6.58 MB</strong> single <code>.exe</code> vs. multi-GB PyTorch bundle) with cross-vendor <strong>NVIDIA / AMD / Intel</strong> DX12 &amp; Vulkan WGSL compute shaders (Tiled FP32 GEMM, STREAM Triad VRAM Bandwidth, 3-Layer MLP Inference, Safe VRAM Stress, Sustained Thermal/TFLOPS-per-Watt Stress), live NVML throttle detection, bundled SQLite history, and HTML Hardware Scorecard export. Build directly with <code>cd rust-tauri\src-tauri &amp;&amp; cargo build --release</code>.
</p>

<p align="center">
  A high-performance desktop application for monitoring system hardware telemetry and stress-testing GPU compute performance on Windows.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python Version">
  <img src="https://img.shields.io/badge/PySide6-GUI-green?logo=qt" alt="PySide6">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-red?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License">
</p>

---

## ⚡ Overview

The **GPU Telemetry & Benchmarking App** provides developers and researchers with a seamless way to monitor their hardware's real-time performance and benchmark their NVIDIA GPUs utilizing PyTorch. Whether you are tracking thermals during a heavy training run or benchmarking FP32 matrix math throughput, this tool delivers actionable metrics in a sleek, dark-mode user interface.

## ✨ Features

- **Hardware Telemetry Dashboard**: Real-time graphs for GPU Temperature, VRAM allocation, and Power Consumption powered by `pyqtgraph`.
- **Thermal Safety Alerts**: Automatic visual indicators when GPU temperatures exceed safe thresholds (>85°C).
- **PyTorch Benchmark Suite**:
  - **GEMM Matrix Math**: Test FP32, FP16, and BF16 raw TFLOPS throughput across custom matrix sizes.
  - **VRAM Stress Test**: Gracefully stress-test VRAM capacity without crashing via OOM exception interception.
  - **Inference Latency Test**: Mock deep learning forward passes to calculate latency (ms) and throughput (images/sec).
- **Historical Data**: Benchmark scores are saved to a local SQLite database, with one-click exports to CSV or JSON.
- **Multithreaded GUI**: Heavy ML computations and telemetry polling run asynchronously via Qt Threads, ensuring the UI never freezes.
- **Standalone Executable**: Pre-configured build script to package the entire suite into a single `.exe` file.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have the following installed on your Windows machine:
- [Python 3.10+](https://www.python.org/downloads/)
- An NVIDIA GPU (for CUDA benchmarking and full `pynvml` telemetry support)
- NVIDIA Drivers / CUDA Toolkit

### Installation

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/Rifvik/gpu-bench-app.git
   cd gpu-bench-app
   ```

2. **Create a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

### Running the App

To run the application directly from the source code:
```powershell
python main.py
```

### Building the Executable

To package the application into a standalone Windows executable (`.exe`):
```powershell
python build.py
```
*The output file `GpuBench.exe` will be located in the `dist/` directory.*

---

## 📂 Architecture Overview

```text
gpu-bench-app/
│
├── main.py                          # Application entry point
├── build.py                         # PyInstaller packaging script
├── requirements.txt                 # Project dependencies
│
├── benchmarker/                     # PyTorch Benchmarking Logic
│   ├── benchmark_thread.py          # QThread wrapper for async execution
│   └── suite.py                     # GEMM, VRAM, and Inference test functions
│
├── db/                              # Data Persistence
│   └── database.py                  # SQLite initialization and history tracking
│
├── gui/                             # User Interface (PySide6)
│   ├── benchmarking.py              # Configuration and benchmarking tab
│   ├── dashboard.py                 # Telemetry graphs and hardware info tab
│   ├── history.py                   # Score tracking and CSV export tab
│   └── main_window.py               # Main window layout assembly
│
└── telemetry/                       # Hardware Polling
    └── monitor_thread.py            # Async polling via pynvml and psutil
```

---

## 🤝 Contributing

Contributions are welcome! If you'd like to improve the graphs, add more detailed benchmarks, or support AMD GPUs, please feel free to fork this repository and submit a Pull Request.

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).
