from PySide6.QtWidgets import QMainWindow, QTabWidget, QVBoxLayout, QWidget
from gui.dashboard import Dashboard
from gui.benchmarking import Benchmarking
from gui.history import HistoryTab
from telemetry.monitor_thread import TelemetryMonitorThread
from benchmarker.benchmark_thread import BenchmarkThread
import db.database as db
import copy

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GPU Telemetry & Benchmarking")
        self.setMinimumSize(900, 700)
        
        # Initialize Database
        db.init_db()
        
        self.init_ui()
        self.init_telemetry()
        
        self.benchmark_thread = None
        
    def init_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        
        self.dashboard_tab = Dashboard()
        self.benchmarking_tab = Benchmarking()
        self.history_tab = HistoryTab()
        
        self.tabs.addTab(self.dashboard_tab, "Dashboard")
        self.tabs.addTab(self.benchmarking_tab, "Benchmarking")
        self.tabs.addTab(self.history_tab, "History")
        
        # Connect Benchmark Signals
        self.benchmarking_tab.start_benchmark.connect(self.start_benchmark)
        self.benchmarking_tab.cancel_benchmark.connect(self.cancel_benchmark)
        
    def init_telemetry(self):
        self.telemetry_thread = TelemetryMonitorThread(refresh_rate_ms=1000)
        self.telemetry_thread.telemetry_data.connect(self.dashboard_tab.update_telemetry)
        self.telemetry_thread.start()
        
        self.latest_gpu_name = "Unknown GPU"
        self.telemetry_thread.telemetry_data.connect(self._update_latest_gpu)
        
    def _update_latest_gpu(self, data):
        if data.get("gpu"):
            self.latest_gpu_name = data["gpu"]["name"]

    def start_benchmark(self, test_type, params):
        if self.benchmark_thread and self.benchmark_thread.isRunning():
            return
            
        self.benchmark_thread = BenchmarkThread(test_type, params)
        self.benchmark_thread.progress.connect(self.benchmarking_tab.on_benchmark_progress)
        self.benchmark_thread.result.connect(self.benchmarking_tab.on_benchmark_result)
        self.benchmark_thread.result.connect(self.save_benchmark_result)
        self.benchmark_thread.error.connect(self.benchmarking_tab.on_benchmark_error)
        
        self.benchmark_thread.start()
        
    def cancel_benchmark(self):
        if self.benchmark_thread and self.benchmark_thread.isRunning():
            self.benchmark_thread.cancel()

    def save_benchmark_result(self, result):
        record = copy.deepcopy(result)
        record["gpu_name"] = self.latest_gpu_name
        
        if "max_allocated_mb" in record:
            record["vram_limit_mb"] = record["max_allocated_mb"]
            
        db.insert_benchmark(record)
        self.history_tab.load_data()

    def closeEvent(self, event):
        if self.telemetry_thread:
            self.telemetry_thread.stop()
        if self.benchmark_thread and self.benchmark_thread.isRunning():
            self.benchmark_thread.cancel()
            self.benchmark_thread.wait()
        event.accept()
