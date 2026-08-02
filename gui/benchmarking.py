from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                                 QPushButton, QComboBox, QProgressBar, QTextEdit, QGroupBox, QFormLayout, QSpinBox)
from PySide6.QtCore import Qt, Signal
from benchmarker.suite import get_cuda_info

class Benchmarking(QWidget):
    start_benchmark = Signal(str, dict)
    cancel_benchmark = Signal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()
        self.update_cuda_info()
        
    def init_ui(self):
        main_layout = QVBoxLayout(self)
        
        # --- CUDA Info ---
        self.cuda_info_label = QLabel("Checking CUDA...")
        self.cuda_info_label.setStyleSheet("padding: 10px; background-color: #2e2e2e; border-radius: 5px;")
        main_layout.addWidget(self.cuda_info_label)
        
        # --- Settings ---
        settings_group = QGroupBox("Benchmark Configuration")
        form_layout = QFormLayout()
        
        self.test_type_combo = QComboBox()
        self.test_type_combo.addItems(["GEMM Matrix Math", "VRAM Stress Test", "Inference Latency"])
        self.test_type_combo.currentIndexChanged.connect(self.on_test_type_changed)
        
        self.precision_combo = QComboBox()
        self.precision_combo.addItems(["FP32", "FP16", "BF16"])
        
        self.matrix_size_spin = QSpinBox()
        self.matrix_size_spin.setRange(1024, 32768)
        self.matrix_size_spin.setSingleStep(1024)
        self.matrix_size_spin.setValue(8192)
        
        form_layout.addRow("Test Type:", self.test_type_combo)
        form_layout.addRow("Precision (GEMM):", self.precision_combo)
        form_layout.addRow("Matrix Size (GEMM):", self.matrix_size_spin)
        
        settings_group.setLayout(form_layout)
        main_layout.addWidget(settings_group)
        
        # --- Controls ---
        controls_layout = QHBoxLayout()
        self.start_btn = QPushButton("Start Benchmark")
        self.start_btn.setStyleSheet("background-color: #2d5a27; color: white; padding: 10px; font-weight: bold;")
        self.start_btn.clicked.connect(self.on_start_clicked)
        
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setStyleSheet("background-color: #8c2a2a; color: white; padding: 10px; font-weight: bold;")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.on_cancel_clicked)
        
        controls_layout.addWidget(self.start_btn)
        controls_layout.addWidget(self.cancel_btn)
        main_layout.addLayout(controls_layout)
        
        # --- Progress & Logs ---
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4; font-family: monospace;")
        main_layout.addWidget(self.log_text)

    def on_test_type_changed(self, index):
        # Enable/Disable certain inputs based on test type
        test_type = self.test_type_combo.currentText()
        if "GEMM" in test_type:
            self.precision_combo.setEnabled(True)
            self.matrix_size_spin.setEnabled(True)
        else:
            self.precision_combo.setEnabled(False)
            self.matrix_size_spin.setEnabled(False)

    def update_cuda_info(self):
        info = get_cuda_info()
        if info.get("available"):
            text = f"PyTorch {info['torch_version']} | CUDA {info['cuda_version']} | Device: {info['device_name']}"
            self.cuda_info_label.setStyleSheet("padding: 10px; background-color: #1a4224; border-radius: 5px;")
        else:
            err = info.get("error", "No CUDA-capable GPU found.")
            text = f"CUDA Unavailable: {err}"
            self.cuda_info_label.setStyleSheet("padding: 10px; background-color: #4a1a1a; border-radius: 5px;")
            self.start_btn.setEnabled(False)
        self.cuda_info_label.setText(text)

    def log(self, message):
        self.log_text.append(message)

    def on_start_clicked(self):
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.log_text.clear()
        
        test_type_str = self.test_type_combo.currentText()
        params = {}
        
        if "GEMM" in test_type_str:
            test_type = "GEMM"
            params["precision"] = self.precision_combo.currentText()
            params["size"] = self.matrix_size_spin.value()
        elif "VRAM" in test_type_str:
            test_type = "VRAM"
            # No specific params for unbounded VRAM test
        elif "Inference" in test_type_str:
            test_type = "INFERENCE"
            params["batch_size"] = 32 # Hardcoded for UI simplicity for now
        
        self.log(f"Starting {test_type} benchmark with params: {params}")
        self.start_benchmark.emit(test_type, params)

    def on_cancel_clicked(self):
        self.cancel_btn.setEnabled(False)
        self.log("Cancelling benchmark... please wait.")
        self.cancel_benchmark.emit()
        
    def on_benchmark_progress(self, val):
        self.progress_bar.setValue(val)
        
    def on_benchmark_result(self, result):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.log(f"Benchmark finished: {result['status']}")
        
        for k, v in result.items():
            if k not in ["status", "test_type"]:
                self.log(f" - {k}: {v}")
                
    def on_benchmark_error(self, err_msg):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.log(f"ERROR: {err_msg}")
