from PySide6.QtWidgets import QWidget, QVBoxLayout, QTableWidget, QTableWidgetItem, QPushButton, QHBoxLayout, QHeaderView, QFileDialog
import db.database as db
import os

class HistoryTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        # --- Table ---
        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(["Timestamp", "Type", "GPU", "Precision", "Score/Time", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)
        
        # --- Controls ---
        controls_layout = QHBoxLayout()
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.load_data)
        
        self.export_csv_btn = QPushButton("Export to CSV")
        self.export_csv_btn.clicked.connect(self.export_csv)
        
        self.export_json_btn = QPushButton("Export to JSON")
        self.export_json_btn.clicked.connect(self.export_json)
        
        controls_layout.addWidget(self.refresh_btn)
        controls_layout.addWidget(self.export_csv_btn)
        controls_layout.addWidget(self.export_json_btn)
        
        layout.addLayout(controls_layout)
        
        self.load_data()

    def load_data(self):
        history = db.fetch_history()
        self.table.setRowCount(len(history))
        
        for row, data in enumerate(history):
            self.table.setItem(row, 0, QTableWidgetItem(str(data.get("timestamp", ""))[:19]))
            self.table.setItem(row, 1, QTableWidgetItem(str(data.get("test_type", ""))))
            self.table.setItem(row, 2, QTableWidgetItem(str(data.get("gpu_name", ""))))
            self.table.setItem(row, 3, QTableWidgetItem(str(data.get("precision", "N/A"))))
            
            score_text = ""
            if data.get("test_type") == "GEMM" and data.get("tflops") is not None:
                score_text = f"{data.get('tflops')} TFLOPS ({data.get('duration')}s)"
            elif data.get("test_type") == "VRAM" and data.get("vram_limit_mb") is not None:
                score_text = f"Allocated: {data.get('vram_limit_mb')} MB"
            elif data.get("test_type") == "INFERENCE" and data.get("throughput") is not None:
                score_text = f"{data.get('throughput')} img/s"
                
            self.table.setItem(row, 4, QTableWidgetItem(score_text))
            self.table.setItem(row, 5, QTableWidgetItem(str(data.get("status", ""))))

    def export_csv(self):
        filepath, _ = QFileDialog.getSaveFileName(self, "Export CSV", "", "CSV Files (*.csv)")
        if filepath:
            db.export_history(filepath, format="csv")
            
    def export_json(self):
        filepath, _ = QFileDialog.getSaveFileName(self, "Export JSON", "", "JSON Files (*.json)")
        if filepath:
            db.export_history(filepath, format="json")
