from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox, QGridLayout
from PySide6.QtCore import Qt
import pyqtgraph as pg

class Dashboard(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()
        
    def init_ui(self):
        main_layout = QVBoxLayout(self)
        
        # --- Hardware Info Header ---
        info_group = QGroupBox("Hardware Info")
        info_layout = QGridLayout()
        
        self.gpu_name_label = QLabel("GPU: N/A")
        self.gpu_name_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        
        self.gpu_util_label = QLabel("Utilization: 0%")
        self.gpu_temp_label = QLabel("Temperature: 0°C")
        self.gpu_vram_label = QLabel("VRAM: 0 / 0 MB")
        self.gpu_power_label = QLabel("Power: 0 W")
        
        info_layout.addWidget(self.gpu_name_label, 0, 0, 1, 4)
        info_layout.addWidget(self.gpu_util_label, 1, 0)
        info_layout.addWidget(self.gpu_temp_label, 1, 1)
        info_layout.addWidget(self.gpu_vram_label, 1, 2)
        info_layout.addWidget(self.gpu_power_label, 1, 3)
        
        info_group.setLayout(info_layout)
        main_layout.addWidget(info_group)
        
        # --- Graphs ---
        graphs_layout = QVBoxLayout()
        
        # Common plot settings
        pg.setConfigOption('background', '#1e1e1e')
        pg.setConfigOption('foreground', '#d4d4d4')
        
        # Temp Graph
        self.temp_plot = pg.PlotWidget(title="GPU Temperature (°C)")
        self.temp_plot.showGrid(x=True, y=True)
        self.temp_plot.setYRange(0, 100)
        self.temp_curve = self.temp_plot.plot(pen=pg.mkPen(color='r', width=2))
        self.temp_data = []
        
        # VRAM Graph
        self.vram_plot = pg.PlotWidget(title="VRAM Usage (MB)")
        self.vram_plot.showGrid(x=True, y=True)
        self.vram_curve = self.vram_plot.plot(pen=pg.mkPen(color='g', width=2))
        self.vram_data = []
        
        # Power Graph
        self.power_plot = pg.PlotWidget(title="Power Draw (W)")
        self.power_plot.showGrid(x=True, y=True)
        self.power_curve = self.power_plot.plot(pen=pg.mkPen(color='y', width=2))
        self.power_data = []
        
        graphs_layout.addWidget(self.temp_plot)
        graphs_layout.addWidget(self.vram_plot)
        graphs_layout.addWidget(self.power_plot)
        
        main_layout.addLayout(graphs_layout)
        
        # MAX data points
        self.max_data_points = 60 

    def update_telemetry(self, data):
        gpu_data = data.get("gpu")
        if gpu_data:
            self.gpu_name_label.setText(f"GPU: {gpu_data['name']}")
            self.gpu_util_label.setText(f"Utilization: {gpu_data['utilization_percent']}%")
            self.gpu_vram_label.setText(f"VRAM: {int(gpu_data['vram_used_mb'])} / {int(gpu_data['vram_total_mb'])} MB")
            
            temp = gpu_data['temperature_c']
            power = gpu_data['power_w']
            
            # Thermal Warning
            if temp >= 85:
                self.gpu_temp_label.setStyleSheet("color: red; font-weight: bold;")
                self.gpu_temp_label.setText(f"Temperature: {temp}°C (WARNING)")
            else:
                self.gpu_temp_label.setStyleSheet("")
                self.gpu_temp_label.setText(f"Temperature: {temp}°C")
                
            self.gpu_power_label.setText(f"Power: {power:.1f} W")
            
            # Update graphs
            self.temp_data.append(temp)
            self.vram_data.append(gpu_data['vram_used_mb'])
            self.power_data.append(power)
            
            if len(self.temp_data) > self.max_data_points:
                self.temp_data.pop(0)
                self.vram_data.pop(0)
                self.power_data.pop(0)
                
            self.temp_curve.setData(self.temp_data)
            self.vram_curve.setData(self.vram_data)
            self.power_curve.setData(self.power_data)
            
            # Dynamically set VRAM plot upper limit
            self.vram_plot.setYRange(0, gpu_data['vram_total_mb'])
