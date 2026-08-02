import time
import psutil
try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
except Exception:
    NVML_AVAILABLE = False

from PySide6.QtCore import QThread, Signal

class TelemetryMonitorThread(QThread):
    telemetry_data = Signal(dict)

    def __init__(self, refresh_rate_ms=1000, parent=None):
        super().__init__(parent)
        self.refresh_rate_ms = refresh_rate_ms
        self.running = True
        
        self.nvml_initialized = False
        if NVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self.nvml_initialized = True
            except pynvml.NVMLError:
                pass

        self.gpu_count = 0
        if self.nvml_initialized:
            try:
                self.gpu_count = pynvml.nvmlDeviceGetCount()
            except pynvml.NVMLError:
                self.gpu_count = 0

        self.selected_gpu_idx = 0

    def set_gpu_index(self, idx):
        if 0 <= idx < self.gpu_count:
            self.selected_gpu_idx = idx

    def run(self):
        while self.running:
            data = {
                "cpu": self.get_cpu_stats(),
                "gpu": self.get_gpu_stats()
            }
            self.telemetry_data.emit(data)
            time.sleep(self.refresh_rate_ms / 1000.0)

    def get_cpu_stats(self):
        cpu_percent = psutil.cpu_percent(interval=None)
        per_core = psutil.cpu_percent(interval=None, percpu=True)
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        
        return {
            "usage_percent": cpu_percent,
            "per_core": per_core,
            "ram_used_mb": mem.used / (1024 * 1024),
            "ram_total_mb": mem.total / (1024 * 1024),
            "ram_percent": mem.percent,
            "swap_used_mb": swap.used / (1024 * 1024),
            "swap_percent": swap.percent
        }

    def get_gpu_stats(self):
        if not self.nvml_initialized or self.gpu_count == 0:
            return None
        
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.selected_gpu_idx)
            name = pynvml.nvmlDeviceGetName(handle)
            # Some nvml versions return bytes
            if isinstance(name, bytes):
                name = name.decode('utf-8')
                
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0 # Watts
            except pynvml.NVMLError:
                power = 0.0
                
            try:
                power_limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
            except pynvml.NVMLError:
                power_limit = 0.0
                
            try:
                fan_speed = pynvml.nvmlDeviceGetFanSpeed(handle)
            except pynvml.NVMLError:
                fan_speed = 0

            return {
                "name": name,
                "utilization_percent": utilization.gpu,
                "vram_used_mb": memory.used / (1024 * 1024),
                "vram_total_mb": memory.total / (1024 * 1024),
                "temperature_c": temp,
                "power_w": power,
                "power_limit_w": power_limit,
                "fan_speed_percent": fan_speed
            }
        except pynvml.NVMLError:
            return None

    def stop(self):
        self.running = False
        if self.nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
        self.wait()
