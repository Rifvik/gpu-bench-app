from PySide6.QtCore import QThread, Signal
from benchmarker.suite import run_gemm_benchmark, run_vram_stress_test, run_inference_latency
import traceback

class BenchmarkThread(QThread):
    progress = Signal(int)
    result = Signal(dict)
    error = Signal(str)
    
    def __init__(self, test_type, params, parent=None):
        super().__init__(parent)
        self.test_type = test_type
        self.params = params
        self._is_cancelled = False
        
    def cancel(self):
        self._is_cancelled = True
        
    def cancel_check(self):
        return self._is_cancelled
        
    def progress_callback(self, val):
        self.progress.emit(val)

    def run(self):
        try:
            res = {}
            if self.test_type == "GEMM":
                res = run_gemm_benchmark(
                    size=self.params.get("size", 8192),
                    precision=self.params.get("precision", "FP32"),
                    iterations=self.params.get("iterations", 10),
                    progress_callback=self.progress_callback,
                    cancel_check=self.cancel_check
                )
            elif self.test_type == "VRAM":
                res = run_vram_stress_test(
                    max_vram_mb=self.params.get("max_vram_mb", None),
                    progress_callback=self.progress_callback,
                    cancel_check=self.cancel_check
                )
            elif self.test_type == "INFERENCE":
                res = run_inference_latency(
                    batch_size=self.params.get("batch_size", 32),
                    iterations=self.params.get("iterations", 50),
                    progress_callback=self.progress_callback,
                    cancel_check=self.cancel_check
                )
            else:
                raise ValueError(f"Unknown test type: {self.test_type}")
                
            res["test_type"] = self.test_type
            res.update(self.params) # merge parameters into results
            
            if self._is_cancelled:
                res["status"] = "Cancelled"
            else:
                res["status"] = "Completed"
                self.progress.emit(100)
                
            self.result.emit(res)
            
        except InterruptedError:
            self.error.emit("Cancelled by user.")
        except Exception as e:
            self.error.emit(f"Error during benchmark: {str(e)}\n{traceback.format_exc()}")
