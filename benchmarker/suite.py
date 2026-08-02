import time
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

def get_cuda_info():
    if not TORCH_AVAILABLE:
        return {"available": False, "error": "PyTorch not installed"}
    
    available = torch.cuda.is_available()
    info = {
        "available": available,
        "torch_version": torch.__version__,
    }
    if available:
        info["cuda_version"] = torch.version.cuda
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)
    return info

def run_gemm_benchmark(size=8192, precision="FP32", iterations=10, progress_callback=None, cancel_check=None):
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        raise Exception("CUDA not available for benchmarking.")

    dtype = torch.float32
    if precision == "FP16":
        dtype = torch.float16
    elif precision == "BF16":
        dtype = torch.bfloat16
    
    device = torch.device("cuda")

    # Warmup
    a = torch.randn(size, size, dtype=dtype, device=device)
    b = torch.randn(size, size, dtype=dtype, device=device)
    torch.cuda.synchronize()
    
    start_time = time.time()
    for i in range(iterations):
        if cancel_check and cancel_check():
            raise InterruptedError("Benchmark cancelled by user.")
            
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        if progress_callback:
            progress_callback(int((i + 1) / iterations * 100))
            
    end_time = time.time()
    
    duration = end_time - start_time
    # 2 * N^3 operations for matrix multiplication
    flops_per_iter = 2 * (size ** 3)
    total_flops = flops_per_iter * iterations
    tflops = (total_flops / duration) / 1e12
    
    # clear memory
    del a, b, c
    torch.cuda.empty_cache()
    
    return {
        "tflops": round(tflops, 2),
        "duration": round(duration, 3)
    }

def run_vram_stress_test(max_vram_mb=None, progress_callback=None, cancel_check=None):
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        raise Exception("CUDA not available for benchmarking.")
        
    device = torch.device("cuda")
    tensors = []
    
    # 100 MB blocks of FP32 (each float is 4 bytes)
    # 100 MB = 25,000,000 floats.
    block_elements = 25000000 
    allocated_mb = 0
    
    try:
        while True:
            if cancel_check and cancel_check():
                break
            
            if max_vram_mb and allocated_mb >= max_vram_mb:
                break
                
            t = torch.randn(block_elements, dtype=torch.float32, device=device)
            tensors.append(t)
            allocated_mb += 100
            
            if progress_callback:
                if max_vram_mb:
                    progress_callback(int((allocated_mb / max_vram_mb) * 100))
                else:
                    # just spin the progress if unbounded
                    progress_callback(allocated_mb % 100)
                    
            time.sleep(0.01) # small sleep to allow thread interruption
    except torch.cuda.OutOfMemoryError:
        pass # Expected outcome if unbounded
    except Exception as e:
        raise e
    finally:
        del tensors
        torch.cuda.empty_cache()
        
    return {
        "max_allocated_mb": allocated_mb
    }

def run_inference_latency(batch_size=32, iterations=50, progress_callback=None, cancel_check=None):
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        raise Exception("CUDA not available for benchmarking.")

    device = torch.device("cuda")
    
    # Simple linear model to simulate forward pass
    model = nn.Sequential(
        nn.Linear(2048, 2048),
        nn.ReLU(),
        nn.Linear(2048, 2048),
        nn.ReLU(),
        nn.Linear(2048, 1000)
    ).to(device)
    model.eval()
    
    x = torch.randn(batch_size, 2048, device=device)
    
    # Warmup
    for _ in range(5):
        _ = model(x)
    torch.cuda.synchronize()
    
    start_time = time.time()
    for i in range(iterations):
        if cancel_check and cancel_check():
            raise InterruptedError("Benchmark cancelled by user.")
        
        with torch.no_grad():
            _ = model(x)
        torch.cuda.synchronize()
        
        if progress_callback:
            progress_callback(int((i + 1) / iterations * 100))
            
    end_time = time.time()
    
    duration = end_time - start_time
    total_samples = batch_size * iterations
    throughput = total_samples / duration
    latency_ms = (duration / iterations) * 1000
    
    del model, x
    torch.cuda.empty_cache()
    
    return {
        "throughput": round(throughput, 2),
        "latency_ms": round(latency_ms, 2)
    }
