use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use sysinfo::System;

#[derive(Debug, Clone, Serialize, Default)]
pub struct CpuTelemetry {
    pub usage_pct: f32,
    pub per_core: Vec<f32>,
    pub ram_used_mb: f32,
    pub ram_total_mb: f32,
    pub ram_pct: f32,
    pub swap_used_mb: f32,
    pub swap_total_mb: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuTelemetry {
    pub index: usize,
    pub name: String,
    pub utilization_pct: u32,
    pub mem_util_pct: u32,
    pub vram_used_mb: f32,
    pub vram_total_mb: f32,
    pub temperature_c: f32,
    pub power_w: f32,
    pub power_limit_w: f32,
    pub fan_speed_pct: u32,
    pub graphics_clock_mhz: u32,
    pub memory_clock_mhz: u32,
    pub pcie_gen: u32,
    pub pcie_width: u32,
    pub throttle_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct TelemetryFrame {
    pub cpu: CpuTelemetry,
    pub gpu: Option<GpuTelemetry>,
    pub nvml_gpu_count: usize,
    pub nvml_gpu_names: Vec<String>,
}

#[cfg(windows)]
mod dynamic_nvml {
    use super::GpuTelemetry;
    use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr};
    use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    #[repr(C)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    #[repr(C)]
    struct NvmlMemory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    type FnInit = unsafe extern "C" fn() -> c_int;
    type FnShutdown = unsafe extern "C" fn() -> c_int;
    type FnGetCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
    type FnGetHandle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
    type FnGetName = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
    type FnGetUtil = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int;
    type FnGetMem = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
    type FnGetTemp = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    type FnGetPower = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
    type FnGetFan = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
    type FnGetClock = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    type FnGetPcie = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
    type FnGetThrottle = unsafe extern "C" fn(*mut c_void, *mut c_ulonglong) -> c_int;

    pub struct NvmlSession {
        module: HMODULE,
        handles: Vec<*mut c_void>,
        pub names: Vec<String>,
        fn_shutdown: FnShutdown,
        fn_get_util: FnGetUtil,
        fn_get_mem: FnGetMem,
        fn_get_temp: FnGetTemp,
        fn_get_power: Option<FnGetPower>,
        fn_get_power_limit: Option<FnGetPower>,
        fn_get_fan: Option<FnGetFan>,
        fn_get_clock: Option<FnGetClock>,
        fn_get_pcie_gen: Option<FnGetPcie>,
        fn_get_pcie_width: Option<FnGetPcie>,
        fn_get_throttle: Option<FnGetThrottle>,
    }

    unsafe impl Send for NvmlSession {}

    impl NvmlSession {
        pub fn try_load() -> Option<Self> {
            unsafe {
                let wide: Vec<u16> = "nvml.dll\0".encode_utf16().collect();
                let module = LoadLibraryW(wide.as_ptr());
                if module.is_null() {
                    return None;
                }

                let init_sym = GetProcAddress(module, c"nvmlInit_v2".as_ptr() as *const u8)
                    .or_else(|| GetProcAddress(module, c"nvmlInit".as_ptr() as *const u8))?;
                let shutdown_sym = GetProcAddress(module, c"nvmlShutdown".as_ptr() as *const u8)?;
                let count_sym =
                    GetProcAddress(module, c"nvmlDeviceGetCount_v2".as_ptr() as *const u8)
                        .or_else(|| {
                            GetProcAddress(module, c"nvmlDeviceGetCount".as_ptr() as *const u8)
                        })?;
                let handle_sym =
                    GetProcAddress(module, c"nvmlDeviceGetHandleByIndex_v2".as_ptr() as *const u8)
                        .or_else(|| {
                            GetProcAddress(
                                module,
                                c"nvmlDeviceGetHandleByIndex".as_ptr() as *const u8,
                            )
                        })?;
                let name_sym =
                    GetProcAddress(module, c"nvmlDeviceGetName".as_ptr() as *const u8)?;
                let util_sym = GetProcAddress(
                    module,
                    c"nvmlDeviceGetUtilizationRates".as_ptr() as *const u8,
                )?;
                let mem_sym =
                    GetProcAddress(module, c"nvmlDeviceGetMemoryInfo".as_ptr() as *const u8)?;
                let temp_sym =
                    GetProcAddress(module, c"nvmlDeviceGetTemperature".as_ptr() as *const u8)?;

                let fn_init: FnInit = std::mem::transmute(init_sym);
                let fn_shutdown: FnShutdown = std::mem::transmute(shutdown_sym);
                let fn_get_count: FnGetCount = std::mem::transmute(count_sym);
                let fn_get_handle: FnGetHandle = std::mem::transmute(handle_sym);
                let fn_get_name: FnGetName = std::mem::transmute(name_sym);
                let fn_get_util: FnGetUtil = std::mem::transmute(util_sym);
                let fn_get_mem: FnGetMem = std::mem::transmute(mem_sym);
                let fn_get_temp: FnGetTemp = std::mem::transmute(temp_sym);

                let fn_get_power: Option<FnGetPower> =
                    GetProcAddress(module, c"nvmlDeviceGetPowerUsage".as_ptr() as *const u8)
                        .map(|p| std::mem::transmute(p));
                let fn_get_power_limit: Option<FnGetPower> = GetProcAddress(
                    module,
                    c"nvmlDeviceGetEnforcedPowerLimit".as_ptr() as *const u8,
                )
                .map(|p| std::mem::transmute(p));
                let fn_get_fan: Option<FnGetFan> =
                    GetProcAddress(module, c"nvmlDeviceGetFanSpeed".as_ptr() as *const u8)
                        .map(|p| std::mem::transmute(p));
                let fn_get_clock: Option<FnGetClock> =
                    GetProcAddress(module, c"nvmlDeviceGetClockInfo".as_ptr() as *const u8)
                        .map(|p| std::mem::transmute(p));
                let fn_get_pcie_gen: Option<FnGetPcie> = GetProcAddress(
                    module,
                    c"nvmlDeviceGetCurrPcieLinkGeneration".as_ptr() as *const u8,
                )
                .map(|p| std::mem::transmute(p));
                let fn_get_pcie_width: Option<FnGetPcie> = GetProcAddress(
                    module,
                    c"nvmlDeviceGetCurrPcieLinkWidth".as_ptr() as *const u8,
                )
                .map(|p| std::mem::transmute(p));
                let fn_get_throttle: Option<FnGetThrottle> = GetProcAddress(
                    module,
                    c"nvmlDeviceGetCurrentClocksThrottleReasons".as_ptr() as *const u8,
                )
                .map(|p| std::mem::transmute(p));

                if fn_init() != 0 {
                    FreeLibrary(module);
                    return None;
                }

                let mut count: c_uint = 0;
                if fn_get_count(&mut count) != 0 || count == 0 {
                    fn_shutdown();
                    FreeLibrary(module);
                    return None;
                }

                let mut handles = Vec::new();
                let mut names = Vec::new();
                for i in 0..count {
                    let mut h: *mut c_void = std::ptr::null_mut();
                    if fn_get_handle(i, &mut h) == 0 && !h.is_null() {
                        let mut buf = [0 as c_char; 96];
                        let name = if fn_get_name(h, buf.as_mut_ptr(), 96) == 0 {
                            CStr::from_ptr(buf.as_ptr()).to_string_lossy().to_string()
                        } else {
                            format!("NVIDIA GPU #{i}")
                        };
                        handles.push(h);
                        names.push(name);
                    }
                }

                if handles.is_empty() {
                    fn_shutdown();
                    FreeLibrary(module);
                    return None;
                }

                Some(Self {
                    module,
                    handles,
                    names,
                    fn_shutdown,
                    fn_get_util,
                    fn_get_mem,
                    fn_get_temp,
                    fn_get_power,
                    fn_get_power_limit,
                    fn_get_fan,
                    fn_get_clock,
                    fn_get_pcie_gen,
                    fn_get_pcie_width,
                    fn_get_throttle,
                })
            }
        }

        pub fn poll(&self, idx: usize) -> Option<GpuTelemetry> {
            let i = idx.min(self.handles.len().saturating_sub(1));
            let h = *self.handles.get(i)?;
            unsafe {
                let mut util = NvmlUtilization { gpu: 0, memory: 0 };
                let _ = (self.fn_get_util)(h, &mut util);

                let mut mem = NvmlMemory { total: 0, free: 0, used: 0 };
                let _ = (self.fn_get_mem)(h, &mut mem);

                let mut temp: c_uint = 0;
                let _ = (self.fn_get_temp)(h, 0, &mut temp);

                let power_w = self
                    .fn_get_power
                    .and_then(|f| {
                        let mut mw: c_uint = 0;
                        (f(h, &mut mw) == 0).then(|| mw as f32 / 1000.0)
                    })
                    .unwrap_or(0.0);

                let power_limit_w = self
                    .fn_get_power_limit
                    .and_then(|f| {
                        let mut mw: c_uint = 0;
                        (f(h, &mut mw) == 0).then(|| mw as f32 / 1000.0)
                    })
                    .unwrap_or(0.0);

                let fan_speed_pct = self
                    .fn_get_fan
                    .and_then(|f| {
                        let mut pct: c_uint = 0;
                        (f(h, &mut pct) == 0).then_some(pct)
                    })
                    .unwrap_or(0);

                let graphics_clock_mhz = self
                    .fn_get_clock
                    .and_then(|f| {
                        let mut mhz: c_uint = 0;
                        (f(h, 0, &mut mhz) == 0).then_some(mhz) // NVML_CLOCK_GRAPHICS = 0
                    })
                    .unwrap_or(0);

                let memory_clock_mhz = self
                    .fn_get_clock
                    .and_then(|f| {
                        let mut mhz: c_uint = 0;
                        (f(h, 2, &mut mhz) == 0).then_some(mhz) // NVML_CLOCK_MEM = 2
                    })
                    .unwrap_or(0);

                let pcie_gen = self
                    .fn_get_pcie_gen
                    .and_then(|f| {
                        let mut v: c_uint = 0;
                        (f(h, &mut v) == 0).then_some(v)
                    })
                    .unwrap_or(0);

                let pcie_width = self
                    .fn_get_pcie_width
                    .and_then(|f| {
                        let mut v: c_uint = 0;
                        (f(h, &mut v) == 0).then_some(v)
                    })
                    .unwrap_or(0);

                let mut throttle_reasons = Vec::new();
                if let Some(f) = self.fn_get_throttle {
                    let mut mask: c_ulonglong = 0;
                    if f(h, &mut mask) == 0 {
                        if (mask & 0x0000_0000_0000_0004) != 0 {
                            throttle_reasons.push("SW Power Cap".to_string());
                        }
                        if (mask & 0x0000_0000_0000_0008) != 0 {
                            throttle_reasons.push("HW Slowdown".to_string());
                        }
                        if (mask & 0x0000_0000_0000_0020) != 0 {
                            throttle_reasons.push("SW Thermal Slowdown".to_string());
                        }
                        if (mask & 0x0000_0000_0000_0040) != 0 {
                            throttle_reasons.push("HW Thermal Slowdown".to_string());
                        }
                        if (mask & 0x0000_0000_0000_0080) != 0 {
                            throttle_reasons.push("HW Power Brake".to_string());
                        }
                    }
                }

                Some(GpuTelemetry {
                    index: i,
                    name: self.names[i].clone(),
                    utilization_pct: util.gpu,
                    mem_util_pct: util.memory,
                    vram_used_mb: mem.used as f32 / (1024.0 * 1024.0),
                    vram_total_mb: mem.total as f32 / (1024.0 * 1024.0),
                    temperature_c: temp as f32,
                    power_w,
                    power_limit_w,
                    fan_speed_pct,
                    graphics_clock_mhz,
                    memory_clock_mhz,
                    pcie_gen,
                    pcie_width,
                    throttle_reasons,
                })
            }
        }
    }

    impl Drop for NvmlSession {
        fn drop(&mut self) {
            unsafe {
                (self.fn_shutdown)();
                FreeLibrary(self.module);
            }
        }
    }
}

pub struct TelemetryService {
    latest: Arc<Mutex<TelemetryFrame>>,
    selected_gpu: Arc<AtomicUsize>,
    poll_ms: Arc<AtomicUsize>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl TelemetryService {
    pub fn start<F>(on_frame: F) -> Self
    where
        F: Fn(TelemetryFrame) + Send + 'static,
    {
        let latest = Arc::new(Mutex::new(TelemetryFrame::default()));
        let selected_gpu = Arc::new(AtomicUsize::new(0));
        let poll_ms = Arc::new(AtomicUsize::new(500));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let latest_w = Arc::clone(&latest);
        let gpu_w = Arc::clone(&selected_gpu);
        let poll_w = Arc::clone(&poll_ms);
        let stop_w = Arc::clone(&stop_flag);

        let worker = thread::Builder::new()
            .name("gpubench-telemetry".to_string())
            .spawn(move || {
                let mut sys = System::new_all();
                #[cfg(windows)]
                let nvml = dynamic_nvml::NvmlSession::try_load();

                while !stop_w.load(Ordering::Relaxed) {
                    sys.refresh_cpu_usage();
                    sys.refresh_memory();

                    let per_core: Vec<f32> = sys
                        .cpus()
                        .iter()
                        .map(|c| (c.cpu_usage() * 10.0).round() / 10.0)
                        .collect();
                    let ram_total_mb = sys.total_memory() as f32 / (1024.0 * 1024.0);
                    let ram_used_mb = sys.used_memory() as f32 / (1024.0 * 1024.0);
                    let ram_pct = if ram_total_mb > 0.0 {
                        (ram_used_mb / ram_total_mb) * 100.0
                    } else {
                        0.0
                    };

                    let cpu = CpuTelemetry {
                        usage_pct: (sys.global_cpu_usage() * 10.0).round() / 10.0,
                        per_core,
                        ram_used_mb: ram_used_mb.round(),
                        ram_total_mb: ram_total_mb.round(),
                        ram_pct: (ram_pct * 10.0).round() / 10.0,
                        swap_used_mb: (sys.used_swap() as f32 / (1024.0 * 1024.0)).round(),
                        swap_total_mb: (sys.total_swap() as f32 / (1024.0 * 1024.0)).round(),
                    };

                    #[cfg(windows)]
                    let (gpu, nvml_gpu_count, nvml_gpu_names) = if let Some(ref session) = nvml {
                        let idx = gpu_w.load(Ordering::Relaxed);
                        (
                            session.poll(idx),
                            session.names.len(),
                            session.names.clone(),
                        )
                    } else {
                        (None, 0, Vec::new())
                    };
                    #[cfg(not(windows))]
                    let (gpu, nvml_gpu_count, nvml_gpu_names) = (None, 0, Vec::new());

                    let frame = TelemetryFrame {
                        cpu,
                        gpu,
                        nvml_gpu_count,
                        nvml_gpu_names,
                    };

                    if let Ok(mut guard) = latest_w.lock() {
                        *guard = frame.clone();
                    }
                    on_frame(frame);

                    let ms = poll_w.load(Ordering::Relaxed).clamp(200, 2000) as u64;
                    thread::sleep(Duration::from_millis(ms));
                }
            })
            .ok();

        Self {
            latest,
            selected_gpu,
            poll_ms,
            stop_flag,
            worker,
        }
    }

    pub fn latest(&self) -> TelemetryFrame {
        self.latest.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn set_nvml_gpu(&self, index: usize) {
        self.selected_gpu.store(index, Ordering::Relaxed);
    }

    pub fn set_poll_ms(&self, ms: usize) {
        self.poll_ms.store(ms.clamp(200, 2000), Ordering::Relaxed);
    }

    pub fn sample_gpu_summary(&self) -> (Option<f32>, Option<f32>, Vec<String>) {
        let f = self.latest();
        match f.gpu {
            Some(g) => (Some(g.temperature_c), Some(g.power_w), g.throttle_reasons),
            None => (None, None, Vec::new()),
        }
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for TelemetryService {
    fn drop(&mut self) {
        self.stop();
    }
}
