use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub max_buffer_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRequest {
    pub adapter_index: usize,
    /// "GEMM" | "BANDWIDTH" | "INFERENCE" | "VRAM" | "STRESS"
    pub test_type: String,
    #[serde(default = "default_matrix_size")]
    pub matrix_size: u32,
    #[serde(default = "default_iterations")]
    pub iterations: u32,
    #[serde(default = "default_bandwidth_mb")]
    pub bandwidth_mb: u32,
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
    #[serde(default = "default_vram_cap_mb")]
    pub vram_cap_mb: u32,
    #[serde(default = "default_stress_secs")]
    pub stress_secs: u32,
}

fn default_matrix_size() -> u32 {
    2048
}
fn default_iterations() -> u32 {
    8
}
fn default_bandwidth_mb() -> u32 {
    128
}
fn default_batch_size() -> u32 {
    64
}
fn default_vram_cap_mb() -> u32 {
    2048
}
fn default_stress_secs() -> u32 {
    20
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkProgress {
    pub percent: u8,
    pub message: String,
    pub live_metric: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub test_type: String,
    pub gpu_name: String,
    pub backend: String,
    pub precision: String,
    pub config_summary: String,
    pub tflops: Option<f64>,
    pub bandwidth_gbs: Option<f64>,
    pub latency_ms: Option<f64>,
    pub p95_latency_ms: Option<f64>,
    pub throughput: Option<f64>,
    pub vram_allocated_mb: Option<f64>,
    pub duration_secs: f64,
    pub peak_temp_c: Option<f32>,
    pub avg_power_w: Option<f32>,
    pub tflops_per_watt: Option<f64>,
    pub throttle_events: Vec<String>,
    pub status: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemmDims {
    m: u32,
    n: u32,
    k: u32,
    apply_relu: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TriadParams {
    count: u32,
    scalar: f32,
    _pad0: u32,
    _pad1: u32,
}

/// 16x16 workgroup shared-memory tiled SGEMM (+ optional ReLU for MLP inference).
const TILED_GEMM_WGSL: &str = r#"
struct Dims {
    m: u32,
    n: u32,
    k: u32,
    apply_relu: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

const TILE: u32 = 16u;
var<workgroup> tileA: array<array<f32, 16>, 16>;
var<workgroup> tileB: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    var acc: f32 = 0.0;

    let num_tiles = (dims.k + TILE - 1u) / TILE;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * TILE + lid.x;
        let b_row = t * TILE + lid.y;

        if (row < dims.m && a_col < dims.k) {
            tileA[lid.y][lid.x] = a[row * dims.k + a_col];
        } else {
            tileA[lid.y][lid.x] = 0.0;
        }

        if (b_row < dims.k && col < dims.n) {
            tileB[lid.y][lid.x] = b[b_row * dims.n + col];
        } else {
            tileB[lid.y][lid.x] = 0.0;
        }

        workgroupBarrier();

        for (var i: u32 = 0u; i < TILE; i = i + 1u) {
            acc = fma(tileA[lid.y][i], tileB[i][lid.x], acc);
        }

        workgroupBarrier();
    }

    if (row < dims.m && col < dims.n) {
        if (dims.apply_relu != 0u && acc < 0.0) {
            acc = 0.0;
        }
        c[row * dims.n + col] = acc;
    }
}
"#;

/// High-throughput vec4<f32> STREAM Triad memory bandwidth kernel: out[i] = a[i] + scalar * b[i]
const STREAM_TRIAD_WGSL: &str = r#"
struct Params {
    count: u32,
    scalar: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.count) {
        dst[i] = src_a[i] + src_b[i] * params.scalar;
    }
}
"#;

fn vendor_name(vendor_id: u32) -> String {
    match vendor_id {
        0x10DE => "NVIDIA".to_string(),
        0x1002 => "AMD".to_string(),
        0x8086 => "Intel".to_string(),
        0x1414 => "Microsoft".to_string(),
        0x106B => "Apple".to_string(),
        other => format!("0x{other:04X}"),
    }
}

pub fn enumerate_gpu_adapters() -> Vec<GpuAdapterInfo> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
    let mut list: Vec<GpuAdapterInfo> = adapters
        .into_iter()
        .enumerate()
        .map(|(idx, a)| {
            let info = a.get_info();
            let limits = a.limits();
            GpuAdapterInfo {
                index: idx,
                name: info.name,
                vendor: vendor_name(info.vendor),
                device_type: format!("{:?}", info.device_type),
                backend: format!("{:?}", info.backend),
                driver: info.driver,
                driver_info: info.driver_info,
                max_buffer_mb: limits.max_storage_buffer_binding_size as u64 / (1024 * 1024),
            }
        })
        .collect();

    // Sort discrete GPUs first for convenience while preserving original index
    list.sort_by_key(|a| match a.device_type.as_str() {
        "DiscreteGpu" => 0,
        "IntegratedGpu" => 1,
        "VirtualGpu" => 2,
        _ => 3,
    });
    list
}

fn open_adapter_device(
    adapter_index: usize,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue, GpuAdapterInfo), String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
    if adapters.is_empty() {
        return Err("No compatible Vulkan/DX12 GPU adapter found.".to_string());
    }
    let adapter = adapters
        .into_iter()
        .nth(adapter_index)
        .ok_or_else(|| format!("GPU adapter index {adapter_index} is no longer available"))?;

    let info = adapter.get_info();
    let limits = adapter.limits();
    let meta = GpuAdapterInfo {
        index: adapter_index,
        name: info.name,
        vendor: vendor_name(info.vendor),
        device_type: format!("{:?}", info.device_type),
        backend: format!("{:?}", info.backend),
        driver: info.driver,
        driver_info: info.driver_info,
        max_buffer_mb: limits.max_storage_buffer_binding_size as u64 / (1024 * 1024),
    };

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("gpu-bench-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| format!("Failed creating GPU device: {e}"))?;

    Ok((adapter, device, queue, meta))
}

fn create_gemm_pipeline(device: &wgpu::Device) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tiled-gemm-shader"),
        source: wgpu::ShaderSource::Wgsl(TILED_GEMM_WGSL.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tiled-gemm-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_triad_pipeline(device: &wgpu::Device) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("stream-triad-shader"),
        source: wgpu::ShaderSource::Wgsl(STREAM_TRIAD_WGSL.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("stream-triad-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn make_storage_buf(device: &wgpu::Device, size_bytes: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn fill_pattern(queue: &wgpu::Queue, buf: &wgpu::Buffer, num_floats: usize, seed: f32) {
    // Fill in 4 MB chunks so host RAM stays tiny
    const CHUNK_FLOATS: usize = 1024 * 1024;
    let mut chunk = vec![0.0f32; CHUNK_FLOATS.min(num_floats)];
    for (i, v) in chunk.iter_mut().enumerate() {
        *v = (((i % 97) as f32) * 0.013 + seed) * 0.1;
    }
    let mut offset_floats = 0usize;
    while offset_floats < num_floats {
        let count = (num_floats - offset_floats).min(chunk.len());
        queue.write_buffer(
            buf,
            (offset_floats * 4) as u64,
            bytemuck::cast_slice(&chunk[..count]),
        );
        offset_floats += count;
    }
}

pub fn run_benchmark<F, T>(
    req: &BenchmarkRequest,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
    mut sample_telemetry: T,
) -> Result<BenchmarkResult, String>
where
    F: FnMut(BenchmarkProgress),
    T: FnMut() -> (Option<f32>, Option<f32>, Vec<String>),
{
    let (_adapter, device, queue, meta) = open_adapter_device(req.adapter_index)?;
    on_progress(BenchmarkProgress {
        percent: 2,
        message: format!("Initialized {} via {} ({})", meta.name, meta.backend, meta.vendor),
        live_metric: None,
    });

    let mut peak_temp: Option<f32> = None;
    let mut power_sum = 0.0f64;
    let mut power_cnt = 0u32;
    let mut throttle_set: Vec<String> = Vec::new();

    let mut record_tel = || -> Option<f32> {
        let (t, p, thr) = sample_telemetry();
        if let Some(temp) = t {
            peak_temp = Some(peak_temp.map_or(temp, |prev| prev.max(temp)));
        }
        if let Some(pw) = p {
            if pw > 0.5 {
                power_sum += pw as f64;
                power_cnt += 1;
            }
        }
        for flag in thr {
            if !throttle_set.contains(&flag) {
                throttle_set.push(flag);
            }
        }
        peak_temp
    };
    record_tel();

    match req.test_type.as_str() {
        "GEMM" => {
            let n = req.matrix_size.clamp(512, 6144);
            let n = (n / 16) * 16;
            let iters = req.iterations.clamp(2, 40);
            let elems = (n as usize) * (n as usize);
            let bytes = (elems as u64) * 4;
            if bytes > device.limits().max_storage_buffer_binding_size as u64 {
                return Err(format!(
                    "Matrix {n}x{n} ({} MB) exceeds adapter max storage buffer ({} MB).",
                    bytes / (1024 * 1024),
                    meta.max_buffer_mb
                ));
            }

            let pipeline = create_gemm_pipeline(&device);
            let dims = GemmDims { m: n, n, k: n, apply_relu: 0 };
            let dims_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gemm-dims"),
                size: std::mem::size_of::<GemmDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&dims_buf, 0, bytemuck::bytes_of(&dims));

            let a_buf = make_storage_buf(&device, bytes, "gemm-a");
            let b_buf = make_storage_buf(&device, bytes, "gemm-b");
            let c_buf = make_storage_buf(&device, bytes, "gemm-c");
            fill_pattern(&queue, &a_buf, elems, 0.3);
            fill_pattern(&queue, &b_buf, elems, 0.7);

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gemm-bg"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
                ],
            });

            let wg = n.div_ceil(16);
            // Warmup dispatch
            {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg, wg, 1);
                }
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
            }

            let start = Instant::now();
            let mut completed = 0u32;
            let flops_per_iter = 2.0 * (n as f64).powi(3);

            for i in 0..iters {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Benchmark cancelled by user.".to_string());
                }
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg, wg, 1);
                }
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
                completed = i + 1;
                record_tel();

                let elapsed = start.elapsed().as_secs_f64().max(1e-6);
                let live_tf = (flops_per_iter * completed as f64 / elapsed) / 1e12;
                on_progress(BenchmarkProgress {
                    percent: ((completed * 100) / iters).min(100) as u8,
                    message: format!("GEMM {n}x{n} · Iteration {completed}/{iters}"),
                    live_metric: Some(format!("{live_tf:.2} TFLOPS")),
                });
            }

            let duration = start.elapsed().as_secs_f64().max(1e-6);
            let tflops = (flops_per_iter * completed as f64 / duration) / 1e12;
            let avg_power = (power_cnt > 0).then(|| (power_sum / power_cnt as f64) as f32);
            let efficiency = avg_power.map(|w| (tflops / (w as f64).max(1.0) * 1000.0).round() / 1000.0);

            Ok(BenchmarkResult {
                test_type: "GEMM".to_string(),
                gpu_name: meta.name,
                backend: meta.backend,
                precision: "FP32 (WGSL Tiled)".to_string(),
                config_summary: format!("{n}×{n} · {completed} iters"),
                tflops: Some((tflops * 100.0).round() / 100.0),
                bandwidth_gbs: None,
                latency_ms: None,
                p95_latency_ms: None,
                throughput: None,
                vram_allocated_mb: Some(((bytes * 3) as f64 / (1024.0 * 1024.0)).round()),
                duration_secs: (duration * 1000.0).round() / 1000.0,
                peak_temp_c: peak_temp,
                avg_power_w: avg_power.map(|w| (w * 10.0).round() / 10.0),
                tflops_per_watt: efficiency,
                throttle_events: throttle_set,
                status: "Completed".to_string(),
            })
        }

        "BANDWIDTH" => {
            let max_mb = (meta.max_buffer_mb / 2).clamp(32, 256) as u32;
            let buf_mb = req.bandwidth_mb.clamp(32, max_mb);
            let bytes = (buf_mb as u64) * 1024 * 1024;
            let vec4_count = (bytes / 16) as u32;
            let iters = req.iterations.clamp(10, 60);

            let pipeline = create_triad_pipeline(&device);
            let params = TriadParams {
                count: vec4_count,
                scalar: 1.618,
                _pad0: 0,
                _pad1: 0,
            };
            let p_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("triad-params"),
                size: std::mem::size_of::<TriadParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&p_buf, 0, bytemuck::bytes_of(&params));

            let a_buf = make_storage_buf(&device, bytes, "triad-a");
            let b_buf = make_storage_buf(&device, bytes, "triad-b");
            let dst_buf = make_storage_buf(&device, bytes, "triad-dst");
            fill_pattern(&queue, &a_buf, (bytes / 4) as usize, 1.1);
            fill_pattern(&queue, &b_buf, (bytes / 4) as usize, 2.2);

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("triad-bg"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
                ],
            });

            let wg = vec4_count.div_ceil(256).min(65535);
            // Warmup
            {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg, 1, 1);
                }
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
            }

            // Actual processed bytes per pass: 2 reads + 1 write = 3 * (wg * 256 * 16) clamped to bytes
            let processed_bytes = ((wg as u64) * 256 * 16).min(bytes) * 3;
            let start = Instant::now();
            let mut completed = 0u32;

            for i in 0..iters {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Benchmark cancelled by user.".to_string());
                }
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg, 1, 1);
                }
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
                completed = i + 1;
                record_tel();

                let elapsed = start.elapsed().as_secs_f64().max(1e-6);
                let gbs = (processed_bytes as f64 * completed as f64 / elapsed) / 1e9;
                on_progress(BenchmarkProgress {
                    percent: ((completed * 100) / iters).min(100) as u8,
                    message: format!("STREAM Triad ({buf_mb} MB × 3) · Pass {completed}/{iters}"),
                    live_metric: Some(format!("{gbs:.1} GB/s")),
                });
            }

            let duration = start.elapsed().as_secs_f64().max(1e-6);
            let gbs = (processed_bytes as f64 * completed as f64 / duration) / 1e9;
            let avg_power = (power_cnt > 0).then(|| (power_sum / power_cnt as f64) as f32);

            Ok(BenchmarkResult {
                test_type: "BANDWIDTH".to_string(),
                gpu_name: meta.name,
                backend: meta.backend,
                precision: "FP32 vec4 TRIAD".to_string(),
                config_summary: format!("{buf_mb} MB × 3 · {completed} passes"),
                tflops: None,
                bandwidth_gbs: Some((gbs * 10.0).round() / 10.0),
                latency_ms: None,
                p95_latency_ms: None,
                throughput: None,
                vram_allocated_mb: Some((buf_mb * 3) as f64),
                duration_secs: (duration * 1000.0).round() / 1000.0,
                peak_temp_c: peak_temp,
                avg_power_w: avg_power.map(|w| (w * 10.0).round() / 10.0),
                tflops_per_watt: None,
                throttle_events: throttle_set,
                status: "Completed".to_string(),
            })
        }

        "INFERENCE" => {
            // 3-layer MLP forward pass: [B x 1024] -> [B x 1024] (ReLU) -> [B x 1024] (ReLU) -> [B x 512]
            let batch = req.batch_size.clamp(16, 512);
            let batch = (batch / 16).max(1) * 16;
            let iters = req.iterations.clamp(10, 100);
            let hidden = 1024u32;
            let out_dim = 512u32;

            let pipeline = create_gemm_pipeline(&device);
            let mk_dims = |m: u32, n: u32, k: u32, relu: u32| {
                let b = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mlp-dims"),
                    size: std::mem::size_of::<GemmDims>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&b, 0, bytemuck::bytes_of(&GemmDims { m, n, k, apply_relu: relu }));
                b
            };

            let x_buf = make_storage_buf(&device, (batch * hidden * 4) as u64, "mlp-x");
            let w1 = make_storage_buf(&device, (hidden * hidden * 4) as u64, "mlp-w1");
            let h1 = make_storage_buf(&device, (batch * hidden * 4) as u64, "mlp-h1");
            let w2 = make_storage_buf(&device, (hidden * hidden * 4) as u64, "mlp-w2");
            let h2 = make_storage_buf(&device, (batch * hidden * 4) as u64, "mlp-h2");
            let w3 = make_storage_buf(&device, (hidden * out_dim * 4) as u64, "mlp-w3");
            let y_buf = make_storage_buf(&device, (batch * out_dim * 4) as u64, "mlp-y");

            fill_pattern(&queue, &x_buf, (batch * hidden) as usize, 0.25);
            fill_pattern(&queue, &w1, (hidden * hidden) as usize, 0.11);
            fill_pattern(&queue, &w2, (hidden * hidden) as usize, 0.17);
            fill_pattern(&queue, &w3, (hidden * out_dim) as usize, 0.19);

            let d1 = mk_dims(batch, hidden, hidden, 1);
            let d2 = mk_dims(batch, hidden, hidden, 1);
            let d3 = mk_dims(batch, out_dim, hidden, 0);

            let layout = pipeline.get_bind_group_layout(0);
            let mk_bg = |d: &wgpu::Buffer, a: &wgpu::Buffer, b: &wgpu::Buffer, c: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mlp-bg"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: d.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: c.as_entire_binding() },
                    ],
                })
            };
            let bg1 = mk_bg(&d1, &x_buf, &w1, &h1);
            let bg2 = mk_bg(&d2, &h1, &w2, &h2);
            let bg3 = mk_bg(&d3, &h2, &w3, &y_buf);

            let dispatch_mlp = || {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg1, &[]);
                    pass.dispatch_workgroups(hidden.div_ceil(16), batch.div_ceil(16), 1);
                    pass.set_bind_group(0, &bg2, &[]);
                    pass.dispatch_workgroups(hidden.div_ceil(16), batch.div_ceil(16), 1);
                    pass.set_bind_group(0, &bg3, &[]);
                    pass.dispatch_workgroups(out_dim.div_ceil(16), batch.div_ceil(16), 1);
                }
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
            };

            // Warmup
            for _ in 0..3 {
                dispatch_mlp();
            }

            let mut latencies_ms = Vec::with_capacity(iters as usize);
            let total_start = Instant::now();

            for i in 0..iters {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Benchmark cancelled by user.".to_string());
                }
                let t0 = Instant::now();
                dispatch_mlp();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                latencies_ms.push(ms);
                record_tel();

                let sps = (batch as f64) / (ms / 1000.0).max(1e-6);
                on_progress(BenchmarkProgress {
                    percent: (((i + 1) * 100) / iters).min(100) as u8,
                    message: format!("3-Layer MLP Inference (Batch {batch}) · Step {}/{iters}", i + 1),
                    live_metric: Some(format!("{ms:.2} ms · {sps:.0} samples/s")),
                });
            }

            let duration = total_start.elapsed().as_secs_f64().max(1e-6);
            let avg_ms = latencies_ms.iter().sum::<f64>() / latencies_ms.len().max(1) as f64;
            latencies_ms.sort_by(|a, b| a.total_cmp(b));
            let p95_idx = ((latencies_ms.len() as f64 * 0.95) as usize).min(latencies_ms.len().saturating_sub(1));
            let p95_ms = latencies_ms[p95_idx];
            let throughput = (batch as f64 * latencies_ms.len() as f64) / duration;
            let avg_power = (power_cnt > 0).then(|| (power_sum / power_cnt as f64) as f32);

            Ok(BenchmarkResult {
                test_type: "INFERENCE".to_string(),
                gpu_name: meta.name,
                backend: meta.backend,
                precision: "FP32 3-Layer MLP".to_string(),
                config_summary: format!("Batch {batch} · 1024→1024→512 · {iters} runs"),
                tflops: None,
                bandwidth_gbs: None,
                latency_ms: Some((avg_ms * 100.0).round() / 100.0),
                p95_latency_ms: Some((p95_ms * 100.0).round() / 100.0),
                throughput: Some((throughput * 10.0).round() / 10.0),
                vram_allocated_mb: Some(12.0),
                duration_secs: (duration * 1000.0).round() / 1000.0,
                peak_temp_c: peak_temp,
                avg_power_w: avg_power.map(|w| (w * 10.0).round() / 10.0),
                tflops_per_watt: None,
                throttle_events: throttle_set,
                status: "Completed".to_string(),
            })
        }

        "VRAM" => {
            let cap_mb = req.vram_cap_mb.clamp(256, 16384);
            let chunk_mb = 64u32;
            let chunk_bytes = (chunk_mb as u64) * 1024 * 1024;
            let mut buffers: Vec<wgpu::Buffer> = Vec::new();
            let mut allocated_mb = 0u32;
            let start = Instant::now();

            // Write touch pattern so driver commits real VRAM pages
            let touch_data = vec![0x3F800000u32; 1024 * 1024]; // 4 MB touch block
            let touch_bytes = bytemuck::cast_slice(&touch_data);

            while allocated_mb < cap_mb {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vram-stress-chunk"),
                    size: chunk_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                // Commit memory pages across chunk
                for step in 0..(chunk_mb / 4) {
                    queue.write_buffer(&buf, (step as u64) * 4 * 1024 * 1024, touch_bytes);
                }
                queue.submit([]);
                device.poll(wgpu::Maintain::Wait);
                buffers.push(buf);
                allocated_mb += chunk_mb;
                record_tel();

                let pct = ((allocated_mb * 100) / cap_mb).min(100) as u8;
                on_progress(BenchmarkProgress {
                    percent: pct,
                    message: format!("Committed {allocated_mb} / {cap_mb} MB VRAM"),
                    live_metric: Some(format!("{allocated_mb} MB committed")),
                });
            }

            let cancelled = cancel.load(Ordering::Relaxed);
            drop(buffers);
            device.poll(wgpu::Maintain::Wait);
            let duration = start.elapsed().as_secs_f64().max(1e-6);
            let avg_power = (power_cnt > 0).then(|| (power_sum / power_cnt as f64) as f32);

            Ok(BenchmarkResult {
                test_type: "VRAM".to_string(),
                gpu_name: meta.name,
                backend: meta.backend,
                precision: "64 MB Page-Committed".to_string(),
                config_summary: format!("Target {cap_mb} MB"),
                tflops: None,
                bandwidth_gbs: None,
                latency_ms: None,
                p95_latency_ms: None,
                throughput: None,
                vram_allocated_mb: Some(allocated_mb as f64),
                duration_secs: (duration * 1000.0).round() / 1000.0,
                peak_temp_c: peak_temp,
                avg_power_w: avg_power.map(|w| (w * 10.0).round() / 10.0),
                tflops_per_watt: None,
                throttle_events: throttle_set,
                status: if cancelled { "Cancelled (Safe Cleanup)" } else { "Completed" }.to_string(),
            })
        }

        "STRESS" => {
            // Sustained thermal & efficiency stress loop (tiled 2048x2048 GEMM for N seconds)
            let dur_secs = req.stress_secs.clamp(5, 120) as f64;
            let n = 2048u32;
            let elems = (n as usize) * (n as usize);
            let bytes = (elems as u64) * 4;
            let pipeline = create_gemm_pipeline(&device);
            let dims = GemmDims { m: n, n, k: n, apply_relu: 0 };
            let dims_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stress-dims"),
                size: std::mem::size_of::<GemmDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&dims_buf, 0, bytemuck::bytes_of(&dims));

            let a_buf = make_storage_buf(&device, bytes, "stress-a");
            let b_buf = make_storage_buf(&device, bytes, "stress-b");
            let c_buf = make_storage_buf(&device, bytes, "stress-c");
            fill_pattern(&queue, &a_buf, elems, 0.4);
            fill_pattern(&queue, &b_buf, elems, 0.6);

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stress-bg"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
                ],
            });
            let wg = n.div_ceil(16);
            let flops_per_pass = 2.0 * (n as f64).powi(3);
            let start = Instant::now();
            let mut passes = 0u64;
            let mut last_report = Instant::now() - Duration::from_secs(1);

            while start.elapsed().as_secs_f64() < dur_secs {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Thermal stress run cancelled by user.".to_string());
                }
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg, wg, 1);
                }
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
                passes += 1;

                if last_report.elapsed() >= Duration::from_millis(250) {
                    last_report = Instant::now();
                    let cur_peak = record_tel();
                    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
                    let tf = (flops_per_pass * passes as f64 / elapsed) / 1e12;
                    let pct = ((elapsed / dur_secs) * 100.0).min(100.0) as u8;
                    let temp_s = cur_peak.map(|t| format!(" · Peak {t:.0}°C")).unwrap_or_default();
                    on_progress(BenchmarkProgress {
                        percent: pct,
                        message: format!("Sustained Stress · {elapsed:.1}s / {dur_secs:.0}s{temp_s}"),
                        live_metric: Some(format!("{tf:.2} TFLOPS")),
                    });
                }
            }

            let duration = start.elapsed().as_secs_f64().max(1e-6);
            let tflops = (flops_per_pass * passes as f64 / duration) / 1e12;
            let avg_power = (power_cnt > 0).then(|| (power_sum / power_cnt as f64) as f32);
            let efficiency = avg_power.map(|w| (tflops / (w as f64).max(1.0) * 1000.0).round() / 1000.0);

            Ok(BenchmarkResult {
                test_type: "STRESS".to_string(),
                gpu_name: meta.name,
                backend: meta.backend,
                precision: "Sustained FP32 GEMM".to_string(),
                config_summary: format!("{dur_secs:.0}s sustained · {passes} passes"),
                tflops: Some((tflops * 100.0).round() / 100.0),
                bandwidth_gbs: None,
                latency_ms: None,
                p95_latency_ms: None,
                throughput: None,
                vram_allocated_mb: Some(((bytes * 3) as f64 / (1024.0 * 1024.0)).round()),
                duration_secs: (duration * 1000.0).round() / 1000.0,
                peak_temp_c: peak_temp,
                avg_power_w: avg_power.map(|w| (w * 10.0).round() / 10.0),
                tflops_per_watt: efficiency,
                throttle_events: throttle_set,
                status: "Completed".to_string(),
            })
        }

        other => Err(format!("Unsupported benchmark type: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn can_enumerate_wgpu_adapters_without_panic() {
        let adapters = enumerate_gpu_adapters();
        // On CI/headless VMs adapters may be empty or software WARP; verify no panic and valid metadata
        for a in &adapters {
            assert!(!a.name.is_empty());
            assert!(!a.backend.is_empty());
        }
    }
}
