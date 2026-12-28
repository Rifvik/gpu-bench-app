const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const MAX_POINTS = 90;

const state = {
  adapters: [],
  selectedTest: "GEMM",
  history: [],
  running: false,
  series: {
    temp: [],
    power: [],
    vram: [],
    vramMax: 8192,
    gpuUtil: [],
    cpuUtil: [],
  },
};

const $ = (id) => document.getElementById(id);

function appendLog(msg) {
  const el = $("bench-log");
  const ts = new Date().toLocaleTimeString();
  el.textContent += `\n[${ts}] ${msg}`;
  el.scrollTop = el.scrollHeight;
}

function drawChart(canvasId, datasets, maxY, minY = 0) {
  const canvas = $(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = "rgba(134, 152, 186, 0.14)";
  ctx.lineWidth = 1;
  for (let i = 1; i <= 3; i++) {
    const y = (H / 4) * i;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }

  const span = Math.max(1, maxY - minY);
  for (const ds of datasets) {
    const pts = ds.data;
    if (pts.length < 2) continue;
    ctx.save();
    ctx.strokeStyle = ds.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((v, i) => {
      const x = (i / (MAX_POINTS - 1)) * (W - 12) + 6;
      const y = H - 8 - ((v - minY) / span) * (H - 18);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    if (ds.fill) {
      const lastX = ((pts.length - 1) / (MAX_POINTS - 1)) * (W - 12) + 6;
      ctx.lineTo(lastX, H - 6);
      ctx.lineTo(6, H - 6);
      ctx.closePath();
      ctx.fillStyle = ds.fill;
      ctx.fill();
    }
    ctx.restore();
  }
}

function renderTelemetry(frame) {
  const { cpu, gpu } = frame;

  // CPU & RAM
  $("kpi-cpu-mini").textContent = `CPU: ${cpu.usage_pct.toFixed(0)}% · RAM: ${cpu.ram_pct.toFixed(0)}%`;
  $("ram-summary").textContent = `${(cpu.ram_used_mb / 1024).toFixed(1)} / ${(cpu.ram_total_mb / 1024).toFixed(1)} GB (${cpu.ram_pct.toFixed(0)}%)`;
  $("ram-bar-fill").style.width = `${Math.min(100, cpu.ram_pct)}%`;

  const coresEl = $("core-bars");
  if (coresEl.children.length !== cpu.per_core.length) {
    coresEl.innerHTML = "";
    cpu.per_core.forEach((_, idx) => {
      const d = document.createElement("div");
      d.className = "core-pill";
      d.innerHTML = `<span>C${idx}: <b id="cval-${idx}">0%</b></span><div class="core-mini-track"><div class="core-mini-fill" id="cbar-${idx}"></div></div>`;
      coresEl.appendChild(d);
    });
  }
  cpu.per_core.forEach((pct, idx) => {
    const vEl = $(`cval-${idx}`);
    const bEl = $(`cbar-${idx}`);
    if (vEl) vEl.textContent = `${Math.round(pct)}%`;
    if (bEl) bEl.style.width = `${Math.min(100, pct)}%`;
  });

  // NVML GPU Telemetry
  const nvmlPill = $("nvml-pill");
  if (gpu) {
    nvmlPill.textContent = `NVML: ${gpu.name}`;
    nvmlPill.classList.add("ok");

    const tempEl = $("kpi-temp");
    tempEl.textContent = `${gpu.temperature_c.toFixed(0)}°C`;
    tempEl.className = gpu.temperature_c >= 85 ? "danger-text" : gpu.temperature_c >= 75 ? "warn-text" : "ok-text";
    $("kpi-fan").textContent = `Fan: ${gpu.fan_speed_pct}%`;

    const alertEl = $("thermal-alert");
    if (gpu.temperature_c >= 85) {
      $("alert-temp").textContent = `${gpu.temperature_c.toFixed(0)}°C`;
      alertEl.classList.remove("hidden");
    } else {
      alertEl.classList.add("hidden");
    }

    $("kpi-util").textContent = `${gpu.utilization_pct}%`;
    $("kpi-mem-util").textContent = `Mem Ctrl: ${gpu.mem_util_pct}%`;

    const vPct = gpu.vram_total_mb > 0 ? (gpu.vram_used_mb / gpu.vram_total_mb) * 100 : 0;
    $("kpi-vram").textContent = `${Math.round(gpu.vram_used_mb)} MB`;
    $("kpi-vram-pct").textContent = `/ ${Math.round(gpu.vram_total_mb)} MB (${vPct.toFixed(0)}%)`;

    $("kpi-power").textContent = `${gpu.power_w.toFixed(1)} W`;
    $("kpi-power-lim").textContent = gpu.power_limit_w > 0 ? `Limit: ${gpu.power_limit_w.toFixed(0)} W` : "Limit: N/A";

    $("kpi-clocks").textContent = `${gpu.graphics_clock_mhz} MHz`;
    $("kpi-pcie").textContent = `Mem ${gpu.memory_clock_mhz} MHz · PCIe ${gpu.pcie_gen}×${gpu.pcie_width}`;

    const thrEl = $("kpi-throttle");
    if (gpu.throttle_reasons && gpu.throttle_reasons.length > 0) {
      thrEl.textContent = gpu.throttle_reasons[0];
      thrEl.className = "warn-text";
    } else {
      thrEl.textContent = "None";
      thrEl.className = "ok-text";
    }

    state.series.temp.push(gpu.temperature_c);
    state.series.power.push(gpu.power_w);
    state.series.vram.push(gpu.vram_used_mb);
    state.series.vramMax = Math.max(1024, gpu.vram_total_mb);
    state.series.gpuUtil.push(gpu.utilization_pct);
  } else {
    nvmlPill.textContent = "NVML: Not Present (wgpu Active)";
    nvmlPill.classList.remove("ok");
    state.series.temp.push(0);
    state.series.power.push(0);
    state.series.vram.push(0);
    state.series.gpuUtil.push(0);
  }

  state.series.cpuUtil.push(cpu.usage_pct);

  for (const key of ["temp", "power", "vram", "gpuUtil", "cpuUtil"]) {
    if (state.series[key].length > MAX_POINTS) {
      state.series[key].shift();
    }
  }

  const maxPower = Math.max(120, ...state.series.power, 100);
  drawChart(
    "chart-temp-power",
    [
      { data: state.series.temp, color: "#ff3e6c", fill: "rgba(255,62,108,0.12)" },
      { data: state.series.power.map((p) => (p / maxPower) * 100), color: "#ffb300" },
    ],
    105,
    0
  );
  drawChart(
    "chart-vram",
    [{ data: state.series.vram, color: "#10f5a0", fill: "rgba(16,245,160,0.14)" }],
    state.series.vramMax,
    0
  );
  drawChart(
    "chart-util",
    [
      { data: state.series.gpuUtil, color: "#00e5ff", fill: "rgba(0,229,255,0.12)" },
      { data: state.series.cpuUtil, color: "#9b6dff" },
    ],
    100,
    0
  );
}

function formatPrimaryScore(r) {
  if (r.tflops != null) return `${r.tflops.toFixed(2)} TFLOPS`;
  if (r.bandwidth_gbs != null) return `${r.bandwidth_gbs.toFixed(1)} GB/s`;
  if (r.throughput != null) return `${r.throughput.toFixed(0)} samples/s (${(r.latency_ms || 0).toFixed(2)} ms)`;
  if (r.vram_allocated_mb != null) return `${Math.round(r.vram_allocated_mb)} MB VRAM`;
  return r.status;
}

function showResultCard(r) {
  const card = $("result-card");
  card.classList.remove("hidden");
  $("res-primary").textContent = formatPrimaryScore(r);
  $("res-secondary").textContent = `${r.gpu_name} (${r.backend}) · ${r.precision} · ${r.config_summary} · ${r.duration_secs.toFixed(2)}s`;

  const tags = $("res-tags");
  tags.innerHTML = "";
  const addTag = (txt) => {
    const s = document.createElement("span");
    s.className = "pill pill-accent";
    s.textContent = txt;
    tags.appendChild(s);
  };
  if (r.tflops_per_watt != null) addTag(`⚡ ${r.tflops_per_watt.toFixed(3)} TFLOPS/W`);
  if (r.p95_latency_ms != null) addTag(`P95: ${r.p95_latency_ms.toFixed(2)} ms`);
  if (r.peak_temp_c != null) addTag(`🌡️ Peak ${r.peak_temp_c.toFixed(0)}°C`);
  if (r.avg_power_w != null) addTag(`🔌 Avg ${r.avg_power_w.toFixed(1)} W`);
  if (r.throttle_events && r.throttle_events.length) {
    addTag(`⚠️ Throttled: ${r.throttle_events.join(", ")}`);
  } else {
    addTag("✅ Zero Throttling");
  }
}

function renderHistory() {
  const filter = $("sel-filter-type").value;
  const tbody = $("history-tbody");
  tbody.innerHTML = "";

  const rows = state.history.filter((r) => filter === "ALL" || r.test_type === filter);
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="muted">No saved benchmarks yet. Run a benchmark to populate history.</td></tr>`;
    return;
  }

  for (const r of rows) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${r.timestamp}</td>
      <td><strong>${r.test_type}</strong></td>
      <td>${r.gpu_name} <span class="muted">(${r.backend})</span></td>
      <td>${r.config_summary}</td>
      <td><strong style="color: var(--emerald)">${formatPrimaryScore(r)}</strong></td>
      <td>${r.tflops_per_watt != null ? r.tflops_per_watt.toFixed(3) + " TF/W" : "—"}</td>
      <td>${r.peak_temp_c != null ? r.peak_temp_c.toFixed(0) + "°C" : "—"}</td>
      <td>${r.throttle_events}</td>
      <td><button class="btn btn-sm btn-danger" data-del="${r.id}">✕</button></td>
    `;
    tr.querySelector("button").addEventListener("click", async () => {
      state.history = await invoke("delete_history_entry", { id: r.id });
      renderHistory();
    });
    tbody.appendChild(tr);
  }
}

function selectSuite(testType) {
  state.selectedTest = testType;
  document.querySelectorAll(".suite-card").forEach((b) => {
    b.classList.toggle("active", b.dataset.test === testType);
  });
  ["gemm", "bandwidth", "inference", "vram", "stress"].forEach((k) => {
    $(`param-${k}`).classList.toggle("hidden", k.toUpperCase() !== testType);
  });
}

function bindEvents() {
  // Tabs
  document.querySelectorAll(".tab").forEach((t) => {
    t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      $("tab-" + t.dataset.tab).classList.add("active");
    });
  });

  // Poll rate
  $("sel-poll").addEventListener("change", (e) => {
    invoke("set_telemetry_options", { pollMs: parseInt(e.target.value, 10) }).catch(() => {});
  });

  // Suite cards
  document.querySelectorAll(".suite-card").forEach((btn) => {
    btn.addEventListener("click", () => selectSuite(btn.dataset.test));
  });

  // Start / Cancel benchmark
  $("btn-start-bench").addEventListener("click", async () => {
    if (state.running) return;
    const adapterIndex = parseInt($("sel-adapter").value, 10) || 0;
    const req = {
      adapter_index: adapterIndex,
      test_type: state.selectedTest,
      matrix_size: parseInt($("inp-matrix-size").value, 10) || 2048,
      iterations:
        state.selectedTest === "BANDWIDTH"
          ? parseInt($("inp-bw-iters").value, 10) || 25
          : state.selectedTest === "INFERENCE"
          ? parseInt($("inp-inf-iters").value, 10) || 40
          : parseInt($("inp-iters").value, 10) || 8,
      bandwidth_mb: parseInt($("inp-bw-mb").value, 10) || 128,
      batch_size: parseInt($("inp-batch").value, 10) || 64,
      vram_cap_mb: parseInt($("inp-vram-cap").value, 10) || 2048,
      stress_secs: parseInt($("inp-stress-secs").value, 10) || 20,
    };

    state.running = true;
    $("btn-start-bench").disabled = true;
    $("btn-cancel-bench").disabled = false;
    $("bench-progress").style.width = "2%";
    $("live-metric-pill").textContent = "Running…";
    $("bench-status").textContent = `Starting ${req.test_type} benchmark…`;
    appendLog(`Starting ${req.test_type} on adapter #${adapterIndex}…`);

    try {
      const res = await invoke("start_benchmark", { req });
      $("bench-progress").style.width = "100%";
      $("live-metric-pill").textContent = formatPrimaryScore(res);
      $("bench-status").textContent = `Completed in ${res.duration_secs.toFixed(2)}s`;
      appendLog(`DONE: ${formatPrimaryScore(res)} (${res.duration_secs.toFixed(2)}s)`);
      showResultCard(res);
      state.history = await invoke("get_history");
      renderHistory();
    } catch (err) {
      $("live-metric-pill").textContent = "Stopped";
      $("bench-status").textContent = String(err);
      appendLog(`ERROR: ${err}`);
    } finally {
      state.running = false;
      $("btn-start-bench").disabled = false;
      $("btn-cancel-bench").disabled = true;
    }
  });

  $("btn-cancel-bench").addEventListener("click", () => {
    invoke("cancel_benchmark").catch(() => {});
    appendLog("Cancel requested…");
  });

  // History actions
  $("sel-filter-type").addEventListener("change", renderHistory);
  const doExport = async (format) => {
    try {
      const saved = await invoke("export_history_dialog", { format });
      if (saved) appendLog(`Exported ${format.toUpperCase()} report to: ${saved}`);
    } catch (e) {
      appendLog(`Export failed: ${e}`);
    }
  };
  $("btn-export-csv").addEventListener("click", () => doExport("csv"));
  $("btn-export-json").addEventListener("click", () => doExport("json"));
  $("btn-export-html").addEventListener("click", () => doExport("html"));
  $("btn-clear-history").addEventListener("click", async () => {
    await invoke("clear_all_history");
    state.history = [];
    renderHistory();
  });
}

async function init() {
  const boot = await invoke("get_bootstrap");
  state.adapters = boot.adapters || [];
  state.history = boot.history || [];

  const sel = $("sel-adapter");
  sel.innerHTML = "";
  if (state.adapters.length === 0) {
    const opt = document.createElement("option");
    opt.value = "0";
    opt.textContent = "No wgpu Adapter Detected";
    sel.appendChild(opt);
    $("adapter-sub").textContent = "No compatible Vulkan/DX12 GPU adapter found";
  } else {
    for (const a of state.adapters) {
      const opt = document.createElement("option");
      opt.value = String(a.index);
      opt.textContent = `${a.name} (${a.backend} · ${a.vendor})`;
      sel.appendChild(opt);
    }
    const first = state.adapters[0];
    $("adapter-sub").textContent = `${state.adapters.length} wgpu adapter(s) · Primary: ${first.name} (${first.backend})`;
  }

  renderHistory();
  if (boot.telemetry) renderTelemetry(boot.telemetry);
  bindEvents();

  await listen("telemetry-frame", (ev) => renderTelemetry(ev.payload));
  await listen("benchmark-progress", (ev) => {
    const p = ev.payload;
    $("bench-progress").style.width = `${p.percent}%`;
    $("bench-status").textContent = p.message;
    if (p.live_metric) $("live-metric-pill").textContent = p.live_metric;
  });
}

window.addEventListener("DOMContentLoaded", init);
