pub mod bench;
pub mod db;
pub mod telemetry;

use bench::{enumerate_gpu_adapters, run_benchmark, BenchmarkRequest, BenchmarkResult, GpuAdapterInfo};
use db::{
    clear_history_at, default_db_path, delete_record_at, export_history_file, fetch_history_at,
    insert_result_at, HistoryRecord,
};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use tauri::{AppHandle, Emitter, Manager, State};
use telemetry::{TelemetryFrame, TelemetryService};

pub struct AppState {
    pub telemetry: Arc<Mutex<TelemetryService>>,
    pub db_path: PathBuf,
    pub bench_running: Arc<AtomicBool>,
    pub bench_cancel: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BootstrapInfo {
    pub adapters: Vec<GpuAdapterInfo>,
    pub telemetry: TelemetryFrame,
    pub history: Vec<HistoryRecord>,
}

#[tauri::command]
fn get_bootstrap(state: State<'_, AppState>) -> Result<BootstrapInfo, String> {
    let adapters = enumerate_gpu_adapters();
    let telemetry = state
        .telemetry
        .lock()
        .map_err(|_| "Telemetry lock poisoned")?
        .latest();
    let history = fetch_history_at(&state.db_path).unwrap_or_default();
    Ok(BootstrapInfo {
        adapters,
        telemetry,
        history,
    })
}

#[tauri::command]
fn list_adapters() -> Vec<GpuAdapterInfo> {
    enumerate_gpu_adapters()
}

#[tauri::command]
fn set_telemetry_options(
    state: State<'_, AppState>,
    nvml_gpu_index: Option<usize>,
    poll_ms: Option<usize>,
) -> Result<(), String> {
    let tel = state
        .telemetry
        .lock()
        .map_err(|_| "Telemetry lock poisoned")?;
    if let Some(idx) = nvml_gpu_index {
        tel.set_nvml_gpu(idx);
    }
    if let Some(ms) = poll_ms {
        tel.set_poll_ms(ms);
    }
    Ok(())
}

#[tauri::command]
async fn start_benchmark(
    app: AppHandle,
    state: State<'_, AppState>,
    req: BenchmarkRequest,
) -> Result<BenchmarkResult, String> {
    if state
        .bench_running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("A benchmark is already running.".to_string());
    }
    state.bench_cancel.store(false, Ordering::SeqCst);

    let running_flag = Arc::clone(&state.bench_running);
    let cancel_flag = Arc::clone(&state.bench_cancel);
    let tel_arc = Arc::clone(&state.telemetry);
    let db_path = state.db_path.clone();

    let res = tauri::async_runtime::spawn_blocking(move || {
        let out = run_benchmark(
            &req,
            Arc::clone(&cancel_flag),
            |prog| {
                let _ = app.emit("benchmark-progress", &prog);
            },
            || {
                tel_arc
                    .lock()
                    .map(|t| t.sample_gpu_summary())
                    .unwrap_or((None, None, Vec::new()))
            },
        );

        running_flag.store(false, Ordering::SeqCst);

        if let Ok(ref result) = out {
            let _ = insert_result_at(&db_path, result);
        }
        out
    })
    .await
    .map_err(|e| format!("Benchmark worker panicked: {e}"))?;

    res
}

#[tauri::command]
fn cancel_benchmark(state: State<'_, AppState>) -> Result<(), String> {
    state.bench_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
fn get_history(state: State<'_, AppState>) -> Result<Vec<HistoryRecord>, String> {
    fetch_history_at(&state.db_path)
}

#[tauri::command]
fn delete_history_entry(state: State<'_, AppState>, id: i64) -> Result<Vec<HistoryRecord>, String> {
    delete_record_at(&state.db_path, id)?;
    fetch_history_at(&state.db_path)
}

#[tauri::command]
fn clear_all_history(state: State<'_, AppState>) -> Result<(), String> {
    clear_history_at(&state.db_path)
}

#[tauri::command]
async fn export_history_dialog(
    state: State<'_, AppState>,
    format: String,
) -> Result<Option<String>, String> {
    let db_path = state.db_path.clone();
    let fmt = format.to_lowercase();
    let (title, ext, filter_name) = match fmt.as_str() {
        "csv" => ("Export Benchmark History (CSV)", "csv", "CSV Files"),
        "html" => ("Export Hardware Scorecard (HTML)", "html", "HTML Scorecard"),
        _ => ("Export Benchmark History (JSON)", "json", "JSON Files"),
    };

    tauri::async_runtime::spawn_blocking(move || {
        let picked = rfd::FileDialog::new()
            .set_title(title)
            .set_file_name(format!("gpu-bench-report.{ext}"))
            .add_filter(filter_name, &[ext])
            .save_file();

        let Some(path) = picked else {
            return Ok(None);
        };
        export_history_file(&db_path, &path, &fmt)?;
        Ok(Some(path.to_string_lossy().to_string()))
    })
    .await
    .map_err(|e| e.to_string())?
}

pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let db_path = default_db_path();
            let _ = db::init_db_at(&db_path);

            let app_handle = app.handle().clone();
            let tel = TelemetryService::start(move |frame| {
                let _ = app_handle.emit("telemetry-frame", &frame);
            });

            app.manage(AppState {
                telemetry: Arc::new(Mutex::new(tel)),
                db_path,
                bench_running: Arc::new(AtomicBool::new(false)),
                bench_cancel: Arc::new(AtomicBool::new(false)),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_bootstrap,
            list_adapters,
            set_telemetry_options,
            start_benchmark,
            cancel_benchmark,
            get_history,
            delete_history_entry,
            clear_all_history,
            export_history_dialog,
        ])
        .run(tauri::generate_context!())
        .expect("error while running GPU Bench v2");
}
