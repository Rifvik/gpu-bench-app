use crate::bench::BenchmarkResult;
use chrono::Local;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryRecord {
    pub id: i64,
    pub timestamp: String,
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
    pub throttle_events: String,
    pub status: String,
}

pub fn default_db_path() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        let dir = PathBuf::from(appdata).join("GpuBenchV2");
        let _ = fs::create_dir_all(&dir);
        return dir.join("history.db");
    }
    PathBuf::from("history.db")
}

pub fn init_db_at(path: &Path) -> Result<Connection, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Failed creating DB dir: {e}"))?;
        }
    }
    let conn = Connection::open(path).map_err(|e| format!("Failed opening SQLite DB: {e}"))?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS benchmarks_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            test_type TEXT NOT NULL,
            gpu_name TEXT NOT NULL,
            backend TEXT NOT NULL,
            precision TEXT NOT NULL,
            config_summary TEXT NOT NULL,
            tflops REAL,
            bandwidth_gbs REAL,
            latency_ms REAL,
            p95_latency_ms REAL,
            throughput REAL,
            vram_allocated_mb REAL,
            duration_secs REAL NOT NULL,
            peak_temp_c REAL,
            avg_power_w REAL,
            tflops_per_watt REAL,
            throttle_events TEXT NOT NULL,
            status TEXT NOT NULL
        );",
    )
    .map_err(|e| format!("Failed creating schema: {e}"))?;
    Ok(conn)
}

pub fn insert_result_at(path: &Path, res: &BenchmarkResult) -> Result<i64, String> {
    let conn = init_db_at(path)?;
    let ts = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
    let throttles = if res.throttle_events.is_empty() {
        "None".to_string()
    } else {
        res.throttle_events.join(", ")
    };

    conn.execute(
        "INSERT INTO benchmarks_v2 (
            timestamp, test_type, gpu_name, backend, precision, config_summary,
            tflops, bandwidth_gbs, latency_ms, p95_latency_ms, throughput,
            vram_allocated_mb, duration_secs, peak_temp_c, avg_power_w,
            tflops_per_watt, throttle_events, status
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
        params![
            ts,
            res.test_type,
            res.gpu_name,
            res.backend,
            res.precision,
            res.config_summary,
            res.tflops,
            res.bandwidth_gbs,
            res.latency_ms,
            res.p95_latency_ms,
            res.throughput,
            res.vram_allocated_mb,
            res.duration_secs,
            res.peak_temp_c.map(|v| v as f64),
            res.avg_power_w.map(|v| v as f64),
            res.tflops_per_watt,
            throttles,
            res.status,
        ],
    )
    .map_err(|e| format!("Failed inserting benchmark: {e}"))?;

    Ok(conn.last_insert_rowid())
}

pub fn fetch_history_at(path: &Path) -> Result<Vec<HistoryRecord>, String> {
    let conn = init_db_at(path)?;
    let mut stmt = conn
        .prepare(
            "SELECT id, timestamp, test_type, gpu_name, backend, precision, config_summary,
                    tflops, bandwidth_gbs, latency_ms, p95_latency_ms, throughput,
                    vram_allocated_mb, duration_secs, peak_temp_c, avg_power_w,
                    tflops_per_watt, throttle_events, status
             FROM benchmarks_v2 ORDER BY id DESC",
        )
        .map_err(|e| format!("Failed querying history: {e}"))?;

    let rows = stmt
        .query_map([], |row| {
            Ok(HistoryRecord {
                id: row.get(0)?,
                timestamp: row.get(1)?,
                test_type: row.get(2)?,
                gpu_name: row.get(3)?,
                backend: row.get(4)?,
                precision: row.get(5)?,
                config_summary: row.get(6)?,
                tflops: row.get(7)?,
                bandwidth_gbs: row.get(8)?,
                latency_ms: row.get(9)?,
                p95_latency_ms: row.get(10)?,
                throughput: row.get(11)?,
                vram_allocated_mb: row.get(12)?,
                duration_secs: row.get(13)?,
                peak_temp_c: row.get::<_, Option<f64>>(14)?.map(|v| v as f32),
                avg_power_w: row.get::<_, Option<f64>>(15)?.map(|v| v as f32),
                tflops_per_watt: row.get(16)?,
                throttle_events: row.get(17)?,
                status: row.get(18)?,
            })
        })
        .map_err(|e| format!("Failed reading history rows: {e}"))?;

    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| format!("Row decode error: {e}"))?);
    }
    Ok(out)
}

pub fn delete_record_at(path: &Path, id: i64) -> Result<(), String> {
    let conn = init_db_at(path)?;
    conn.execute("DELETE FROM benchmarks_v2 WHERE id = ?1", params![id])
        .map_err(|e| format!("Failed deleting record: {e}"))?;
    Ok(())
}

pub fn clear_history_at(path: &Path) -> Result<(), String> {
    let conn = init_db_at(path)?;
    conn.execute("DELETE FROM benchmarks_v2", [])
        .map_err(|e| format!("Failed clearing history: {e}"))?;
    Ok(())
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

pub fn export_history_file(db_path: &Path, out_path: &Path, format: &str) -> Result<(), String> {
    let rows = fetch_history_at(db_path)?;
    match format {
        "json" => {
            let txt = serde_json::to_string_pretty(&rows)
                .map_err(|e| format!("JSON serialize error: {e}"))?;
            fs::write(out_path, txt).map_err(|e| format!("Write JSON error: {e}"))
        }
        "csv" => {
            let mut buf = String::from(
                "id,timestamp,test_type,gpu_name,backend,precision,config,tflops,bandwidth_gbs,latency_ms,p95_latency_ms,throughput,vram_mb,duration_s,peak_temp_c,avg_power_w,tflops_per_watt,throttles,status\n",
            );
            for r in &rows {
                let opt = |v: Option<f64>| v.map(|x| format!("{x:.3}")).unwrap_or_default();
                let opt32 = |v: Option<f32>| v.map(|x| format!("{x:.1}")).unwrap_or_default();
                buf.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{},{},{},{},{}\n",
                    r.id,
                    csv_escape(&r.timestamp),
                    csv_escape(&r.test_type),
                    csv_escape(&r.gpu_name),
                    csv_escape(&r.backend),
                    csv_escape(&r.precision),
                    csv_escape(&r.config_summary),
                    opt(r.tflops),
                    opt(r.bandwidth_gbs),
                    opt(r.latency_ms),
                    opt(r.p95_latency_ms),
                    opt(r.throughput),
                    opt(r.vram_allocated_mb),
                    r.duration_secs,
                    opt32(r.peak_temp_c),
                    opt32(r.avg_power_w),
                    opt(r.tflops_per_watt),
                    csv_escape(&r.throttle_events),
                    csv_escape(&r.status),
                ));
            }
            fs::write(out_path, buf).map_err(|e| format!("Write CSV error: {e}"))
        }
        "html" => {
            let mut trs = String::new();
            for r in &rows {
                let score = if let Some(tf) = r.tflops {
                    format!("<strong>{tf:.2} TFLOPS</strong>")
                } else if let Some(bw) = r.bandwidth_gbs {
                    format!("<strong>{bw:.1} GB/s</strong>")
                } else if let Some(tp) = r.throughput {
                    format!("<strong>{tp:.0} samples/s</strong> ({:.2} ms)", r.latency_ms.unwrap_or(0.0))
                } else if let Some(vm) = r.vram_allocated_mb {
                    format!("<strong>{vm:.0} MB</strong>")
                } else {
                    "—".to_string()
                };
                let eff = r
                    .tflops_per_watt
                    .map(|e| format!("{e:.3} TF/W"))
                    .unwrap_or_else(|| "—".to_string());
                let temp = r
                    .peak_temp_c
                    .map(|t| format!("{t:.0}°C"))
                    .unwrap_or_else(|| "—".to_string());
                trs.push_str(&format!(
                    "<tr><td>{}</td><td>{}</td><td>{} ({})</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>\n",
                    r.timestamp, r.test_type, r.gpu_name, r.backend, r.config_summary, score, eff, temp, r.throttle_events
                ));
            }
            let html = format!(
                r#"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>GPU Bench v2 Hardware Scorecard</title>
<style>
body {{ font-family: Segoe UI, sans-serif; background:#0b101d; color:#e6eefc; padding:32px; }}
h1 {{ color:#10f5a0; margin-bottom:4px; }}
p {{ color:#8b9dc3; margin-top:0; }}
table {{ width:100%; border-collapse:collapse; margin-top:20px; background:#121a2e; border-radius:10px; overflow:hidden; }}
th, td {{ padding:10px 12px; border-bottom:1px solid #1f2d4a; text-align:left; font-size:13px; }}
th {{ background:#16223b; color:#00e5ff; }}
</style></head>
<body>
<h1>GPU Bench v2 — Hardware Scorecard</h1>
<p>Generated on {} · Cross-Vendor Rust + wgpu Compute Benchmark Suite</p>
<table>
<thead><tr><th>Timestamp</th><th>Test</th><th>GPU (Backend)</th><th>Config</th><th>Score</th><th>Efficiency</th><th>Peak Temp</th><th>Throttles</th></tr></thead>
<tbody>{}</tbody>
</table>
</body></html>"#,
                Local::now().format("%Y-%m-%d %H:%M:%S"),
                trs
            );
            fs::write(out_path, html).map_err(|e| format!("Write HTML scorecard error: {e}"))
        }
        other => Err(format!("Unknown export format: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_insert_fetch_delete_and_exports_work() {
        let tmp = std::env::temp_dir().join(format!(
            "gpubench_v2_test_{}.db",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp);

        let sample = BenchmarkResult {
            test_type: "GEMM".to_string(),
            gpu_name: "Test GPU".to_string(),
            backend: "Dx12".to_string(),
            precision: "FP32 (WGSL Tiled)".to_string(),
            config_summary: "2048×2048 · 8 iters".to_string(),
            tflops: Some(12.34),
            bandwidth_gbs: None,
            latency_ms: None,
            p95_latency_ms: None,
            throughput: None,
            vram_allocated_mb: Some(48.0),
            duration_secs: 1.12,
            peak_temp_c: Some(68.0),
            avg_power_w: Some(110.0),
            tflops_per_watt: Some(0.112),
            throttle_events: Vec::new(),
            status: "Completed".to_string(),
        };

        let id = insert_result_at(&tmp, &sample).unwrap();
        let rows = fetch_history_at(&tmp).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].id, id);
        assert_eq!(rows[0].tflops, Some(12.34));

        let html_out = tmp.with_extension("html");
        export_history_file(&tmp, &html_out, "html").unwrap();
        assert!(fs::read_to_string(&html_out).unwrap().contains("12.34 TFLOPS"));

        delete_record_at(&tmp, id).unwrap();
        assert!(fetch_history_at(&tmp).unwrap().is_empty());

        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&html_out);
    }
}
