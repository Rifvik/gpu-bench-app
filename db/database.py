import sqlite3
import os
import json
from datetime import datetime

DB_PATH = "history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS benchmarks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            test_type TEXT NOT NULL,
            gpu_name TEXT NOT NULL,
            precision TEXT,
            matrix_size TEXT,
            tflops REAL,
            duration REAL,
            batch_size INTEGER,
            latency_ms REAL,
            throughput REAL,
            vram_limit_mb REAL,
            status TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def insert_benchmark(data):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    
    cursor.execute('''
        INSERT INTO benchmarks (
            timestamp, test_type, gpu_name, precision, matrix_size, 
            tflops, duration, batch_size, latency_ms, throughput, vram_limit_mb, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        timestamp,
        data.get("test_type", "Unknown"),
        data.get("gpu_name", "Unknown"),
        data.get("precision", None),
        data.get("matrix_size", None),
        data.get("tflops", None),
        data.get("duration", None),
        data.get("batch_size", None),
        data.get("latency_ms", None),
        data.get("throughput", None),
        data.get("vram_limit_mb", None),
        data.get("status", "Completed")
    ))
    conn.commit()
    conn.close()

def fetch_history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM benchmarks ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def export_history(filepath, format="json"):
    history = fetch_history()
    if format == "json":
        with open(filepath, "w") as f:
            json.dump(history, f, indent=4)
    elif format == "csv":
        if not history:
            return
        import csv
        with open(filepath, "w", newline='') as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
