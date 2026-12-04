from datetime import datetime, timezone
import duckdb
import pandas as pd

DB_PATH = "bioguard_audit.duckdb"


def _conn():
    con = duckdb.connect(DB_PATH)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_runs (
            run_id VARCHAR PRIMARY KEY,
            condition VARCHAR,
            signal_score INTEGER,
            confidence_label VARCHAR,
            trials_count INTEGER,
            grounded BOOLEAN,
            latency_s DOUBLE,
            created_at VARCHAR
        )
        """
    )
    existing_cols = {
        row[1] for row in con.execute("PRAGMA table_info('audit_runs')").fetchall()
    }
    if "created_at" not in existing_cols:
        con.execute("ALTER TABLE audit_runs ADD COLUMN created_at VARCHAR")
    return con


def persist_run(
    run_id: str,
    condition: str,
    signal_score: int,
    confidence_label: str,
    trials_count: int,
    grounded: bool,
    latency_s: float,
):
    con = _conn()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    con.execute(
        """
        INSERT OR REPLACE INTO audit_runs
        (run_id, condition, signal_score, confidence_label, trials_count, grounded, latency_s, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            run_id,
            condition,
            int(signal_score),
            confidence_label,
            int(trials_count),
            bool(grounded),
            round(float(latency_s), 2),
            ts,
        ],
    )
    con.close()


def fetch_ledger() -> pd.DataFrame:
    con = _conn()
    df = con.execute("SELECT * FROM audit_runs ORDER BY rowid DESC").df()
    con.close()
    return df