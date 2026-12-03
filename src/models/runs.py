"""Shared helper to append/upsert experiment metrics into runs.csv (PRD section 4)."""
import csv
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS_PATH = ROOT / "runs.csv"
RUNS_COLS = [
    "date", "member", "component", "model", "config_file",
    "data_version", "split", "metric", "value", "seed", "notes",
]


def log_run(
    component: str,
    model: str,
    metric: str,
    value: float | int | str,
    *,
    member: str = "C",
    config_file: str = "",
    data_version: str = "v1",
    split: str = "heldout",
    seed: int = 42,
    notes: str = "",
    runs_path: Path = RUNS_PATH,
) -> dict:
    """Upsert one metric row in runs.csv keyed by (component, model, config_file, data_version, split, metric, seed)."""
    row = {
        "date": dt.date.today().isoformat(),
        "member": member,
        "component": component,
        "model": model,
        "config_file": config_file,
        "data_version": data_version,
        "split": split,
        "metric": metric,
        "value": str(value),
        "seed": str(seed),
        "notes": notes,
    }
    key = (component, model, config_file, data_version, split, metric, str(seed))
    rows: list[dict] = []
    if runs_path.exists():
        with open(runs_path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rkey = (
                    r.get("component", ""),
                    r.get("model", ""),
                    r.get("config_file", ""),
                    r.get("data_version", ""),
                    r.get("split", ""),
                    r.get("metric", ""),
                    r.get("seed", ""),
                )
                if rkey != key:
                    rows.append(r)
    rows.append(row)
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    with open(runs_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return row
