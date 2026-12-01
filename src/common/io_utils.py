"""Streaming I/O and the StageLog audit record every script writes."""
import json
import time
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "outputs" / "logs"


def read_lines(path):
    """Yield lines without their line endings. Never loads the whole file."""
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for line in f:
            yield line.rstrip("\r\n")


def open_out(path):
    """Open a text file for writing as UTF-8, LF, no BOM; creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "w", encoding="utf-8", newline="\n")


class StageLog:
    """with StageLog("clean", input=a, output=b) as log: log.add(lines_in=1); log.set(rules={...})"""

    def __init__(self, stage, **meta):
        self.stage = stage
        self.data = {"stage": stage, **{k: str(v) for k, v in meta.items()}}
        self.counts = {}

    def add(self, **kw):
        for k, v in kw.items():
            self.counts[k] = self.counts.get(k, 0) + v

    def set(self, **kw):
        self.data.update(kw)

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.data.update(counts=self.counts, seconds=round(time.time() - self.t0, 2))
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / f"{self.stage}.json").write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{self.stage}] {self.counts} in {self.data['seconds']}s")
