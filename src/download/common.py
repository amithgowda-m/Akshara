"""Shared download helpers: resumable HTTP, sha256, manifest.csv (PRD sections 4 and 5.1).

Files are written to <dest>.part and renamed only when complete, so a file that
exists under its final name is always complete and is skipped on re-run.
"""
import csv
import datetime as dt
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import requests

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "manifest.csv"
MANIFEST_COLS = ["source", "file", "url", "downloaded_on", "licence", "bytes", "sha256"]
# Generic client name; Wikimedia rejects the default python-requests agent.
USER_AGENT = "akshara-corpus-builder/0.1 (academic Kannada NLP coursework)"
CHUNK = 1 << 20


@dataclass
class RemoteFile:
    source: str                    # slug from PRD section 4
    url: str
    dest: Path                     # absolute path under data/raw/<source>/
    licence: str
    size: int | None = None        # expected bytes, if known
    max_bytes: int | None = None   # download only the first N bytes (cut at a document break)

    @property
    def rel(self) -> str:
        return self.dest.relative_to(ROOT).as_posix()


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def trim_to_document_break(path: Path) -> None:
    """Cut a partial text download back to the last blank line, so no document is cut in half."""
    size = path.stat().st_size
    tail = min(size, 8 * CHUNK)
    with open(path, "rb+") as f:
        f.seek(size - tail)
        buf = f.read()
        cut = buf.rfind(b"\n\n")
        if cut == -1:
            cut = buf.rfind(b"\n")
        if cut != -1:
            f.truncate(size - tail + cut + 1)


def download(rf: RemoteFile, sess: requests.Session | None = None, log=print) -> bool:
    """Download rf.url to rf.dest. Returns True if bytes were fetched, False if already complete."""
    if rf.dest.exists():
        log(f"  skip (complete) {rf.rel}")
        return False
    sess = sess or session()
    rf.dest.parent.mkdir(parents=True, exist_ok=True)
    part = rf.dest.with_name(rf.dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    want = rf.max_bytes or rf.size
    if want and have >= want:
        log(f"  .part already has {have:,} bytes")
    else:
        headers = {}
        if have or rf.max_bytes:
            end = str(rf.max_bytes - 1) if rf.max_bytes else ""
            headers["Range"] = f"bytes={have}-{end}"
        with sess.get(rf.url, headers=headers, stream=True, timeout=60) as r:
            if r.status_code == 200 and have:
                have = 0  # server ignored Range: start over
            elif r.status_code not in (200, 206):
                r.raise_for_status()
            done, next_report = have, have + 100 * CHUNK
            with open(part, "ab" if have else "wb") as f:
                for block in r.iter_content(CHUNK):
                    f.write(block)
                    done += len(block)
                    if done >= next_report:
                        total = f" / {want / CHUNK:,.0f} MB" if want else ""
                        log(f"  {rf.rel}: {done / CHUNK:,.0f} MB{total}")
                        next_report += 100 * CHUNK
    if rf.max_bytes:
        trim_to_document_break(part)
    elif rf.size and part.stat().st_size != rf.size:
        raise IOError(f"{rf.rel}: got {part.stat().st_size} bytes, expected {rf.size}; re-run to resume")
    os.replace(part, rf.dest)
    log(f"  done {rf.rel} ({rf.dest.stat().st_size:,} bytes)")
    return True


def record(rf: RemoteFile, manifest: Path = MANIFEST) -> dict:
    """Add or replace the manifest row for rf (one row per file; safe to re-run)."""
    row = {
        "source": rf.source,
        "file": rf.rel,
        "url": rf.url,
        "downloaded_on": dt.date.today().isoformat(),
        "licence": rf.licence,
        "bytes": rf.dest.stat().st_size,
        "sha256": sha256_file(rf.dest),
    }
    rows = []
    if manifest.exists():
        with open(manifest, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["file"] != row["file"]]
    rows.append(row)
    rows.sort(key=lambda r: (r["source"], r["file"]))
    with open(manifest, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return row


def in_manifest(rf: RemoteFile, manifest: Path = MANIFEST) -> bool:
    if not manifest.exists():
        return False
    with open(manifest, encoding="utf-8", newline="") as f:
        return any(r["file"] == rf.rel for r in csv.DictReader(f))
