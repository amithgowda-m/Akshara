"""Plain-text sources (IndicCorp v1/v2): already one paragraph per line, blank line between documents.

Streams line by line; detects UTF-16 (BOM) and decodes it; removes BOM and CR;
collapses runs of blank lines to a single document break.
"""
from pathlib import Path
from typing import Iterator

from .common import Document


def _encoding(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(4)
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    return "utf-8-sig"   # utf-8, dropping a leading BOM if present


def iter_documents(path, max_docs: int | None = None) -> Iterator[Document]:
    doc: Document = []
    n = 0
    with open(path, encoding=_encoding(Path(path)), errors="replace", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n").replace("﻿", "").strip()
            if line:
                doc.append(line)
                continue
            if doc:
                yield doc
                n += 1
                doc = []
                if max_docs and n >= max_docs:
                    return
    if doc:
        yield doc
