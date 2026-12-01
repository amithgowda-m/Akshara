"""Shared writer for extracted text (PRD section 24 format).

Output: UTF-8, LF, no BOM, one paragraph per line, one blank line between documents.
Extraction does NOT normalize or clean the text: corpus_v0 must stay raw so that
v0 vs v1 shows what cleaning did. We only remove what breaks the line format
(BOM, CR, embedded newlines) and empty paragraphs.
"""
import os
import re
from pathlib import Path
from typing import Iterable

from ..common.io_utils import open_out

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
EXTRACTED = ROOT / "data" / "extracted"

_LINEBREAKS = re.compile(r"[\r\n  \u0085]+")
BOM = "﻿"

Document = list[str]   # a document is a list of paragraphs


def clean_paragraph(p: str) -> str:
    """Make one paragraph fit on one line. No other changes."""
    return _LINEBREAKS.sub(" ", p.replace(BOM, "")).strip()


def split_paragraphs(text: str) -> Document:
    """Split a document's text on newlines into non-empty paragraph lines."""
    return [q for q in (clean_paragraph(p) for p in _LINEBREAKS.split(text.replace(BOM, ""))) if q]


class DocWriter:
    """Writes documents atomically: to <out>.tmp, renamed on close(). Counts what it writes."""

    def __init__(self, out_path):
        self.out_path = Path(out_path)
        self.tmp = self.out_path.with_name(self.out_path.name + ".tmp")
        self.f = open_out(self.tmp)
        self.documents = self.paragraphs = self.bytes = 0

    def write(self, doc: Iterable[str]) -> bool:
        paras = [q for q in (clean_paragraph(p) for p in doc) if q]
        if not paras:
            return False
        text = ("\n" if self.documents else "") + "\n".join(paras) + "\n"
        self.f.write(text)
        self.documents += 1
        self.paragraphs += len(paras)
        self.bytes += len(text.encode("utf-8"))
        return True

    def close(self):
        self.f.close()
        os.replace(self.tmp, self.out_path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if exc_type is None:
            self.close()
        else:
            self.f.close()
            self.tmp.unlink(missing_ok=True)
