"""Kannada Wikipedia XML dump -> our text format.

Uses WikiExtractor's own `Extractor` class (templates not expanded, like
`--no-templates`) but drives it ourselves instead of running its CLI: on this
Windows setup the 3.1.0 CLI stalled for good after writing 7,770 of ~35,700
articles, both with 7 processes and with 1, while calling `Extractor` directly
finishes the whole dump in about a minute with no article over the timeout.
So the stall is in the CLI's process plumbing, not in an article. As a safety
net every article is still cleaned in a worker process with a timeout; one
that times out or crashes is skipped and listed in
outputs/logs/extract_wiki_skipped.tsv.

We call it with mark_headers=True, so section headings come out as "## Title."
lines and can be dropped exactly (in plain mode they look like one-sentence
paragraphs). Lists and table remnants are already dropped by WikiExtractor.
From each article we drop the title, headings, any leftover list/table lines,
and everything from the references / external links / see also section onward.
Other leftover markup (<ref>, <chem>, ...) stays for cleaning rule 1, so v0 shows it.
"""
import bz2
import multiprocessing as mp
import re
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Iterator

from ..common.io_utils import LOG_DIR, open_out
from .common import Document, clean_paragraph

URLBASE = "https://kn.wikipedia.org/wiki"
TIMEOUT_S = 60

# Section headings after which an article is only references, links, categories.
STOP_SECTIONS = {
    "ಉಲ್ಲೇಖಗಳು", "ಉಲ್ಲೇಖ", "ಆಧಾರಗಳು", "ಆಕರಗಳು", "ಆಕರ", "ಟಿಪ್ಪಣಿಗಳು", "ಬಾಹ್ಯ ಸಂಪರ್ಕಗಳು",
    "ಬಾಹ್ಯ ಕೊಂಡಿಗಳು", "ಹೊರಗಿನ ಕೊಂಡಿಗಳು", "ಹೊರ ಸಂಪರ್ಕಗಳು", "ಇವನ್ನೂ ನೋಡಿ", "ಇದನ್ನೂ ನೋಡಿ",
    "ಇವನ್ನು ನೋಡಿ", "ಹೆಚ್ಚಿನ ಓದಿಗೆ", "ಗ್ರಂಥಸೂಚಿ", "ಉಲ್ಲೇಖಗಳು ಮತ್ತು ಟಿಪ್ಪಣಿಗಳು",
    "references", "external links", "see also", "notes", "further reading", "bibliography",
}
_LIST = re.compile(r"^\s*([*#:;]|[-–•]\s)")
_TABLE = re.compile(r"^\s*(\{\||\|\}|\|-|!|\|)")


def heading_key(line: str) -> str:
    return clean_paragraph(line).lstrip("#").strip().rstrip(".:!?").strip().lower()


# ---------- reading the dump ----------

def iter_pages(dump: Path) -> Iterator[tuple[str, str, str, str]]:
    """Stream (id, revid, title, wikitext) for namespace-0, non-redirect pages."""
    with bz2.open(dump, "rb") if str(dump).endswith(".bz2") else open(dump, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if not elem.tag.endswith("}page"):
                continue
            ns = elem.findtext("{*}ns")
            redirect = elem.find("{*}redirect") is not None
            if ns == "0" and not redirect:
                rev = elem.find("{*}revision")
                text = rev.findtext("{*}text") if rev is not None else None
                if text:
                    yield (elem.findtext("{*}id"), rev.findtext("{*}id") or "",
                           elem.findtext("{*}title") or "", text)
            elem.clear()


# ---------- cleaning one article (runs in a worker process) ----------

def clean_article(page: tuple[str, str, str, str]) -> list[str]:
    from wikiextractor.extract import Extractor
    pid, revid, title, text = page
    ex = Extractor(pid, revid, URLBASE, title, text.splitlines(keepends=True))
    return ex.clean_text(text, mark_headers=True, expand_templates=False)


def convert_article(title: str, lines: list[str]) -> Document:
    """WikiExtractor output lines (headings marked '## ') -> list of plain paragraphs."""
    out: Document = []
    title_key = heading_key(title)
    for raw in lines:
        line = clean_paragraph(raw)
        if not line:
            continue
        if line.startswith("## "):
            if heading_key(line) in STOP_SECTIONS:
                break
            continue
        if heading_key(line) == title_key or _LIST.match(line) or _TABLE.match(line):
            continue
        out.append(line)
    return out


# ---------- the driver: process pool with a per-article timeout ----------

def clean_pages(pages: Iterator[tuple], processes: int, timeout: float, skipped: list,
                worker=clean_article) -> Iterator[tuple]:
    """Yield (page, cleaned_lines) in dump order. A page that times out is skipped and the pool restarted."""
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes)
    window: deque = deque()
    try:
        def submit(page):
            window.append((page, pool.apply_async(worker, (page,))))

        def drain_one():
            nonlocal pool
            page, res = window.popleft()
            try:
                return page, res.get(timeout)
            except mp.TimeoutError:
                skipped.append((page[0], page[2], f"timeout {timeout}s"))
            except Exception as e:  # a WikiExtractor bug on one page must not stop the run
                skipped.append((page[0], page[2], f"{type(e).__name__}: {e}"[:200]))
                return None
            pool.terminate()       # the stuck worker never returns: start a fresh pool
            pool = ctx.Pool(processes)
            todo = [p for p, _ in window]
            window.clear()
            for p in todo:
                submit(p)
            return None

        for page in pages:
            submit(page)
            if len(window) >= processes * 16:
                got = drain_one()
                if got:
                    yield got
        while window:
            got = drain_one()
            if got:
                yield got
    finally:
        pool.terminate()


def iter_documents(dumps, max_docs: int | None = None, processes: int | None = None,
                   timeout: float = TIMEOUT_S) -> Iterator[Document]:
    processes = processes or max(1, (mp.cpu_count() or 2) - 1)
    skipped: list = []
    n = 0
    try:
        for dump in dumps:
            for (pid, _, title, _), lines in clean_pages(iter_pages(Path(dump)), processes, timeout, skipped):
                doc = convert_article(title, lines)
                if doc:
                    yield doc
                    n += 1
                    if max_docs and n >= max_docs:
                        return
    finally:
        with open_out(LOG_DIR / "extract_wiki_skipped.tsv") as f:
            f.write("page_id\ttitle\treason\n")
            for pid, title, reason in skipped:
                f.write(f"{pid}\t{title}\t{reason}\n")
        if skipped:
            print(f"  wiki: skipped {len(skipped)} article(s), see {LOG_DIR / 'extract_wiki_skipped.tsv'}")
