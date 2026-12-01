"""PDF sources: PyMuPDF per page, with a legacy-font detector (PRD section 5.1, rule 9).

Many Kannada PDFs use ASCII-mapped fonts (Nudi, Baraha): the glyphs look Kannada
on screen, but the text layer holds Latin / Latin-1 characters such as "¸ÀÄ".
Pages like that are written to data/extracted/pdf_flagged.txt, not the main output.
"""
import unicodedata
from typing import Iterator

import pymupdf

from ..common.kannada import kannada_letter_ratio
from .common import Document, clean_paragraph


def detect_legacy_font(text: str, min_letters: int = 30) -> bool:
    """True if a page is mostly non-Kannada letters, i.e. likely legacy-font gibberish.

    Signal: few Kannada letters and either many Latin-1 supplement letters (À-ÿ,
    typical of Nudi/Baraha mappings) or almost only Latin letters.
    """
    letters = [c for c in text if unicodedata.category(c)[0] == "L"]
    if len(letters) < min_letters:
        return False
    kn = kannada_letter_ratio(text)
    latin1 = sum("À" <= c <= "ÿ" for c in letters) / len(letters)
    latin = sum(c.isascii() for c in letters) / len(letters)
    return kn < 0.3 and (latin1 > 0.05 or latin > 0.7)


def page_paragraphs(text: str) -> Document:
    """PDF text is hard-wrapped: join lines inside a block, split blocks on blank lines."""
    paras, cur = [], []
    for line in text.splitlines():
        line = line.strip()
        if line:
            cur.append(line)
        elif cur:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return [q for q in (clean_paragraph(p) for p in paras) if q]


def iter_pages(path) -> Iterator[tuple[int, str]]:
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            yield i + 1, page.get_text("text")


def iter_documents(paths, flagged: list | None = None, max_docs: int | None = None) -> Iterator[Document]:
    """One PDF = one document. Flagged pages are appended to `flagged` as (file, page, paragraphs)."""
    for n, path in enumerate(paths):
        if max_docs and n >= max_docs:
            return
        doc: Document = []
        for page_no, text in iter_pages(path):
            paras = page_paragraphs(text)
            if detect_legacy_font(text):
                if flagged is not None:
                    flagged.append((str(path), page_no, paras))
                continue
            doc.extend(paras)
        yield doc
