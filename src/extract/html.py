"""HTML pages (news): article paragraphs only. trafilatura first, BeautifulSoup fallback.

trafilatura removes menus, footers, "read also" boxes and comments. If it finds
nothing, the fallback takes <p> elements from <article> (or <main>, or <body>)
and skips paragraphs inside nav/header/footer/aside/form/script/style.
"""
from typing import Iterator

import trafilatura
from bs4 import BeautifulSoup

from .common import Document, split_paragraphs

_BOILER_PARENTS = {"nav", "header", "footer", "aside", "form", "script", "style", "noscript", "figcaption"}


def decode_html(raw: bytes) -> str:
    """Decode HTML bytes: UTF-8 if valid, else let BeautifulSoup sniff the declared charset."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return str(BeautifulSoup(raw, "lxml"))


def extract_trafilatura(html: str) -> Document:
    text = trafilatura.extract(html, output_format="txt", include_comments=False,
                               include_tables=False, include_links=False, favor_precision=True)
    return split_paragraphs(text) if text else []


def extract_bs4(html: str) -> Document:
    soup = BeautifulSoup(html, "lxml")
    root = soup.find("article") or soup.find("main") or soup.body or soup
    out = []
    for p in root.find_all("p"):
        if any(parent.name in _BOILER_PARENTS for parent in p.parents):
            continue
        text = p.get_text(" ", strip=True)
        if text:
            out.append(text)
    return out


def extract_html(html: str | bytes) -> Document:
    if isinstance(html, bytes):
        html = decode_html(html)
    return extract_trafilatura(html) or extract_bs4(html)


def iter_documents(paths, max_docs: int | None = None) -> Iterator[Document]:
    """One HTML file = one document."""
    for n, path in enumerate(paths):
        if max_docs and n >= max_docs:
            return
        with open(path, "rb") as f:
            yield extract_html(f.read())
