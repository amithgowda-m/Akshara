"""Tests for src/extract and src/build_v0 with small inline Kannada snippets (PRD step 2)."""
import pyarrow as pa
import pyarrow.parquet as pq

from src.build_v0 import build
from src.extract import all as extract_all
from src.extract import html, parquet, pdf, txt, wiki_xml
from src.extract.common import DocWriter, split_paragraphs

NEWS_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>ಸುದ್ದಿ</title></head><body>
<nav><ul><li>ಮುಖಪುಟ</li><li>ರಾಜ್ಯ</li><li>ಕ್ರೀಡೆ</li></ul></nav>
<header><p>ಇಂದಿನ ಪ್ರಮುಖ ಸುದ್ದಿಗಳು</p></header>
<article>
<h1>ಮೈಸೂರು ದಸರಾ ಸಂಭ್ರಮ</h1>
<p>ಮೈಸೂರು ದಸರಾ ಹಬ್ಬವನ್ನು ಈ ವರ್ಷವೂ ಅದ್ದೂರಿಯಾಗಿ ಆಚರಿಸಲಾಯಿತು. ಲಕ್ಷಾಂತರ ಜನರು ಜಂಬೂ ಸವಾರಿಯನ್ನು ವೀಕ್ಷಿಸಿದರು.</p>
<p>ಅರಮನೆಯ ದೀಪಾಲಂಕಾರ ಎಲ್ಲರ ಗಮನ ಸೆಳೆಯಿತು. ರಾಜ್ಯದ ವಿವಿಧ ಭಾಗಗಳಿಂದ ಪ್ರವಾಸಿಗರು ನಗರಕ್ಕೆ ಆಗಮಿಸಿದ್ದರು.</p>
<aside><p>ಇದನ್ನೂ ಓದಿ: ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರಿ ಮಳೆ</p></aside>
<p>ಜಿಲ್ಲಾಡಳಿತವು ಉತ್ಸವಕ್ಕಾಗಿ ವಿಶೇಷ ಬಸ್ ವ್ಯವಸ್ಥೆ ಮಾಡಿತ್ತು ಎಂದು ಅಧಿಕಾರಿಗಳು ತಿಳಿಸಿದರು.</p>
</article>
<footer><p>© 2024 ಎಲ್ಲಾ ಹಕ್ಕುಗಳನ್ನು ಕಾಯ್ದಿರಿಸಲಾಗಿದೆ.</p></footer>
<script>var x = "ಸ್ಕ್ರಿಪ್ಟ್";</script>
</body></html>"""


# ---------- html ----------

def test_html_keeps_article_paragraphs_only():
    paras = html.extract_html(NEWS_HTML)
    text = "\n".join(paras)
    assert any(p.startswith("ಮೈಸೂರು ದಸರಾ ಹಬ್ಬವನ್ನು") for p in paras)
    assert "ಜಿಲ್ಲಾಡಳಿತವು" in text
    for boiler in ("ಮುಖಪುಟ", "ಹಕ್ಕುಗಳನ್ನು", "ಸ್ಕ್ರಿಪ್ಟ್", "ಇಂದಿನ ಪ್ರಮುಖ"):
        assert boiler not in text


def test_html_bs4_fallback_skips_boilerplate():
    paras = html.extract_bs4(NEWS_HTML)
    assert len(paras) == 3
    assert not any("ಇದನ್ನೂ ಓದಿ" in p for p in paras)


def test_html_from_bytes_and_non_utf8():
    assert html.extract_html(NEWS_HTML.encode("utf-8"))
    latin = "<html><head><meta charset='iso-8859-1'></head><body><article><p>caf\xe9 au lait is a drink here.</p></article></body></html>"
    assert "café" in " ".join(html.extract_bs4(html.decode_html(latin.encode("latin-1"))))


# ---------- txt ----------

def test_txt_documents_crlf_bom_blank_runs(tmp_path):
    p = tmp_path / "kn.txt"
    p.write_bytes("﻿ಒಂದನೇ ಸಾಲು.\r\nಎರಡನೇ ಸಾಲು.\r\n\r\n\r\n\r\nಹೊಸ ದಾಖಲೆ.\r\n".encode("utf-8"))
    docs = list(txt.iter_documents(p))
    assert docs == [["ಒಂದನೇ ಸಾಲು.", "ಎರಡನೇ ಸಾಲು."], ["ಹೊಸ ದಾಖಲೆ."]]


def test_txt_utf16_and_max_docs(tmp_path):
    p = tmp_path / "u16.txt"
    p.write_bytes("ಅ ಆ\n\nಇ ಈ\n\nಉ ಊ\n".encode("utf-16"))
    assert list(txt.iter_documents(p)) == [["ಅ ಆ"], ["ಇ ಈ"], ["ಉ ಊ"]]
    assert len(list(txt.iter_documents(p, max_docs=2))) == 2


# ---------- parquet ----------

def test_parquet_streams_text_column(tmp_path):
    p = tmp_path / "data-0.parquet"
    table = pa.table({"doc_id": ["a", "b", "c"],
                      "text": ["ಮೊದಲ ಪ್ಯಾರಾ.\nಎರಡನೇ ಪ್ಯಾರಾ.", "", "ಮೂರನೇ ದಾಖಲೆ.\n\n\nಕೊನೆ."],
                      "type": ["x", "x", "x"]})
    pq.write_table(table, p)
    docs = list(parquet.iter_documents(p, batch_size=2))
    assert docs == [["ಮೊದಲ ಪ್ಯಾರಾ.", "ಎರಡನೇ ಪ್ಯಾರಾ."], ["ಮೂರನೇ ದಾಖಲೆ.", "ಕೊನೆ."]]
    assert len(list(parquet.iter_documents(p, max_docs=1))) == 1


# ---------- pdf ----------

NUDI_GIBBERISH = "¸ÀPÁðgÀ ¸ÀÄvÉÆÛÃ¯É ¸ÀASÉå: £ÀUÀgÀ C©üªÀÈ¢Þ E¯ÁSÉ ¨ÉAUÀ¼ÀÆgÀÄ ¢£ÁAPÀ ªÀiÁ£Àå DAiÀÄÄPÀÛgÀÄ"


def test_detect_legacy_font():
    assert pdf.detect_legacy_font(NUDI_GIBBERISH)
    assert not pdf.detect_legacy_font("ಕರ್ನಾಟಕ ಸರ್ಕಾರದ ಸುತ್ತೋಲೆ ಸಂಖ್ಯೆ ನಗರಾಭಿವೃದ್ಧಿ ಇಲಾಖೆ ಬೆಂಗಳೂರು ದಿನಾಂಕ ಮಾನ್ಯ ಆಯುಕ್ತರು")
    assert not pdf.detect_legacy_font("ಸಂಖ್ಯೆ 12")           # too few letters to judge


def test_pdf_page_paragraphs_join_hard_wraps():
    text = "ಮೊದಲ ಸಾಲು ಇಲ್ಲಿ\nಮುಂದುವರಿಯುತ್ತದೆ.\n\nಹೊಸ ಪ್ಯಾರಾ.\n"
    assert pdf.page_paragraphs(text) == ["ಮೊದಲ ಸಾಲು ಇಲ್ಲಿ ಮುಂದುವರಿಯುತ್ತದೆ.", "ಹೊಸ ಪ್ಯಾರಾ."]


def test_pdf_flagged_pages_go_aside(tmp_path):
    import pymupdf as fitz
    p = tmp_path / "gov.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "This page has only Latin text, as legacy fonts produce.\nMore words follow here.")
    doc.save(p)
    flagged = []
    docs = list(pdf.iter_documents([p], flagged))
    assert docs == [[]] and len(flagged) == 1 and flagged[0][1] == 1


# ---------- writer, all.py, build_v0 ----------

def test_split_paragraphs_and_writer_format(tmp_path):
    assert split_paragraphs("ಅ\r\n\r\nಆ ಇ") == ["ಅ", "ಆ", "ಇ"]
    out = tmp_path / "x.txt"
    with DocWriter(out) as w:
        w.write(["ಒಂದು", "  ", "ಎರಡು\rಮೂರು"])
        w.write([])
        w.write(["ನಾಲ್ಕು"])
    raw = out.read_bytes()
    assert raw == "ಒಂದು\nಎರಡು ಮೂರು\n\nನಾಲ್ಕು\n".encode("utf-8")
    assert w.documents == 2 and w.paragraphs == 3


def test_extract_all_and_build_v0(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    raw, ext, final = tmp_path / "raw", tmp_path / "extracted", tmp_path / "final"
    (raw / "indiccorp2").mkdir(parents=True)
    (raw / "indiccorp2" / "kn.txt").write_text("ಇದು ಮೊದಲ ದಾಖಲೆ.\n\nಇದು ಎರಡನೇ ದಾಖಲೆ. ಇದರಲ್ಲಿ 2 ವಾಕ್ಯಗಳಿವೆ.\n",
                                              encoding="utf-8")
    (raw / "news").mkdir()
    (raw / "news" / "a.html").write_text(NEWS_HTML, encoding="utf-8")
    extract_all.main(["--sources", "indiccorp2", "news", "wiki",
                      "--raw-dir", str(raw), "--out-dir", str(ext)])
    assert (ext / "indiccorp2.txt").exists() and (ext / "news.txt").exists()
    assert not (ext / "wiki.txt").exists()          # no input -> skipped, no empty file
    (ext / "pdf_flagged.txt").write_text("ignored\n", encoding="utf-8")

    rows = build(ext, final / "corpus_v0.txt")
    v0 = (final / "corpus_v0.txt").read_text(encoding="utf-8")
    assert v0.startswith("ಇದು ಮೊದಲ ದಾಖಲೆ.\n\nಇದು ಎರಡನೇ ದಾಖಲೆ.")
    assert v0.endswith("\n") and not v0.endswith("\n\n") and "\n\n\n" not in v0
    assert "ignored" not in v0
    by = {r["source"]: r for r in rows}
    assert by["indiccorp2"]["documents"] == 2 and by["news"]["documents"] == 1
    assert by["indiccorp2"]["tokens"] == 12       # 4 + 8 tokens (words, number, dots)
    tsv = (final / "corpus_v0.sources.tsv").read_text(encoding="utf-8").splitlines()
    assert tsv[0] == "source\tdocuments\tparagraphs\ttokens\tbytes" and len(tsv) == 3
    offs = (final / "corpus_v0.offsets.tsv").read_text(encoding="utf-8").splitlines()
    lines = v0.split("\n")
    src, a, b = offs[2].split("\t")
    assert src == "news" and lines[int(a) - 1].startswith("ಮೈಸೂರು")


# ---------- wiki ----------

WIKITEXT = """'''ಹಂಪಿ''' [[ಕರ್ನಾಟಕ]]ದ [[ವಿಜಯನಗರ ಜಿಲ್ಲೆ]]ಯಲ್ಲಿರುವ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ.

== ಇತಿಹಾಸ ==
ಹಂಪಿ ವಿಜಯನಗರ ಸಾಮ್ರಾಜ್ಯದ ರಾಜಧಾನಿಯಾಗಿತ್ತು.

* ಪಟ್ಟಿಯ ಒಂದು ಅಂಶ
* ಇನ್ನೊಂದು ಅಂಶ

{| class="wikitable"
| ಕೋಷ್ಟಕ || ಸಾಲು
|}

== ಉಲ್ಲೇಖಗಳು ==
ಈ ಸಾಲು ಉಲ್ಲೇಖ ವಿಭಾಗದಲ್ಲಿದೆ ಆದ್ದರಿಂದ ಬಿಡಬೇಕು.
"""

DUMP_XML = """<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
<page><title>ಹಂಪಿ</title><ns>0</ns><id>1</id><revision><id>10</id><text>{text}</text></revision></page>
<page><title>Hampi</title><ns>0</ns><id>2</id><redirect title="ಹಂಪಿ" /><revision><id>11</id><text>#REDIRECT [[ಹಂಪಿ]]</text></revision></page>
<page><title>ಸದಸ್ಯ:ಯಾರೋ</title><ns>2</ns><id>3</id><revision><id>12</id><text>ಬಳಕೆದಾರ ಪುಟ</text></revision></page>
</mediawiki>"""


def test_wiki_convert_article_drops_headings_lists_tables_refs():
    lines = wiki_xml.clean_article(("1", "10", "ಹಂಪಿ", WIKITEXT))
    doc = wiki_xml.convert_article("ಹಂಪಿ", lines)
    assert doc == ["ಹಂಪಿ ಕರ್ನಾಟಕದ ವಿಜಯನಗರ ಜಿಲ್ಲೆಯಲ್ಲಿರುವ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ.",
                   "ಹಂಪಿ ವಿಜಯನಗರ ಸಾಮ್ರಾಜ್ಯದ ರಾಜಧಾನಿಯಾಗಿತ್ತು."]


def test_wiki_short_sentence_is_not_mistaken_for_heading():
    lines = wiki_xml.clean_article(("5", "50", "ಕೆರೆ", "ಇದು ಒಂದು ಕೆರೆ.\n\n== ಸ್ಥಳ ==\nಕೆರೆ ಊರಿನಲ್ಲಿದೆ.\n"))
    assert wiki_xml.convert_article("ಕೆರೆ", lines) == ["ಇದು ಒಂದು ಕೆರೆ.", "ಕೆರೆ ಊರಿನಲ್ಲಿದೆ."]


def test_wiki_iter_pages_skips_redirects_and_other_namespaces(tmp_path):
    import bz2
    from xml.sax.saxutils import escape
    dump = tmp_path / "knwiki-test-pages-articles.xml.bz2"
    dump.write_bytes(bz2.compress(DUMP_XML.format(text=escape(WIKITEXT)).encode("utf-8")))
    pages = list(wiki_xml.iter_pages(dump))
    assert [(p[0], p[2]) for p in pages] == [("1", "ಹಂಪಿ")]


def test_wiki_driver_skips_a_page_that_hangs(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(wiki_xml, "LOG_DIR", tmp_path)
    monkeypatch.setattr(io, "LOG_DIR", tmp_path)
    pages = [("1", "10", "ಎ", "ಮೊದಲ ಲೇಖನ ಇಲ್ಲಿದೆ."), ("2", "20", "HANG", "x"), ("3", "30", "ಬಿ", "ಮೂರನೇ ಲೇಖನ.")]
    skipped = []
    out = list(wiki_xml.clean_pages(iter(pages), processes=2, timeout=3, skipped=skipped,
                                    worker=_hanging_clean))
    assert [p[0] for p, _ in out] == ["1", "3"]
    assert skipped and skipped[0][0] == "2" and "timeout" in skipped[0][2]


def _hanging_clean(page):
    if page[2] == "HANG":
        import time
        time.sleep(60)
    return wiki_xml.clean_article(page)
