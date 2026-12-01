# Data collection and conversion (stage 1, steps 1 and 2)

Owner: member A. Every number below comes from a file in the repo or in `outputs/`;
rebuild them with the commands in the README.

## 1. Sources collected

| Source | Slug | Format | Licence | Raw file(s) | Raw bytes |
| --- | --- | --- | --- | --- | --- |
| Kannada Wikipedia dump (2026-11-01) | `wiki` | MediaWiki XML, bz2 | CC BY-SA 4.0 | `knwiki-latest-pages-articles.xml.bz2` | 116,143,864 |
| IndicCorp v2, `kn` split (first 1.5 GB) | `indiccorp2` | plain text | CC0 1.0 (HF card) | `kn.first1536MB.txt` | 1,610,612,632 |
| Sangraha verified/kan, shard 0 of 21 | `sangraha_v` | parquet (`doc_id`, `text`, `type`) | CC BY 4.0 | `data-0.parquet` | 368,175,508 |
| Sangraha unverified/kan, shard 0 of 4 | `sangraha_u` | parquet | CC BY 4.0 | `data-0.parquet` | 365,535,828 |

Source of truth: `manifest.csv` (URL, download date, licence, bytes, sha256 per file).

Ready but not collected (code tested; needs a human decision first):

| Source | Slug | What is needed | Notes |
| --- | --- | --- | --- |
| More Sangraha shards | `sangraha_v`, `sangraha_u` | `--max-files N` | ~0.35 GB each; only if more size is wanted |
| Kannada news sites | `news` | choose 3–5 sites, check their terms, put article URLs in `resources/news_urls.txt` | 1 req/s, honours robots.txt |
| Government PDFs / Wikisource | `pdf` | put files in `data/raw/pdf/` | legacy-font pages are detected and set aside |

The corpus already exceeds the size target without them; they would add register variety
(news HTML, literary PDFs) and real legacy-font examples for observation O4.

Why only part of IndicCorp v2: its Kannada file is a single 19,582,655,935-byte text file.
`src/download/indiccorp2.py` fetches only the first N bytes with an HTTP Range request
and trims back to the last complete document. 1.5 GB already gives 72.5M Kannada tokens,
well above the 50M "must hit" target.

## 2. Conversion to plain text

Target format (PRD section 4): UTF-8, LF, no BOM, one paragraph per line, one blank line
between documents. Extraction does **not** clean or normalize: v0 must stay raw so that
v0 vs v1 shows exactly what cleaning did.

| Format | Script | Method |
| --- | --- | --- |
| MediaWiki XML | `src/extract/wiki_xml.py` | Stream pages from the bz2 XML (namespace 0, no redirects); clean wikitext with WikiExtractor's `Extractor` (templates not expanded); drop headings, lists, table remnants, and everything from the references / external links section on |
| Plain text | `src/extract/txt.py` | Stream lines; detect UTF-16 by BOM; strip BOM and CR; collapse blank-line runs into one document break |
| Parquet | `src/extract/parquet.py` | Stream the `text` column with pyarrow in batches of 1,000 rows; one row = one document |
| HTML | `src/extract/html.py` | trafilatura (precision mode, no comments/tables/links); BeautifulSoup fallback takes `<p>` from `<article>`/`<main>`, skipping nav/header/footer/aside |
| PDF | `src/extract/pdf.py` | PyMuPDF per page; hard-wrapped lines joined into paragraphs; `detect_legacy_font()` flags pages with under 30% Kannada letters and either over 5% Latin-1 letters (Nudi/Baraha pattern) or over 70% ASCII letters; flagged pages go to `data/extracted/pdf_flagged.txt` |

Commands used:

```bash
python -m src.download.all --sources wiki
python -m src.download.all --sources indiccorp2 --max-bytes 1.5G
python -m src.download.all --sources sangraha_v sangraha_u --max-files 1
python -m src.extract.all --sources wiki indiccorp2 sangraha_v sangraha_u
python -m src.build_v0
bash scripts/check_format.sh data/sample/kn_sample.txt data/extracted/*.txt data/final/*.txt
```

## 3. Extracted text and corpus_v0

Per source (`data/final/corpus_v0.sources.tsv`; tokens from `src.common.tokenizer` on raw text, all classes):

| Source | Documents | Paragraphs | Tokens | Bytes | Extraction time |
| --- | ---: | ---: | ---: | ---: | ---: |
| wiki | 35,672 | 409,158 | 21,485,794 | 383,345,160 | 58.5 s |
| indiccorp2 | 2,762,912 | 2,762,912 | 90,857,050 | 1,607,849,487 | 20.9 s |
| sangraha_v | 174,762 | 1,478,390 | 53,942,869 | 948,703,102 | 24.8 s |
| sangraha_u | 156,394 | 1,155,991 | 51,536,528 | 946,730,724 | 24.4 s |
| **corpus_v0** | **3,129,740** | **5,806,451** | **217,822,241** | 3,886,628,473 (paragraph bytes) | build 238 s |

Token classes in v0 (`outputs/logs/build_v0.json`):

| Source | Kannada | Punctuation | Number | Other | Latin |
| --- | ---: | ---: | ---: | ---: | ---: |
| wiki | 16,528,378 (76.9%) | 3,558,386 (16.6%) | 605,146 (2.8%) | 563,807 (2.6%) | 230,077 (1.1%) |
| indiccorp2 | 72,519,644 (79.8%) | 13,665,384 (15.0%) | 1,883,416 (2.1%) | 2,526,714 (2.8%) | 261,892 (0.3%) |
| sangraha_v | 41,936,570 (77.7%) | 8,669,235 (16.1%) | 1,171,782 (2.2%) | 267,467 (0.5%) | 1,897,815 (3.5%) |
| sangraha_u | 41,665,082 (80.8%) | 7,808,373 (15.2%) | 1,119,905 (2.2%) | 32,306 (0.1%) | 910,862 (1.8%) |

v0 holds 172.6M Kannada-word tokens. "Other" is almost entirely zero-width characters (O12);
Sangraha has almost none because its publishers already normalized it (O18).
`data/final/corpus_v0.offsets.tsv` gives the line range of each source inside v0.

## 4. Format checks

Full output: `outputs/format_check.txt`.

| File | `file` says | BOM | CRLF lines | Invalid UTF-8 lines | Non-NFC lines | `wc -l -w -c` |
| --- | --- | --- | ---: | ---: | ---: | --- |
| data/extracted/wiki.txt | Unicode text, UTF-8 text | no | 0 | 0 | 0 | 444,829 / 16,584,273 / 383,380,831 |
| data/extracted/indiccorp2.txt | Unicode text, UTF-8 text | no | 0 | 0 | 273,593 | 5,525,823 / 72,268,612 / 1,610,612,398 |
| data/extracted/sangraha_v.txt | Unicode text, UTF-8 text | no | 0 | 0 | 605 | 1,653,151 / 44,667,858 / 948,877,863 |
| data/extracted/sangraha_u.txt | "saved news", Unicode text, UTF-8 text | no | 0 | 0 | 0 | 1,312,384 / 42,629,310 / 946,887,117 |
| data/final/corpus_v0.txt | Unicode text, UTF-8 text | no | 0 | 0 | 274,198 | 8,936,190 / 176,150,053 / 3,889,758,212 |
| data/final/corpus_v1.txt | Unicode text, UTF-8 text | no | 0 | 0 | **0** | 8,257,846 / 166,790,809 / 3,700,808,093 |

No UTF-16, BOM or CRLF fixes were needed: the extractors write UTF-8 with LF only. NFC is
deliberately not applied in v0; cleaning rule 3 does it for v1. ("saved news" is a guess by
libmagic's content heuristics for one file; the encoding checks on that file are clean.)

`wc -l` counts the blank lines between documents too. `wc -w` (run with `LC_ALL=C`:
ASCII-whitespace words) is lower than our token count because punctuation glued to words
counts as separate tokens in ours.

## 5. Problems met

1. **Wikimedia returned HTTP 403** to the default `python-requests` User-Agent. Fixed with a
   descriptive generic agent (`src/download/common.py`).
2. **IndicCorp v2 is one 19.6 GB file**, too big for a laptop workflow. Added `--max-bytes`
   with HTTP Range and trimming to a document break (O16).
3. **WikiExtractor's CLI stalled** after 7,770 of 35,672 articles on Windows, without an
   error, with 7 workers and with 1. Running its `Extractor` class from our own process pool
   finished the whole dump in 58.5 s; a 60 s per-article timeout and skip log stay as a
   safety net (O9).
4. **Section headings look like sentences** in WikiExtractor's plain output ("ಚರಿತ್ರೆ.").
   Calling it with `mark_headers=True` marks them `## `, so they are dropped exactly instead
   of guessed (a short-line rule would have deleted one-sentence stub articles).
5. **IndicCorp v2 has no document boundaries**: every paragraph is followed by a blank line,
   so documents = paragraphs (O10). This matters for the boilerplate miner in step 3.
6. **Unicode normalization**: 9.9% of IndicCorp paragraphs use decomposed two-part vowel
   signs (ೊ ೇ ೋ ೀ ೈ), none in Wikipedia (O11).
7. **Invisible characters**: ZWNJ, ZWJ, ZWSP and soft hyphens are frequent and split words
   in raw tokenization (O3, O12).
8. **Residue after extraction**: HTML entities, URLs and `<ref>`/`<chem>` remnants in
   Wikipedia; Latin-1 mojibake in IndicCorp (O13, O14).
9. A first version of `scripts/check_format.sh` counted CRLF with `grep $'\r$'`, which
   reported every line as CRLF under Git Bash even though the files were LF (the follow-up
   `dos2unix` changed 0 bytes: `wc -c` matched the bytes the extractor logged). The check now
   counts line endings in Python on raw bytes.

10. **Sangraha turns ":" into the visarga ಃ** after Kannada words: word-final ಃ is 4x as
    frequent as in Wikipedia, led by datelines such as ಬೆಂಗಳೂರುಃ and ನವದೆಹಲಿಃ (O19).
11. **Sangraha carries site boilerplate**: related-article teasers, social widgets and
    sign-offs repeated in up to 6,367 documents (O17); handled by cleaning rule 10.

## 6. Next

Cleaning (steps 3 and 4) is in [`cleaning.md`](cleaning.md). For analysis of v0, use
`do_normalize=False` where the point is to show raw noise (O3), and per source either
`data/extracted/<source>.txt` or the line ranges in `corpus_v0.offsets.tsv`.
