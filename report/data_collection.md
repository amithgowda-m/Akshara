# Data collection and conversion (Phase 1, steps 1 to 3)

Owner: member A. Every number below comes from a file in the repo or in `outputs/`;
rebuild them with the commands in the README.

## 1. Sources collected

| Source | Slug | Format | Licence | Raw file(s) | Raw bytes |
| --- | --- | --- | --- | --- | --- |
| Kannada Wikipedia dump (2026-11-01) | `wiki` | MediaWiki XML, bz2 | CC BY-SA 4.0 | `knwiki-latest-pages-articles.xml.bz2` | 116,143,864 |
| IndicCorp v2, `kn` split (first 1.5 GB) | `indiccorp2` | plain text | CC0 1.0 (HF card) | `kn.first1536MB.txt` | 1,610,612,632 |

Source of truth: `manifest.csv` (URL, download date, licence, bytes, sha256 per file).

Ready but not yet downloaded (code and dry run verified, `python -m src.download.all --dry-run`):

| Source | Slug | Size available | Notes |
| --- | --- | --- | --- |
| Sangraha verified/kan | `sangraha_v` | 21 parquet shards, ~0.35 GB each | `--max-files N` limits shards |
| Sangraha unverified/kan | `sangraha_u` | 4 parquet shards, ~0.37 GB each (1.46 GB total) | |
| Kannada news sites | `news` | URLs go in `resources/news_urls.txt` | 1 req/s, honours robots.txt; check each site's terms first |
| Government PDFs / Wikisource | `pdf` | put files in `data/raw/pdf/` | legacy-font pages are detected and set aside |

Why only part of IndicCorp v2: its Kannada file is a single 19,582,655,935-byte text file.
`src/download/indiccorp2.py` fetches only the first N bytes with an HTTP Range request
and trims back to the last complete document. 1.5 GB already gives 72.5M Kannada tokens,
well above the 50M "must hit" target.

## 2. Conversion to plain text

Target format (PRD section 24): UTF-8, LF, no BOM, one paragraph per line, one blank line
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
python -m src.extract.all --sources wiki indiccorp2
python -m src.build_v0
bash scripts/check_format.sh data/sample/kn_sample.txt data/extracted/*.txt data/final/*.txt
```

## 3. Extracted text and corpus_v0

Per source (`data/final/corpus_v0.sources.tsv`; tokens from `src.common.tokenizer` on raw text, all classes):

| Source | Documents | Paragraphs | Tokens | Bytes | Extraction time |
| --- | ---: | ---: | ---: | ---: | ---: |
| wiki | 35,672 | 409,158 | 21,485,794 | 383,345,160 | 58.5 s |
| indiccorp2 | 2,762,912 | 2,762,912 | 90,857,050 | 1,607,849,487 | 20.9 s |
| **corpus_v0** | **2,798,584** | **3,172,070** | **112,342,844** | 1,993,993,230 on disk | build 95 s |

Token classes in v0 (`outputs/logs/build_v0.json`):

| Source | Kannada | Punctuation | Number | Other | Latin |
| --- | ---: | ---: | ---: | ---: | ---: |
| wiki | 16,528,378 (76.9%) | 3,558,386 (16.6%) | 605,146 (2.8%) | 563,807 (2.6%) | 230,077 (1.1%) |
| indiccorp2 | 72,519,644 (79.8%) | 13,665,384 (15.0%) | 1,883,416 (2.1%) | 2,526,714 (2.8%) | 261,892 (0.3%) |

v0 holds 89.0M Kannada-word tokens. "Other" is almost entirely zero-width characters (observation O12).
`data/final/corpus_v0.offsets.tsv` gives the line range of each source inside v0
(wiki: lines 1 to 444,829; indiccorp2: 444,831 to 5,970,653).

## 4. Format checks (brief step 3)

Full output: `outputs/format_check.txt`.

| File | `file` says | BOM | CRLF lines | Invalid UTF-8 lines | Non-NFC lines | `wc -l -w -c` |
| --- | --- | --- | ---: | ---: | ---: | --- |
| data/extracted/wiki.txt | Unicode text, UTF-8 text | no | 0 | 0 | 0 | 444,829 / 16,584,273 / 383,380,831 |
| data/extracted/indiccorp2.txt | Unicode text, UTF-8 text | no | 0 | 0 | 273,593 | 5,525,823 / 72,268,612 / 1,610,612,398 |
| data/final/corpus_v0.txt | Unicode text, UTF-8 text | no | 0 | 0 | 273,593 | 5,970,653 / 88,852,885 / 1,993,993,230 |

No UTF-16, BOM or CRLF fixes were needed: the extractors write UTF-8 with LF only. NFC is
deliberately not applied in v0; cleaning rule 3 does it for v1.

`wc -w` (run with `LC_ALL=C`: ASCII-whitespace words, 88.9M) is lower than our token count (112.3M) because
punctuation glued to words counts as separate tokens in ours.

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
   so documents = paragraphs (O10). This matters for the boilerplate miner in step 6.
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

## 6. Handoff to step 4 (member C)

- `data/final/corpus_v0.txt`: 112.3M tokens, 89.0M Kannada words, UTF-8, LF.
- Analyse v0 with `do_normalize=False` where the point is to show raw noise (O3).
- Per-source analysis: use `data/extracted/<source>.txt`, or the line ranges in `corpus_v0.offsets.tsv`.
