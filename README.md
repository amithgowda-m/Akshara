# Akshara

Kannada corpus engineering and NLP (NLP EL, Phases 1 and 2). We build a large, clean,
UTF-8 Kannada plain-text corpus with a reproducible pipeline, analyse it, and then train
tokenizers, embeddings, language models, a classifier and an NER tagger on it.

The full plan is in [`docs/PRD.md`](docs/PRD.md). Rules for AI coding tools are in [`CLAUDE.md`](CLAUDE.md).

## Setup

```bash
python -m venv .venv            # Python 3.11
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests
```

## Pipeline status

| Step | Owner | What | Status |
| --- | --- | --- | --- |
| 0 | A | Repo, `CLAUDE.md`, shared `src/common/` (Kannada script helpers, the one tokenizer, StageLog), sample file, tests | done |
| 1 | A | Downloaders `src/download/` + `manifest.csv` | done |
| 2 | A | Extractors `src/extract/` (wiki XML, HTML, PDF, parquet, txt) | done |
| 3 | A | `src/build_v0.py`, `scripts/check_format.sh`, `report/data_collection.md` | done |
| 4–5 | C | Type-token and coverage on v0 | next |
| 6–9 | B | Boilerplate, cleaning, dedup, corpus_v1 | |
| 10–18 | C, D | Analysis, segmentation, splits, report | |

## Rebuilding corpus_v0 (member A's steps)

```bash
# 1. download (resumable; complete files are skipped; manifest.csv gets one row per file)
python -m src.download.all --sources wiki indiccorp2 --max-bytes 1.5G --dry-run
python -m src.download.all --sources wiki indiccorp2 --max-bytes 1.5G
python -m src.download.all --sources sangraha --max-files 2      # optional bulk, ~350 MB per shard
python -m src.download.all --sources news                        # URLs from resources/news_urls.txt

# 2. extract to data/extracted/<source>.txt (one paragraph per line, blank line between documents)
python -m src.extract.all --sources wiki indiccorp2

# 3. concatenate to data/final/corpus_v0.txt (+ .sources.tsv, .offsets.tsv) and check formats
python -m src.build_v0
bash scripts/check_format.sh          # writes outputs/format_check.txt
```

`--max-bytes` exists because IndicCorp v2's Kannada file is a single 19.6 GB text file; the
downloader fetches only its first N bytes (HTTP Range) and trims back to the last document break.

## Layout

```text
src/common/      kannada.py, tokenizer.py, io_utils.py  (shared; do not edit casually)
src/download/    wiki.py, indiccorp2.py, sangraha.py, news.py, all.py
src/extract/     wiki_xml.py, html.py, pdf.py, parquet.py, txt.py, all.py
src/build_v0.py  corpus_v0 + sidecars
scripts/         check_format.sh, make_sample.py
data/sample/     kn_sample.txt (messy test lines; everything runs on it first)
data/            raw/ extracted/ interim/ clean/ final/  (git-ignored)
outputs/         stats/, logs/ (StageLog JSON), format_check.txt
report/          per-step write-ups
manifest.csv     every raw file: source, url, date, licence, bytes, sha256
observations.md  observation and inference log (PRD section 8)
runs.csv         Phase 2 experiment log
```

## Licences of sources

Kannada Wikipedia (CC BY-SA 4.0), IndicCorp v2 (CC0 per the HF card), Sangraha (CC BY 4.0),
IndicCorp v1 (CC BY-NC 4.0). Academic use only; see `manifest.csv` per file.
