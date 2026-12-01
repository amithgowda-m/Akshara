# Akshara

Kannada NLP from corpus to models (NLP EL). We build a large, clean, UTF-8 Kannada
corpus with a reproducible pipeline, analyse it, train tokenizers, embeddings and language
models on it, use them for classification and NER, and finish with a demo app and one report.

The plan is [`docs/PRD.md`](docs/PRD.md). Rules for AI coding tools are in [`CLAUDE.md`](CLAUDE.md).

## The plan: 4 stages in series, 16 steps

Each member owns one stage, receives one handoff, delivers one handoff, and never comes back.

| Stage | Owner | Steps | Delivers | Status |
| --- | --- | --- | --- | --- |
| 1. Corpus | A | 1 setup · 2 acquire + extract + v0 · 3 cleaning · 4 dedup + v1 | frozen `corpus_v1.txt` | steps 1–2 done |
| 2. Sentences and analysis | B | 5 segmentation · 6 sentences + split · 7 vocabulary analysis · 8 lengths + chapters | `sentences_v1.txt`, `train.txt`, `heldout.txt`, analysis | prep |
| 3. Representations and LMs | C | 9 tokenizers · 10 embeddings · 11 n-gram LMs · 12 neural LMs | chosen tokenizer, embeddings, LMs | prep |
| 4. Applications and delivery | D | 13 classification · 14 NER · 15 demo · 16 final report | demo app, report | prep |

While waiting for their stage, B, C and D do the prep work in PRD section 2.1 (code on the
sample file, evaluation sets, downloading labelled datasets, baselines).

## Setup

```bash
python -m venv .venv            # Python 3.11
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-models.txt    # stages 3-4
python -m pytest -q tests
```

## Rebuilding the corpus (stage 1)

```bash
# acquire (resumable; complete files are skipped; manifest.csv gets one row per file)
python -m src.download.all --sources wiki indiccorp2 --max-bytes 1.5G --dry-run
python -m src.download.all --sources wiki indiccorp2 --max-bytes 1.5G
python -m src.download.all --sources sangraha --max-files 1      # ~350 MB per shard
python -m src.download.all --sources news                        # URLs from resources/news_urls.txt

# extract to data/extracted/<source>.txt (one paragraph per line, blank line between documents)
python -m src.extract.all --sources wiki indiccorp2 sangraha_v sangraha_u

# concatenate to data/final/corpus_v0.txt (+ .sources.tsv, .offsets.tsv) and check formats
python -m src.build_v0
bash scripts/check_format.sh          # writes outputs/format_check.txt
```

`--max-bytes` exists because IndicCorp v2's Kannada file is a single 19.6 GB text file; the
downloader fetches only its first N bytes (HTTP Range) and trims back to the last document break.

## Layout

```text
src/common/      kannada.py, tokenizer.py, io_utils.py  (shared; do not edit casually)
src/download/    wiki.py, indiccorp2.py, sangraha.py, news.py, all.py      stage 1
src/extract/     wiki_xml.py, html.py, pdf.py, parquet.py, txt.py, all.py  stage 1
src/build_v0.py  corpus_v0 + sidecars                                      stage 1
src/clean/       cleaning rules, dedup, corpus_v1                          stage 1
src/segment/  src/analysis/                                                stage 2
src/models/      tokenizers/, embeddings/, lm/                             stage 3
src/apps/        classify/, ner/, demo/                                    stage 4
scripts/         check_format.sh, make_sample.py
data/sample/     kn_sample.txt (messy test lines; everything runs on it first)
data/            raw/ extracted/ interim/ clean/ final/  (git-ignored)
outputs/         stats/, logs/ (StageLog JSON), format_check.txt
report/          one chapter per stage, assembled by D
manifest.csv     every raw file: source, url, date, licence, bytes, sha256
observations.md  observation and inference log (PRD section 9)
runs.csv         model experiment log (steps 9-14)
```

## Licences of sources

Kannada Wikipedia (CC BY-SA 4.0), IndicCorp v2 (CC0 per the HF card), Sangraha (CC BY 4.0),
IndicCorp v1 (CC BY-NC 4.0). Academic use only; see `manifest.csv` per file.
