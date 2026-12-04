# Akshara

Kannada NLP from corpus to models (NLP EL). We build a large, clean, UTF-8 Kannada
corpus with a reproducible pipeline, analyse it, train tokenizers, embeddings and language
models on it, use them for classification and NER, and finish with a demo app and one report.

The plan is [`docs/PRD.md`](docs/PRD.md). Rules for AI coding tools are in [`CLAUDE.md`](CLAUDE.md). A detailed walkthrough of the codebase and functionality is in [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md).

## The plan: 4 stages in series, 16 steps

Each member owns one stage, receives one handoff, delivers one handoff, and never comes back.

| Stage | Owner | Steps | Delivers | Status |
| --- | --- | --- | --- | --- |
| 1. Corpus | A | 1 setup · 2 acquire + extract + v0 · 3 cleaning · 4 dedup + v1 | frozen `corpus_v1.txt` | **done**, handed off ([report/handoff_stage1.md](report/handoff_stage1.md)) |
| 2. Sentences and analysis | B | 5 segmentation · 6 sentences + split · 7 vocabulary analysis · 8 lengths + chapters | `sentences_v1.txt`, `train.txt`, `heldout.txt`, analysis | **done** ([report/handoff_stage2.md](report/handoff_stage2.md)) |
| 3. Representations and LMs | C | 9 tokenizers · 10 embeddings · 11 n-gram LMs · 12 neural LMs | chosen tokenizer, embeddings, LMs | **done** ([representations](report/representations.md), [lm](report/lm.md)) |
| 4. Applications and delivery | D | 13 classification · 14 NER · 15 demo · 16 final report | demo app, report | **done** ([report/final_report.md](report/final_report.md)) |

All four stages are complete. The full write-up is [`report/final_report.md`](report/final_report.md).

## Running the demo

```bash
pip install -r requirements.txt -r requirements-models.txt
# trained models are git-ignored (only models/spm is committed); rebuild the CPU ones in minutes:
python -m src.apps.classify.data --dataset indicnlp_news
python -m src.apps.classify.baselines --data-dir data/final/clf/indicnlp_news
python -m src.apps.ner.data --dataset naamapadam
python -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll --max-train-sents 25000 --max-iterations 80
python -m src.apps.demo.app          # http://127.0.0.1:7860
```

Embeddings, language models, BiLSTM-CRF and IndicBERTv2 need `data/final/train.txt` (stage 2) and, for
the neural ones, a CUDA build of torch; see the `Makefile` targets `step9`-`step14`.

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

# concatenate to data/final/corpus_v0.txt (+ .sources.tsv, .offsets.tsv)
python -m src.build_v0

# clean (rules 1-11), then global dedup -> data/clean/<source>.txt and data/final/corpus_v1.txt
python -m src.clean.mine_boilerplate          # review outputs/boilerplate_candidates.tsv -> resources/boilerplate_patterns.txt
python -m src.clean.clean --sources wiki indiccorp2 sangraha_v sangraha_u --jobs 4
python -m src.clean.profile --in data/interim/wiki.clean.txt   # quick check, any file
python -m src.clean.dedup --near-dup-sample 200000
python -m src.clean.profile --in data/final/corpus_v0.txt --tag v0 --max-lines 0
python -m src.clean.profile --in data/final/corpus_v1.txt --tag v1 --max-lines 0
python -m src.clean.report_cleaning            # writes report/cleaning.md
bash scripts/check_format.sh                  # writes outputs/format_check.txt
```

Corpus v1 (frozen): 201.3M tokens, 164.1M Kannada words, 99.17% Kannada share of word tokens, 0 exact duplicates.

`--max-bytes` exists because IndicCorp v2's Kannada file is a single 19.6 GB text file; the
downloader fetches only its first N bytes (HTTP Range) and trims back to the last document break.
Downloads use `truststore` (when installed) so HTTPS verification works with the native OS trust
store across macOS, Windows, and Linux, falling back to `certifi` if unavailable.

## Sentences and analysis (stage 2)

```bash
# 1. Sentence segmentation & abbreviation mining (step 5)
python -m src.segment.mine_abbrev --in data/final/corpus_v1.txt --out outputs/abbrev_candidates.tsv
python -m src.segment.sample_gold --in-dir data/clean --out gold/to_annotate.txt --n 300 --seed 42
python -m src.segment.eval_segment --gold gold/segmentation_gold.txt --errors outputs/segment_errors.tsv

# 2. Build sentences_v1.txt and deterministic 90/10 split (step 6)
python -m src.segment.segment --in data/final/corpus_v1.txt --out data/final/sentences_v1.txt --dedup
python -m src.segment.split --in data/final/sentences_v1.txt --train data/final/train.txt --heldout data/final/heldout.txt

# 3. Vocabulary analysis: type-token, coverage, Zipf/Heaps, OOV, aksharas (step 7)
python -m src.analysis.type_token --in data/final/corpus_v0.txt --tag v0_all --all-tokens
python -m src.analysis.type_token --in data/final/corpus_v0.txt --tag v0
python -m src.analysis.type_token --in data/final/corpus_v1.txt --tag v1
bash scripts/unix_freq.sh data/final/corpus_v1.txt outputs/freq_unix_top100.txt
python -m src.analysis.coverage --freq outputs/freq_v1.tsv --tag v1 --compare v0
python -m src.analysis.zipf_heaps --in data/final/corpus_v1.txt --freq outputs/freq_v1.tsv --tag v1
python -m src.analysis.heldout_oov --train data/final/train.txt --heldout data/final/heldout.txt --tag v1
python -m src.analysis.aksharas --in data/final/corpus_v1.txt --tag v1

# 4. Sentence and word length analysis (step 8)
python -m src.analysis.length_stats --sentences data/final/sentences_v1.txt --tag v1 --v0 data/final/corpus_v0.txt --by-source data/clean
```

All Stage 2 scripts can be verified in seconds on `data/sample/kn_sample.txt` before running on the full corpus.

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
scripts/         check_format.sh, make_sample.py, unix_freq.sh
resources/       kn_abbreviations.txt, boilerplate_patterns.txt, news_urls.txt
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
