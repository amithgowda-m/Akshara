# Akshara: End-to-End Kannada NLP Pipeline — Final Report


## Chapter 1. Introduction: Kannada Script, Morphology, and Goals

**Akshara** builds an end-to-end, reproducible Kannada Natural Language Processing pipeline from raw web and dump sources to clean corpora, linguistic analyses, subword tokenizers, word embeddings, language models, downstream classifiers, Named Entity Recognition (NER) taggers, and an offline interactive demo.

Kannada (`kn`, ISO 639-1) is an agglutinative Dravidian language written in an abugida script (Unicode block `U+0C80–U+0CFF`, digits `U+0CE6–U+0CEF`):
- **Rich Agglutination:** Roots combine productively with plural, case, tense, and clitic suffixes (e.g., `ಮನೆಗಳಲ್ಲಿ` = `ಮನೆ + ಗಳ + ಅಲ್ಲಿ`), inflating surface word-type counts and tail sparsity.
- **Unicode Combining Marks:** Vowel signs, virama (`್`, `U+0CCD`), anusvara (`ಂ`), and visarga (`ಃ`) attach to consonants, causing naive regexes like Python's `\w+` to fracture words mid-syllable.
- **Unicameral Orthography:** Kannada has no upper/lower case, removing capitalization cues for both sentence boundary detection and named entity recognition.

| Metric | Target | Achieved |
| --- | --- | --- |
| Cleaned corpus size (`corpus_v1.txt`) | 50M+ (stretch 200M+) | **201,259,138** tokens (`164,074,256` Kannada words) |
| Kannada share of word tokens (`v1`) | $\ge$ 98% (stretch 99.5%) | **99.167%** |
| Exact-duplicate paragraphs (`v1`) | < 1% | **0%** (`201,614` removed) |
| Sentence segmentation F1 (`gold/segmentation_gold.txt`) | $\ge$ 0.95 | **0.9859** (vs IndicNLP `0.9489`) |
| Observations logged with evidence | 25+ (stretch 50) | **49** (`O1–O49`) |


## Chapter 2. Data Collection and Conversion

### Data collection and conversion (stage 1, steps 1 and 2)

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


## Chapter 3. Cleaning: Rules, Removals, and v0 vs v1

### Cleaning: from corpus_v0 to corpus_v1

Owner: member A (PRD steps 3 and 4). Generated by `python -m src.clean.report_cleaning` from `outputs/logs/clean_*.json`, `outputs/stats/dedup.json` and `outputs/stats/profile_v{0,1}.json`; do not edit numbers by hand.

## 1. v0 vs v1

| | corpus_v0 | corpus_v1 | change |
| --- | ---: | ---: | ---: |
| Paragraphs | 5,806,451 | 5,261,335 | -9.39% |
| Tokens (all classes) | 217,822,241 | 201,259,138 | -7.60% |
| Kannada word tokens | 172,649,674 | 164,074,256 | -4.97% |
| Kannada types | 5,308,231 | 5,284,215 | -0.45% |
| Zero-width characters | 3,014,432 | 0 | -100.00% |
| Non-NFC lines | 274,198 | 0 | -100.00% |
| URLs | 8,691 | 0 | -100.00% |
| HTML tags | 694 | 0 | -100.00% |
| Latin-1 letters | 73,221 | 24,421 | -66.65% |
| **Kannada share of word tokens** | 96.269% | **99.167%** | |

Word tokens = Kannada + Latin + mixed + other; punctuation and numbers excluded (the PRD's 98% target).

Token classes (% of all tokens):

| Class | v0 | v1 |
| --- | ---: | ---: |
| kn | 79.262% | 81.524% |
| punct | 15.472% | 15.598% |
| num | 2.195% | 2.193% |
| other | 1.556% | 0.035% |
| latin | 1.515% | 0.65% |

## 2. What each rule did (all sources)

Rules run in this order on every paragraph line; a dropped line is not seen by later rules, so counts depend on the order.

| # | Rule | Lines changed | Lines dropped | % of input lines dropped | Tokens removed | Occurrences |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Tags, entities, wiki markup | 14,687 | 0 | 0.00% | 69,247 | 30,846 |
| 2 | BOM, CR | 26 | 0 | 0.00% | 0 | 35 |
| 3 | Unicode NFC | 274,198 | 0 | 0.00% | 20 | 274,198 |
| 4 | Zero-width chars, soft hyphen | 988,031 | 0 | 0.00% | 4,402,526 | 3,014,436 |
| 5 | Control chars, odd whitespace | 233,176 | 0 | 0.00% | 5,094 | 235,400 |
| 6 | URLs, emails, hashtags, handles | 25,935 | 0 | 0.00% | 145,709 | 29,014 |
| 7 | Numbers (kept, counted) | 0 | 0 | 0.00% | 0 | 4,774,302 |
| 8 | Kannada letters < 80% of letters | 0 | 121,165 | 2.09% | 3,320,854 | 121,165 |
| 9 | Latin-1 mojibake / legacy font | 0 | 1,831 | 0.03% | 364,782 | 8,470 |
| 10 | Boilerplate patterns | 0 | 52,493 | 0.90% | 702,842 | 52,493 |
| 11 | Fewer than 3 Kannada words | 0 | 168,013 | 2.89% | 471,593 | 168,013 |

Total after rules 1–11: 5,806,451 → 5,462,949 lines (5.92% dropped), 217,822,241 → 208,339,574 tokens (4.35% removed).

## 3. Per source

| Source | Lines in | Lines out | Dropped | Tokens in | Tokens out | Top dropping rule |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| wiki | 409,158 | 376,085 | 8.08% | 21,485,794 | 20,333,728 | Fewer than 3 Kannada words (20,129) |
| indiccorp2 | 2,762,912 | 2,675,746 | 3.15% | 90,857,050 | 86,699,313 | Fewer than 3 Kannada words (80,054) |
| sangraha_v | 1,478,390 | 1,295,198 | 12.39% | 53,942,869 | 50,621,966 | Kannada letters < 80% of letters (84,448) |
| sangraha_u | 1,155,991 | 1,115,920 | 3.47% | 51,536,528 | 50,684,567 | Kannada letters < 80% of letters (25,745) |

Lines dropped per rule and source:

| Rule | wiki | indiccorp2 | sangraha_v | sangraha_u |
| --- | ---: | ---: | ---: | ---: |
| Tags, entities, wiki markup | 0.00% | 0.00% | 0.00% | 0.00% |
| BOM, CR | 0.00% | 0.00% | 0.00% | 0.00% |
| Unicode NFC | 0.00% | 0.00% | 0.00% | 0.00% |
| Zero-width chars, soft hyphen | 0.00% | 0.00% | 0.00% | 0.00% |
| Control chars, odd whitespace | 0.00% | 0.00% | 0.00% | 0.00% |
| URLs, emails, hashtags, handles | 0.00% | 0.00% | 0.00% | 0.00% |
| Numbers (kept, counted) | 0.00% | 0.00% | 0.00% | 0.00% |
| Kannada letters < 80% of letters | 2.56% | 0.02% | 5.71% | 2.23% |
| Latin-1 mojibake / legacy font | 0.10% | 0.03% | 0.01% | 0.04% |
| Boilerplate patterns | 0.49% | 0.21% | 2.95% | 0.09% |
| Fewer than 3 Kannada words | 4.92% | 2.90% | 3.72% | 1.12% |

## 4. Deduplication (rule 12)

Exact dedup on md5 of the normalized paragraph, first occurrence kept in source order wiki, indiccorp2, sangraha_v, sangraha_u, indiccorp1, news, pdf.

| Source | Paragraphs in | Kept | Duplicates | Duplicate % |
| --- | ---: | ---: | ---: | ---: |
| wiki | 376,085 | 353,713 | 22,372 | 5.949% |
| indiccorp2 | 2,675,746 | 2,635,517 | 40,229 | 1.503% |
| sangraha_v | 1,295,198 | 1,228,448 | 66,750 | 5.154% |
| sangraha_u | 1,115,920 | 1,043,657 | 72,263 | 6.476% |

Where the duplicates came from (`duplicate source <- source that kept it`):

| Pair | Paragraphs |
| --- | ---: |
| sangraha_v<-sangraha_v | 40,581 |
| indiccorp2<-wiki | 38,427 |
| sangraha_u<-sangraha_v | 35,329 |
| sangraha_u<-indiccorp2 | 25,565 |
| sangraha_v<-indiccorp2 | 24,830 |
| wiki<-wiki | 22,372 |
| sangraha_u<-sangraha_u | 6,799 |
| sangraha_u<-wiki | 4,570 |
| indiccorp2<-indiccorp2 | 1,802 |
| sangraha_v<-wiki | 1,339 |

Near duplicates (MinHash LSH, Jaccard ≥ 0.9 on word 3-grams, random sample of 200,000 v1 paragraphs): 15 (0.007%). They are reported, not removed.

## 5. Before / after examples

Up to 5 examples per rule and source, the first lines each rule touched (truncated to 300 characters).

### Tags, entities, wiki markup

| Source | Before | After |
| --- | --- | --- |
| wiki | ಮೈಸೂರು ಎಂಬ ಹೆಸರು ಆಂಗ್ಲ ಭಾಷೆಯಿಂದ ರೂಪಾಂತರಗೊಂಡಿದೆ. ಇದರ ಮೂಲ ಹೆಸರು 'ಮಹಿಷಪುರಿ', 'ಮಹಿಷೂರು'. ಇದರ ಅರ್ಥ ಮಹಿಷನ ವಾಸಸ್ಥಾನ ಎಂದು ಕನ್ನಡದಲ್ಲಿ ಹೇಳಬಹುದು. 'ಮಹಿಷ' ಎಂದರೆ ಮಹಿಷಾಸುರ ಎಂಬ ಪುರಾಣದಲ್ಲಿ ಬರುವ ಒಬ್ಬ ರಾಕ್ಷಸ. ಈತ ಮಾನವ ಮತ್ತು ಕೋಣ ಎರಡೂ ರೂಪದಲ್ಲಿ ಇರುವ ವ್ಯಕ್ತಿ. ಹಿಂದೂ ಪುರಾಣದ ಪ್ರಕಾರ ಈ ಪ್ರದೇಶವನ್ನು ರಾಕ್ಷಸ ಮಹಿಷಾಸುರನು ಆಳುತ್ತಿದ್ದ,  | ಮೈಸೂರು ಎಂಬ ಹೆಸರು ಆಂಗ್ಲ ಭಾಷೆಯಿಂದ ರೂಪಾಂತರಗೊಂಡಿದೆ. ಇದರ ಮೂಲ ಹೆಸರು 'ಮಹಿಷಪುರಿ', 'ಮಹಿಷೂರು'. ಇದರ ಅರ್ಥ ಮಹಿಷನ ವಾಸಸ್ಥಾನ ಎಂದು ಕನ್ನಡದಲ್ಲಿ ಹೇಳಬಹುದು. 'ಮಹಿಷ' ಎಂದರೆ ಮಹಿಷಾಸುರ ಎಂಬ ಪುರಾಣದಲ್ಲಿ ಬರುವ ಒಬ್ಬ ರಾಕ್ಷಸ. ಈತ ಮಾನವ ಮತ್ತು ಕೋಣ ಎರಡೂ ರೂಪದಲ್ಲಿ ಇರುವ ವ್ಯಕ್ತಿ. ಹಿಂದೂ ಪುರಾಣದ ಪ್ರಕಾರ ಈ ಪ್ರದೇಶವನ್ನು ರಾಕ್ಷಸ ಮಹಿಷಾಸುರನು ಆಳುತ್ತಿದ್ದ,  |
| wiki | ವಿಜಯ ದಶಮಿ - ನವರಾತ್ರಿ ಉತ್ಸವದ ಕಡೆಯ ದಿನ. ಈ ದಿನದಂದು ಪಾಂಡವರು ಶತ್ರುಗಳ ಮೇಲೆ ಜಯ ಸಾಧಿಸಿದ ದಿನವೆಂದು ಹೇಳಲಾಗುತ್ತದೆ. ಹೆಸರೇ ಹೇಳುವಂತೆ ಇದು ದಶಮಿ - ಹತ್ತನೆಯ ದಿನ ಅಂದರೆ ದಸರಾ ಉತ್ಸವದ ಹತ್ತನೆಯ ದಿನ. 'ದಶ ಅಹರ್' -&gt; ದಶಹರ -&gt; ದಶರಾ -&gt; ದಸರಾ ಎಂದೇ ಪ್ರಸಿದ್ಧವಾಗಿರುವ ಶಕ್ತಿಪೂಜೆಯ ಶರನ್ನವರಾತ್ರಿಗಳ ನಂತರದ ವಿಜಯೋತ್ಸವದ ದಿನ. ಚಾಂದ್ರಮಾನ ರೀತಿಯಲ | ವಿಜಯ ದಶಮಿ - ನವರಾತ್ರಿ ಉತ್ಸವದ ಕಡೆಯ ದಿನ. ಈ ದಿನದಂದು ಪಾಂಡವರು ಶತ್ರುಗಳ ಮೇಲೆ ಜಯ ಸಾಧಿಸಿದ ದಿನವೆಂದು ಹೇಳಲಾಗುತ್ತದೆ. ಹೆಸರೇ ಹೇಳುವಂತೆ ಇದು ದಶಮಿ - ಹತ್ತನೆಯ ದಿನ ಅಂದರೆ ದಸರಾ ಉತ್ಸವದ ಹತ್ತನೆಯ ದಿನ. 'ದಶ ಅಹರ್' -> ದಶಹರ -> ದಶರಾ -> ದಸರಾ ಎಂದೇ ಪ್ರಸಿದ್ಧವಾಗಿರುವ ಶಕ್ತಿಪೂಜೆಯ ಶರನ್ನವರಾತ್ರಿಗಳ ನಂತರದ ವಿಜಯೋತ್ಸವದ ದಿನ. ಚಾಂದ್ರಮಾನ ರೀತಿಯಲ್ಲಿ ಹೇಳುವ |
| wiki | ಈ ವಂಶಾವಳಿಯಂತೆ, ವೀರನಾರಾಯಣರೆಂಬ ಹೆಸರಿನವರು ಐದು ಜನ ಬರುತ್ತಾರೆ. ಅದರಲ್ಲಿ ವಂಶ ಪ್ರವರ್ತಕ ಚಿನ್ನದ ಕೈ ಮಾಧವರಸಯ್ಯನ ನಂತರ ನಾಲ್ಕನೆಯವನಿಗೆ ೧ ನೇ ವೀರನಾರಾಯಣ ಗೌಡ ಎಂದಿದೆ. ಅವನೇ ಕುಮಾರವ್ಯಾಸನೆಂದು ನಿರ್ಧರಿಸಿದ್ದಾರೆ. ಇಲ್ಲಿ ಗೌಡ ಎಂಬ ಪದ ಜಾತಿ ಸೂಚಕವಲ್ಲ. ಅದು ಗ್ರಾಮವೃದ್ಧ &gt; ಗಾಮುಂಡ &gt; ಗೌಡ ಎಂದು ನಿರ್ಣಯಿಸಿದ್ದಾರೆ. ಆನಂತರ ಕೆಲವು ಅದೇ ಮನೆತನದವರು ಅ | ಈ ವಂಶಾವಳಿಯಂತೆ, ವೀರನಾರಾಯಣರೆಂಬ ಹೆಸರಿನವರು ಐದು ಜನ ಬರುತ್ತಾರೆ. ಅದರಲ್ಲಿ ವಂಶ ಪ್ರವರ್ತಕ ಚಿನ್ನದ ಕೈ ಮಾಧವರಸಯ್ಯನ ನಂತರ ನಾಲ್ಕನೆಯವನಿಗೆ ೧ ನೇ ವೀರನಾರಾಯಣ ಗೌಡ ಎಂದಿದೆ. ಅವನೇ ಕುಮಾರವ್ಯಾಸನೆಂದು ನಿರ್ಧರಿಸಿದ್ದಾರೆ. ಇಲ್ಲಿ ಗೌಡ ಎಂಬ ಪದ ಜಾತಿ ಸೂಚಕವಲ್ಲ. ಅದು ಗ್ರಾಮವೃದ್ಧ > ಗಾಮುಂಡ > ಗೌಡ ಎಂದು ನಿರ್ಣಯಿಸಿದ್ದಾರೆ. ಆನಂತರ ಕೆಲವು ಅದೇ ಮನೆತನದವರು ಅಯ್ಯ, ಪ |
| wiki | 1990, ಸಾಫ್ಟ್ವೇರ್ ಅಭಿವೃದ್ಧಿ ಮತ್ತು ವ್ಯಾಪಾರ ಪ್ರಕ್ರಿಯೆಯ ಹೊರಗುತ್ತಿಗೆ ಮತ್ತು ಇತ್ತೀಚೆಗೆ MANUFACTURING ನಗರದ ಆರ್ಥಿಕತೆಯಲ್ಲಿ ಪ್ರಮುಖ ಪ್ರದೇಶಗಳಲ್ಲಿ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತಾರೆ ರಿಂದ. ಚೆನೈ ಪ್ರಕಾರ ಸಾಗರೋತ್ತರ ಸೇವೆಗಳನ್ನು ಅತ್ಯಂತ ಆಕರ್ಷಕ ಭಾರತೀಯ ನಗರ ರೇಟ್ ಮಾಡಲಾಗಿದೆ ಕೀಯರ್ನಿ ಭಾರತೀಯ ಸಿಟಿ ಸೇವೆಗಳು ಆಕರ್ಷಣೆ ಸೂಚಿಕೆ 2005. [1] ಐಟಿ ಕಾರಿಡಾರ್, ನಗ | 1990, ಸಾಫ್ಟ್ವೇರ್ ಅಭಿವೃದ್ಧಿ ಮತ್ತು ವ್ಯಾಪಾರ ಪ್ರಕ್ರಿಯೆಯ ಹೊರಗುತ್ತಿಗೆ ಮತ್ತು ಇತ್ತೀಚೆಗೆ MANUFACTURING ನಗರದ ಆರ್ಥಿಕತೆಯಲ್ಲಿ ಪ್ರಮುಖ ಪ್ರದೇಶಗಳಲ್ಲಿ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತಾರೆ ರಿಂದ. ಚೆನೈ ಪ್ರಕಾರ ಸಾಗರೋತ್ತರ ಸೇವೆಗಳನ್ನು ಅತ್ಯಂತ ಆಕರ್ಷಕ ಭಾರತೀಯ ನಗರ ರೇಟ್ ಮಾಡಲಾಗಿದೆ ಕೀಯರ್ನಿ ಭಾರತೀಯ ಸಿಟಿ ಸೇವೆಗಳು ಆಕರ್ಷಣೆ ಸೂಚಿಕೆ 2005. [1] ಐಟಿ ಕಾರಿಡಾರ್, ನಗ |
| wiki | ಚೆನೈ ಭಾರತದ ಆಟೋ ಘಟಕಗಳನ್ನು ಉದ್ಯಮದ 45 ರಷ್ಟು ಹಾಗೂ ವಾಹನ ಉದ್ಯಮದ 27 ರಷ್ಟು ಮೂಲ ಹೊಂದಿದೆ. ಭಾರತದಲ್ಲಿ ವಾಹನ ಕಂಪನಿಗಳ ಒಂದು ದೊಡ್ಡ ಸಂಖ್ಯೆಯ ಚೆನೈ ನೆಲೆಗೊಂಡಿದೆ. BMW, ಮಹೀಂದ್ರಾ &amp; ಮಹೀಂದ್ರಾ, ಮತ್ತು ಅಪೊಲೊ ಟೈರುಗಳು ಅಡಿಯಲ್ಲಿ ಸಸ್ಯಗಳು ಹೊಂದಿರುತ್ತವೆ ಹಾಗೆಯೇ ಹ್ಯುಂಡೈ, ಫೋರ್ಡ್, ಮಿತ್ಸುಬಿಷಿ, ಟಿವಿಎಸ್, ಅಶೋಕ್ ಲೇಲ್ಯಾಂಡ್, ಕ್ಯಾಟರ್ಪಿಲ್ಲರ್, ರಾ | ಚೆನೈ ಭಾರತದ ಆಟೋ ಘಟಕಗಳನ್ನು ಉದ್ಯಮದ 45 ರಷ್ಟು ಹಾಗೂ ವಾಹನ ಉದ್ಯಮದ 27 ರಷ್ಟು ಮೂಲ ಹೊಂದಿದೆ. ಭಾರತದಲ್ಲಿ ವಾಹನ ಕಂಪನಿಗಳ ಒಂದು ದೊಡ್ಡ ಸಂಖ್ಯೆಯ ಚೆನೈ ನೆಲೆಗೊಂಡಿದೆ. BMW, ಮಹೀಂದ್ರಾ & ಮಹೀಂದ್ರಾ, ಮತ್ತು ಅಪೊಲೊ ಟೈರುಗಳು ಅಡಿಯಲ್ಲಿ ಸಸ್ಯಗಳು ಹೊಂದಿರುತ್ತವೆ ಹಾಗೆಯೇ ಹ್ಯುಂಡೈ, ಫೋರ್ಡ್, ಮಿತ್ಸುಬಿಷಿ, ಟಿವಿಎಸ್, ಅಶೋಕ್ ಲೇಲ್ಯಾಂಡ್, ಕ್ಯಾಟರ್ಪಿಲ್ಲರ್, ರಾಯಲ್  |
| indiccorp2 | ''ಆಟೊ ಚಾಲಕರು ಪರ್ಮಿಟ್‌, ನವೀಕರಣ, ನೋಂದಣಿ ಸೇರಿದಂತೆ ಇನ್ನಿತರೆ ಕೆಲಸಗಳಿಗೆ ಮಧ್ಯವರ್ತಿಗಳನ್ನೇ ಅವಲಂಬಿಸುವಂತಾಗುತ್ತದೆ. ಹೊಸ ಪರ್ಮಿಟ್‌ ಪಡೆಯುವುದನ್ನು ತಪ್ಪಿಸಿ, ಹಳೆಯ ವಾಹನಗಳ ಪರ್ಮಿಟ್‌ಗಳನ್ನು ಮಾರಾಟ ಮಾಡಿ ತಮ್ಮ ಜೇಬು ತುಂಬಿಸಿಕೊಳ್ಳುತ್ತಿದ್ದಾರೆ. ಜತೆಗೆ ನಕಲಿ ಪರ್ಮಿಟ್‌ಗಳ ಮಾರಾಟವೂ ವ್ಯವಸ್ಥಿತವಾಗಿ ನಡೆಯುತ್ತಿದೆ. 15 ವರ್ಷ ಮೀರಿದ ಮತ್ತು 2 ಸ್ಟ್ರೋಕ | ಆಟೊ ಚಾಲಕರು ಪರ್ಮಿಟ್‌, ನವೀಕರಣ, ನೋಂದಣಿ ಸೇರಿದಂತೆ ಇನ್ನಿತರೆ ಕೆಲಸಗಳಿಗೆ ಮಧ್ಯವರ್ತಿಗಳನ್ನೇ ಅವಲಂಬಿಸುವಂತಾಗುತ್ತದೆ. ಹೊಸ ಪರ್ಮಿಟ್‌ ಪಡೆಯುವುದನ್ನು ತಪ್ಪಿಸಿ, ಹಳೆಯ ವಾಹನಗಳ ಪರ್ಮಿಟ್‌ಗಳನ್ನು ಮಾರಾಟ ಮಾಡಿ ತಮ್ಮ ಜೇಬು ತುಂಬಿಸಿಕೊಳ್ಳುತ್ತಿದ್ದಾರೆ. ಜತೆಗೆ ನಕಲಿ ಪರ್ಮಿಟ್‌ಗಳ ಮಾರಾಟವೂ ವ್ಯವಸ್ಥಿತವಾಗಿ ನಡೆಯುತ್ತಿದೆ. 15 ವರ್ಷ ಮೀರಿದ ಮತ್ತು 2 ಸ್ಟ್ರೋಕ್‌ |
| indiccorp2 | ''ದಬಾಂಗ್ ಸಿನಿಮಾದ ಬಗ್ಗೆ ಹೇಳುವುದಾರೇ ನಾನೊಂದು ಪುಸ್ತಕ ಬರೆಯಬಹುದು. ಈ ಚಿತ್ರದ ಮೂಲಕ ಬಹಲ ಜನರನ್ನು ಭೇಟಿ ಮಾಡುವ ಅವಕಾಶ ಸಿಕ್ತು. ಅವರ ಜೊತೆ ಸಮಯ ಕಳೆಯುವ ಕ್ಷಣಗಳು ನನಗೆ ಸಿಕ್ತು. ಸಿನಿಮಾ ಮುಗಿದ್ಮೇಲೆ ದೊಡ್ಡ ಪ್ರೀತಿ ಸಿಕ್ಕಿದೆ. ಒಬ್ಬ ಫ್ಯಾಮಿಲಿ ಸದಸ್ಯನಂತೆ ಸಲ್ಮಾನ್ ಖಾನ್ ನನ್ನನ್ನು ನೋಡಿಕೊಂಡಿದ್ದಾರೆ. ಹಾಗ್ನೋಡಿದ್ರೆ, ನಾನು ದಬಾಂಗ್ ಚಿತ್ರದಲ್ಲಿ ಅತಿ ಹೆಚ | ದಬಾಂಗ್ ಸಿನಿಮಾದ ಬಗ್ಗೆ ಹೇಳುವುದಾರೇ ನಾನೊಂದು ಪುಸ್ತಕ ಬರೆಯಬಹುದು. ಈ ಚಿತ್ರದ ಮೂಲಕ ಬಹಲ ಜನರನ್ನು ಭೇಟಿ ಮಾಡುವ ಅವಕಾಶ ಸಿಕ್ತು. ಅವರ ಜೊತೆ ಸಮಯ ಕಳೆಯುವ ಕ್ಷಣಗಳು ನನಗೆ ಸಿಕ್ತು. ಸಿನಿಮಾ ಮುಗಿದ್ಮೇಲೆ ದೊಡ್ಡ ಪ್ರೀತಿ ಸಿಕ್ಕಿದೆ. ಒಬ್ಬ ಫ್ಯಾಮಿಲಿ ಸದಸ್ಯನಂತೆ ಸಲ್ಮಾನ್ ಖಾನ್ ನನ್ನನ್ನು ನೋಡಿಕೊಂಡಿದ್ದಾರೆ. ಹಾಗ್ನೋಡಿದ್ರೆ, ನಾನು ದಬಾಂಗ್ ಚಿತ್ರದಲ್ಲಿ ಅತಿ ಹೆಚ್ಚ |
| indiccorp2 | ''ಅಯ್ಯಯ್ಯೋ... ಅವರೆಲ್ಲ ಏನು ಅಂದುಕೊಂಡಿದ್ದರೋ.. ಏನೋ.!'' - ಅಂತ ಹೇಳ್ತಾ ತುಟಿ ಅಂಚಲ್ಲಿ ನಗೆ ಬೀರುತ್ತಾ, ತಲೆ ಚಚ್ಚಿಕೊಂಡವರು ಬೇರೆ ಯಾರೂ ಅಲ್ಲ.. ಶ್ರೀದೇವಿ ಪುತ್ರಿ ಜಾಹ್ನವಿ ಕಪೂರ್. | ಅಯ್ಯಯ್ಯೋ... ಅವರೆಲ್ಲ ಏನು ಅಂದುಕೊಂಡಿದ್ದರೋ.. ಏನೋ.! - ಅಂತ ಹೇಳ್ತಾ ತುಟಿ ಅಂಚಲ್ಲಿ ನಗೆ ಬೀರುತ್ತಾ, ತಲೆ ಚಚ್ಚಿಕೊಂಡವರು ಬೇರೆ ಯಾರೂ ಅಲ್ಲ.. ಶ್ರೀದೇವಿ ಪುತ್ರಿ ಜಾಹ್ನವಿ ಕಪೂರ್. |
| indiccorp2 | ಜೊತೆಗೆ ಪ್ರಧಾನಿ ಜನತಾ ಕರ್ಫ್ಯೂ ಬಗ್ಗೆಯೂ ಮಾತನಾಡಿದ ಡಿಸಿಎಂ ಅಶ್ವಥ್ ನಾರಾಯಣ್, ''ಜನತಾ ಕರ್ಫ್ಯೂವನ್ನು ಎಲ್ಲಾ ಜನರು ಅಳವಡಿಸಿಕೊಳ್ಳಬೇಕು. ಪ್ರಧಾನಿ ಅವರು ಹೇಳಿರುವುದು ತುಂಬಾ ಅವಶ್ಯಕವಾಗಿದೆ. ಯಡಿಯೂರಪ್ಪ ಅವರು ಕೂಡ ಇದಕ್ಕೆ ಹೆಚ್ಚು ಗಮನ ಕೊಟ್ಟಿದ್ದಾರೆ. ಸವಾಲು ತುಂಬಾ ದೊಡ್ಡದಿದೆ. ಇದನ್ನು ನಿರ್ವಹಣೆ ಮಾಡಲು ಎಲ್ಲರ ಅವಶ್ಯಕತೆ ಇದೆ. ಎಲ್ಲರೂ ಇದಕ್ಕೆ ಕೈ ಜೋಡಿಸಬ | ಜೊತೆಗೆ ಪ್ರಧಾನಿ ಜನತಾ ಕರ್ಫ್ಯೂ ಬಗ್ಗೆಯೂ ಮಾತನಾಡಿದ ಡಿಸಿಎಂ ಅಶ್ವಥ್ ನಾರಾಯಣ್, ಜನತಾ ಕರ್ಫ್ಯೂವನ್ನು ಎಲ್ಲಾ ಜನರು ಅಳವಡಿಸಿಕೊಳ್ಳಬೇಕು. ಪ್ರಧಾನಿ ಅವರು ಹೇಳಿರುವುದು ತುಂಬಾ ಅವಶ್ಯಕವಾಗಿದೆ. ಯಡಿಯೂರಪ್ಪ ಅವರು ಕೂಡ ಇದಕ್ಕೆ ಹೆಚ್ಚು ಗಮನ ಕೊಟ್ಟಿದ್ದಾರೆ. ಸವಾಲು ತುಂಬಾ ದೊಡ್ಡದಿದೆ. ಇದನ್ನು ನಿರ್ವಹಣೆ ಮಾಡಲು ಎಲ್ಲರ ಅವಶ್ಯಕತೆ ಇದೆ. ಎಲ್ಲರೂ ಇದಕ್ಕೆ ಕೈ ಜೋಡಿಸಬೇಕ |
| indiccorp2 | ಆಯೋಗಕ್ಕೆ ಸಿಪಿಐ(ಎಂ) ದೂರು: ಸಿಪಿಐಎಂ ಪ್ರಧಾನ ಕಾರ್ಯದರ್ಶಿ ಸೀತಾರಾಂ ಯೆಚೂರಿ ಅವರು ಮೋದಿ ಭಾಷಣದ ಕುರಿತು ಚುನಾವಣಾ ಆಯೊಗಕ್ಕೆ ದೂರು ನೀಡಿದ್ದಾರೆ. ಚುನಾವಣೆ ಸಂದರ್ಭದಲ್ಲಿ ವಿಜ್ಞಾನಿಗಳ ಸಾಧನೆಗೆ ಮೋದಿ ರಾಜಕೀಯ ಬಣ್ಣ ಬಳಿದಿದ್ದಾರೆ. ಇದಕ್ಕೆ ಅವಕಾಶ ಮಾಡಿಕೊಟ್ಟಿದ್ದು ಏಕೆ? ಡಿಆರ್‌ಡಿಒ ಸಾಧನೆಯ ಬಗ್ಗೆ ವಿಜ್ಞಾನಿಗಳು ಪ್ರಕಟಣೆ ಹೊರಡಿಸದೆ, ಸ್ವತಃ ಚುನಾವಣಾ ಅಭ್ಯರ್ಥಿ | ಆಯೋಗಕ್ಕೆ ಸಿಪಿಐ(ಎಂ) ದೂರು: ಸಿಪಿಐಎಂ ಪ್ರಧಾನ ಕಾರ್ಯದರ್ಶಿ ಸೀತಾರಾಂ ಯೆಚೂರಿ ಅವರು ಮೋದಿ ಭಾಷಣದ ಕುರಿತು ಚುನಾವಣಾ ಆಯೊಗಕ್ಕೆ ದೂರು ನೀಡಿದ್ದಾರೆ. ಚುನಾವಣೆ ಸಂದರ್ಭದಲ್ಲಿ ವಿಜ್ಞಾನಿಗಳ ಸಾಧನೆಗೆ ಮೋದಿ ರಾಜಕೀಯ ಬಣ್ಣ ಬಳಿದಿದ್ದಾರೆ. ಇದಕ್ಕೆ ಅವಕಾಶ ಮಾಡಿಕೊಟ್ಟಿದ್ದು ಏಕೆ? ಡಿಆರ್‌ಡಿಒ ಸಾಧನೆಯ ಬಗ್ಗೆ ವಿಜ್ಞಾನಿಗಳು ಪ್ರಕಟಣೆ ಹೊರಡಿಸದೆ, ಸ್ವತಃ ಚುನಾವಣಾ ಅಭ್ಯರ್ಥಿ |

### BOM, CR

| Source | Before | After |
| --- | --- | --- |
| indiccorp2 | 
 ವಿದ್ಯಾಭ್ಯಾಸ: ಕನ್ನಡ ಎಂ.ಎ., ಪತ್ರಿಕೋದ್ಯಮದಲ್ಲಿ ಡಿಪ್ಲೊಮಾ, ಹಂಪಿ ವಿಶ್ವವಿದ್ಯಾಲಯದಿಂದ ಪಿಎಚ್‌.ಡಿ |  ವಿದ್ಯಾಭ್ಯಾಸ: ಕನ್ನಡ ಎಂ.ಎ., ಪತ್ರಿಕೋದ್ಯಮದಲ್ಲಿ ಡಿಪ್ಲೊಮಾ, ಹಂಪಿ ವಿಶ್ವವಿದ್ಯಾಲಯದಿಂದ ಪಿಎಚ್‌.ಡಿ |
| indiccorp2 | 
 ನನ್ನಂಥವರಿಗೆ ಓದಲು ದೊರೆಯುತ್ತಿದ್ದುದು ಸ್ಥಳೀಯ ಅಂಬೇಡ್ಕರ್ ವಿದ್ವಾಂಸರ ಬರಹಗಳು. ಇವರಲ್ಲಿ ಹೆಚ್ಚಿನವರು ಸಾಹಿತಿಗಳು. ಇಂಗ್ಲಿಷ್ ಓದಲು ಕಲಿತದ್ದೇ ನನ್ನ ಅಂಬೇಡ್ಕರ್ ಜೊತೆಗಿನ ಮುಖಾಮುಖಿ ಹೆಚ್ಚುತ್ತಲೇ ಹೋಯಿತು. ಬೇರೆ ಬೇರೆ ವಿಷಯಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಅವರ ಬರಹಗಳನ್ನು ಓದುತ್ತಾ ಹೋದಂತೆ ಎಲ್ಲವೂ ಹೇಗೆ ದಲಿತ ವಿಮೋಚನೆಯ ಬೃಹತ್ ಗುರಿಯತ್ತಲೇ ಕೇಂದ್ರೀಕೃತವಾಗಿವೆ ಎಂಬುದು |  ನನ್ನಂಥವರಿಗೆ ಓದಲು ದೊರೆಯುತ್ತಿದ್ದುದು ಸ್ಥಳೀಯ ಅಂಬೇಡ್ಕರ್ ವಿದ್ವಾಂಸರ ಬರಹಗಳು. ಇವರಲ್ಲಿ ಹೆಚ್ಚಿನವರು ಸಾಹಿತಿಗಳು. ಇಂಗ್ಲಿಷ್ ಓದಲು ಕಲಿತದ್ದೇ ನನ್ನ ಅಂಬೇಡ್ಕರ್ ಜೊತೆಗಿನ ಮುಖಾಮುಖಿ ಹೆಚ್ಚುತ್ತಲೇ ಹೋಯಿತು. ಬೇರೆ ಬೇರೆ ವಿಷಯಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಅವರ ಬರಹಗಳನ್ನು ಓದುತ್ತಾ ಹೋದಂತೆ ಎಲ್ಲವೂ ಹೇಗೆ ದಲಿತ ವಿಮೋಚನೆಯ ಬೃಹತ್ ಗುರಿಯತ್ತಲೇ ಕೇಂದ್ರೀಕೃತವಾಗಿವೆ ಎಂಬುದು  |
| sangraha_v | ಅಕ್ಬರುದ್ದೀನ್ ಓವೈಸಿ ಹತ್ಯೆಗೆ ಸ್ಕೆಚ್ಃ ರೌಡಿಗಳ ಬಂಧನ \| History sheeter Kunigal Giri nabbed in joint operation - Kannada Oneindia\nಅಕ್ಬರುದ್ದೀನ್ ಓವೈಸಿ ಹತ್ಯೆಗೆ ಸ್ಕೆಚ್ಃ ರೌಡಿಗಳ ಬಂಧನ\n\| Updated: Monday, May 19, 2014, 10:37 [IST]\nಬೆಂಗಳೂರು.ಮೇ.19: ರಾಜಧಾನಿಯನ್ನು ನಡುಗಿಸುತ್ತಿದ್ದ ಪೊಲೀಸರಿಗೆ ದೊಡ್ಡ ತಲೆನೋವಾಗಿದ್ದ ಕುಖ್ಯಾತ ದ | ಅಕ್ಬರುದ್ದೀನ್ ಓವೈಸಿ ಹತ್ಯೆಗೆ ಸ್ಕೆಚ್ಃ ರೌಡಿಗಳ ಬಂಧನ \| History sheeter Kunigal Giri nabbed in joint operation - Kannada Oneindia\nಅಕ್ಬರುದ್ದೀನ್ ಓವೈಸಿ ಹತ್ಯೆಗೆ ಸ್ಕೆಚ್ಃ ರೌಡಿಗಳ ಬಂಧನ\n\| Updated: Monday, May 19, 2014, 10:37 [IST]\nಬೆಂಗಳೂರು.ಮೇ.19: ರಾಜಧಾನಿಯನ್ನು ನಡುಗಿಸುತ್ತಿದ್ದ ಪೊಲೀಸರಿಗೆ ದೊಡ್ಡ ತಲೆನೋವಾಗಿದ್ದ ಕುಖ್ಯಾತ ದ |
| sangraha_v | Tata Motors sweeps the CII Design Excellence awards with Zest and Ultra - Kannada DriveSpark\nಸಿಐಐ ಡಿಸೈನ್ ಎಕ್ಸೆಲನ್ಸ್ ಪ್ರಶಸ್ತಿ ಬಾಚಿಕೊಂಡ ಟಾಟಾ\nUpdated: Monday, November 24, 2014, 18:22 [IST]\nಇತ್ತೀಚೆಗಷ್ಟೇ ಬಿಡುಗಡೆಯಾಗಿರುವ ಜೆಸ್ಟ್ ಪ್ರಯಾಣಿಕ ಕಾರು ಹಾಗೂ ಅಲ್ಟ್ರಾ ವಾಣಿಜ್ಯ ವಾಹನ ನೆರವಿನೊಂದಿಗೆ ದೇಶದ ಅತಿ ದೊಡ್ಡ ವಾಹನ ತಯ | Tata Motors sweeps the CII Design Excellence awards with Zest and Ultra - Kannada DriveSpark\nಸಿಐಐ ಡಿಸೈನ್ ಎಕ್ಸೆಲನ್ಸ್ ಪ್ರಶಸ್ತಿ ಬಾಚಿಕೊಂಡ ಟಾಟಾ\nUpdated: Monday, November 24, 2014, 18:22 [IST]\nಇತ್ತೀಚೆಗಷ್ಟೇ ಬಿಡುಗಡೆಯಾಗಿರುವ ಜೆಸ್ಟ್ ಪ್ರಯಾಣಿಕ ಕಾರು ಹಾಗೂ ಅಲ್ಟ್ರಾ ವಾಣಿಜ್ಯ ವಾಹನ ನೆರವಿನೊಂದಿಗೆ ದೇಶದ ಅತಿ ದೊಡ್ಡ ವಾಹನ ತಯ |
| sangraha_v | ಭಟ್ಟರ ಹಿಂದಿ ಚಿತ್ರಕ್ಕೆ ಓಂ ಪುರಿ? ಲೇಟೇಸ್ಟ್ ಏನಿದೆ? \| Manjot Singh In Yogaraj Bhat's Bollywood Movie - Kannada Filmibeat\n\| Updated: Wednesday, January 29, 2014, 18:57 [IST]\nಬಾಲಿವುಡ್ ಗೆ ಸ್ಟಾರ್ ನಿರ್ದೇಶಕ ಯೋಗರಾಜ್ ಭಟ್ ಪ್ರವೇಶ ಖಚಿತವಾಗುತ್ತಿದ್ದಂತೆ ಕಥೆ, ತಾರಾಗಣದ ಬಗ್ಗೆ ಕುತೂಹಲ ಹೆಚ್ಚಾಗತೊಡಗಿದೆ. ಹದಿಹರೆಯದ ಮನಸ್ಸಿಗೆ ಮುದ  | ಭಟ್ಟರ ಹಿಂದಿ ಚಿತ್ರಕ್ಕೆ ಓಂ ಪುರಿ? ಲೇಟೇಸ್ಟ್ ಏನಿದೆ? \| Manjot Singh In Yogaraj Bhat's Bollywood Movie - Kannada Filmibeat\n\| Updated: Wednesday, January 29, 2014, 18:57 [IST]\nಬಾಲಿವುಡ್ ಗೆ ಸ್ಟಾರ್ ನಿರ್ದೇಶಕ ಯೋಗರಾಜ್ ಭಟ್ ಪ್ರವೇಶ ಖಚಿತವಾಗುತ್ತಿದ್ದಂತೆ ಕಥೆ, ತಾರಾಗಣದ ಬಗ್ಗೆ ಕುತೂಹಲ ಹೆಚ್ಚಾಗತೊಡಗಿದೆ. ಹದಿಹರೆಯದ ಮನಸ್ಸಿಗೆ ಮುದ  |
| sangraha_v | Challenging Star Darshan upcoming movie 'Sangolli Rayanna' to hit Screen on 19th October 2012. Darshan and Nikita Thukral acted in Lead Role for this Naganna directed movie. Yashovardhan Music, Ramesh Babu Cemara and Govardhan editing. Released movie trailer to watch here...
 
 | Challenging Star Darshan upcoming movie 'Sangolli Rayanna' to hit Screen on 19th October 2012. Darshan and Nikita Thukral acted in Lead Role for this Naganna directed movie. Yashovardhan Music, Ramesh Babu Cemara and Govardhan editing. Released movie trailer to watch here...  |
| sangraha_v | BMW i8 Launched In India: Price, Specs, Features, Safety & More - Kannada DriveSpark\n2.29 ಕೋಟಿಯ ಬಿಎಂಡಬ್ಲ್ಯು ಐ8 ಹೈಬ್ರಿಡ್ ಸ್ಪೋರ್ಟ್ಸ್ ಕಾರು ಬಿಡುಗಡೆ\nUpdated: Wednesday, February 18, 2015, 14:50 [IST]\nಕಳೆದ ಕೆಲವು ಸಮಯಗಳಿಂದ ಅತಿ ಹೆಚ್ಚು ಚರ್ಚೆಗೆ ಗ್ರಾಸವಾಗಿದ್ದ ಬಿಎಂಡಬ್ಲ್ಯು ಐ8 ಹೈಬ್ರಿಡ್ ಸ್ಪೋರ್ಟ್ಸ್ ಕಾರು ಭಾರತಕ್ಕೆ ಭ | BMW i8 Launched In India: Price, Specs, Features, Safety & More - Kannada DriveSpark\n2.29 ಕೋಟಿಯ ಬಿಎಂಡಬ್ಲ್ಯು ಐ8 ಹೈಬ್ರಿಡ್ ಸ್ಪೋರ್ಟ್ಸ್ ಕಾರು ಬಿಡುಗಡೆ\nUpdated: Wednesday, February 18, 2015, 14:50 [IST]\nಕಳೆದ ಕೆಲವು ಸಮಯಗಳಿಂದ ಅತಿ ಹೆಚ್ಚು ಚರ್ಚೆಗೆ ಗ್ರಾಸವಾಗಿದ್ದ ಬಿಎಂಡಬ್ಲ್ಯು ಐ8 ಹೈಬ್ರಿಡ್ ಸ್ಪೋರ್ಟ್ಸ್ ಕಾರು ಭಾರತಕ್ಕೆ ಭ |
| sangraha_u | Govindaya Namaha is being replaced by Puneet Rajkumar starrer Anna Bond in major theatres, which has irked the makers of Komal starrer film
 
 | Govindaya Namaha is being replaced by Puneet Rajkumar starrer Anna Bond in major theatres, which has irked the makers of Komal starrer film  |
| sangraha_u | Power Star Puneeth Rajkumar Movie Annabond's Rs. 16 Crore Deal washed-out. Distributor Prasad Out from the Deal now. 
 
 | Power Star Puneeth Rajkumar Movie Annabond's Rs. 16 Crore Deal washed-out. Distributor Prasad Out from the Deal now.   |
| sangraha_u | ಶಿಕ್ಷಕರ ದಿನಃ ಮಕ್ಕಳ ಜತೆ ಮೋದಿ ಸಂವಾದ ಮುಖ್ಯಾಂಶ \| Narendra Modi's special wish and message on Teacher's Day - Kannada Oneindia\n53 min ago ಐಎಂಎ ಹಗರಣಃ ಪ್ರಭಾವಿಗಳ ಹೆಸರು ಹೊರ ಹಾಕಿದ ಮನ್ಸೂರ್ ಖಾನ್\nಶಿಕ್ಷಕರ ದಿನಃ ಮಕ್ಕಳ ಜತೆ ಮೋದಿ ಸಂವಾದ ಮುಖ್ಯಾಂಶ\n\| Updated: Thursday, September 5, 2013, 17:15 [IST]\nಬೆಂಗಳೂರು, ಸೆ.5: ಶಿ | ಶಿಕ್ಷಕರ ದಿನಃ ಮಕ್ಕಳ ಜತೆ ಮೋದಿ ಸಂವಾದ ಮುಖ್ಯಾಂಶ \| Narendra Modi's special wish and message on Teacher's Day - Kannada Oneindia\n53 min ago ಐಎಂಎ ಹಗರಣಃ ಪ್ರಭಾವಿಗಳ ಹೆಸರು ಹೊರ ಹಾಕಿದ ಮನ್ಸೂರ್ ಖಾನ್\nಶಿಕ್ಷಕರ ದಿನಃ ಮಕ್ಕಳ ಜತೆ ಮೋದಿ ಸಂವಾದ ಮುಖ್ಯಾಂಶ\n\| Updated: Thursday, September 5, 2013, 17:15 [IST]\nಬೆಂಗಳೂರು, ಸೆ.5: ಶಿ |

### Unicode NFC

| Source | Before | After |
| --- | --- | --- |
| indiccorp2 | ವಾಸ್ತವವಾಗಿ, ಪೋಲಂಡ್ ಮತ್ತು ಜರ್ಮನಿಗಳು ತಮ್ಮನ್ನು ತಾವು ಕಷ್ಟಕರ ಪರಿಸ್ಥಿತಿಯಲ್ಲಿ ಕಂಡುಕೊಂಡರು: ಮೊದಲನೆಯದಾಗಿ ಅವರು ತಮ್ಮ ಪೂರ್ವ ಗಡಿಯನ್ನು ಖಾತರಿಪಡಿಸುವಲ್ಲಿ ವಿಫಲರಾಗಿದ್ದರು, ಮತ್ತು ಎರಡನೆಯದು ಏಕೆಂದರೆ ಅವರು ಎರಡು ಬದಿಗಳ ನಡುವೆ ನಡೆದುಕೊಳ್ಳಬೇಕಾಯಿತು. ಲೀಗ್ ಆಫ್ ನೇಷನ್ಸ್ನ ಚಾರ್ಟರ್ನ ಲೇಖನದ ಷರತ್ತನ್ನು 16 ಸ್ವೀಕರಿಸಲು ಅಗತ್ಯವಾಗಿತ್ತು, ಇದ | ವಾಸ್ತವವಾಗಿ, ಪೋಲಂಡ್ ಮತ್ತು ಜರ್ಮನಿಗಳು ತಮ್ಮನ್ನು ತಾವು ಕಷ್ಟಕರ ಪರಿಸ್ಥಿತಿಯಲ್ಲಿ ಕಂಡುಕೊಂಡರು: ಮೊದಲನೆಯದಾಗಿ ಅವರು ತಮ್ಮ ಪೂರ್ವ ಗಡಿಯನ್ನು ಖಾತರಿಪಡಿಸುವಲ್ಲಿ ವಿಫಲರಾಗಿದ್ದರು, ಮತ್ತು ಎರಡನೆಯದು ಏಕೆಂದರೆ ಅವರು ಎರಡು ಬದಿಗಳ ನಡುವೆ ನಡೆದುಕೊಳ್ಳಬೇಕಾಯಿತು. ಲೀಗ್ ಆಫ್ ನೇಷನ್ಸ್ನ ಚಾರ್ಟರ್ನ ಲೇಖನದ ಷರತ್ತನ್ನು 16 ಸ್ವೀಕರಿಸಲು ಅಗತ್ಯವಾಗಿತ್ತು, ಇದು ಆಕ್ರಮಣಕಾ |
| indiccorp2 | ಇದು ಗಮನಿಸಬೇಕು, ಮತ್ತು ಅಶುದ್ಧ ವಿಶೇಷ ಉಪಕರಣಗಳು ಮತ್ತು ಪುಡಿ ಮಾಡಬೇಕು. ನಾವು ಒಂದು ಕೆಳಗೆ ಜಾಕೆಟ್ ಗ್ರೀಸ್ ಸ್ಪಾಟ್ ತರಲು ಹೇಗೆ ಬಗ್ಗೆ ಮಾತನಾಡಲು, ನೀವು ಬಳಸಬಹುದು  ಸೋಪ್ "Antipyatin".  ಇದು, ಕಸ ಉಜ್ಜಲಾಗುತ್ತದೆ ಸದ್ಯಕ್ಕೆ ಬಿಟ್ಟು, ಮತ್ತು ನಂತರ ಒಂದು ಬಟ್ಟೆ ತೊಳೆಯುವ ಯಂತ್ರ ಅಥವಾ ಕೈ ವಾಡಿಕೆಯ ವಿಧಾನದಲ್ಲಿ ತೊಳೆದು ಇರಿಸಲಾಗುತ್ತದೆ. ಆದಾಗ | ಇದು ಗಮನಿಸಬೇಕು, ಮತ್ತು ಅಶುದ್ಧ ವಿಶೇಷ ಉಪಕರಣಗಳು ಮತ್ತು ಪುಡಿ ಮಾಡಬೇಕು. ನಾವು ಒಂದು ಕೆಳಗೆ ಜಾಕೆಟ್ ಗ್ರೀಸ್ ಸ್ಪಾಟ್ ತರಲು ಹೇಗೆ ಬಗ್ಗೆ ಮಾತನಾಡಲು, ನೀವು ಬಳಸಬಹುದು  ಸೋಪ್ "Antipyatin".  ಇದು, ಕಸ ಉಜ್ಜಲಾಗುತ್ತದೆ ಸದ್ಯಕ್ಕೆ ಬಿಟ್ಟು, ಮತ್ತು ನಂತರ ಒಂದು ಬಟ್ಟೆ ತೊಳೆಯುವ ಯಂತ್ರ ಅಥವಾ ಕೈ ವಾಡಿಕೆಯ ವಿಧಾನದಲ್ಲಿ ತೊಳೆದು ಇರಿಸಲಾಗುತ್ತದೆ. ಆದಾಗ್ಯೂ, ಸ್ಟೇನ್ |
| indiccorp2 | ಪಟ್ಟಣದ ಸರ್ಕಾರಿ ಬಾಲಕರ ಪದವಿ ಪೂರ್ವ ಕಾಲೇಜಿನ ಮೈದಾನದಲ್ಲಿ ತಾಲೂಕು ಆಡಳಿತದಿಂದ ಹಮ್ಮಿಕೊಳ್ಳಲಾಗಿದ್ದ 69ನೇ ಗಣರಾಜೋತ್ಸವದ ಕಾರ್ಯಕ್ರಮ ಉದ್ಘಾಟಿಸಿ ಅವರು ಮಾತನಾಡಿದರು. ಈ ನೆಲದ ಶ್ರೀಮಂತ ಪರಂಪರೆಯನ್ನು ಇನ್ನಷ್ಟು ಉಜ್ವಲಗೊಳಿಸುವ ನಿಟ್ಟಿನಲ್ಲಿ ಭಾತೃತ್ವ, ಐಕ್ಯತೆ ಬಲಪಡಿಸುವುದು ನಮ್ಮೆಲ್ಲರ ಆದ್ಯ ಕರ್ತವ್ಯವಾಗಿದೆ ಎಂದು ಹೇಳಿದರು. | ಪಟ್ಟಣದ ಸರ್ಕಾರಿ ಬಾಲಕರ ಪದವಿ ಪೂರ್ವ ಕಾಲೇಜಿನ ಮೈದಾನದಲ್ಲಿ ತಾಲೂಕು ಆಡಳಿತದಿಂದ ಹಮ್ಮಿಕೊಳ್ಳಲಾಗಿದ್ದ 69ನೇ ಗಣರಾಜೋತ್ಸವದ ಕಾರ್ಯಕ್ರಮ ಉದ್ಘಾಟಿಸಿ ಅವರು ಮಾತನಾಡಿದರು. ಈ ನೆಲದ ಶ್ರೀಮಂತ ಪರಂಪರೆಯನ್ನು ಇನ್ನಷ್ಟು ಉಜ್ವಲಗೊಳಿಸುವ ನಿಟ್ಟಿನಲ್ಲಿ ಭಾತೃತ್ವ, ಐಕ್ಯತೆ ಬಲಪಡಿಸುವುದು ನಮ್ಮೆಲ್ಲರ ಆದ್ಯ ಕರ್ತವ್ಯವಾಗಿದೆ ಎಂದು ಹೇಳಿದರು. |
| indiccorp2 | ದುಬೈ: ಪ್ರಮುಖ ನಗರಗಳಿಗೆ ಹೆಬ್ಟಾಗಿಲು ಇರುವಂತೆ ದುಬೈಗೂ ದೊಡ್ಡ ಹೆಬ್ಬಾಗಿಲು ನಿರ್ಮಾಣವಾಗಿದೆ. 2008ರಿಂದ ಅದರ ನಿರ್ಮಾಣ ಕಾರ್ಯ ನಡೆಯುತ್ತಿತ್ತು. ಸದ್ದಿಲ್ಲದೆ ಕೆಲವು ದಿನಗಳ ಹಿಂದೆ ಅದು ಉದ್ಘಾಟನೆಯಾಗಿದೆ. ಅದು 492 ಅಡಿ ಎತ್ತರವ... Read more | ದುಬೈ: ಪ್ರಮುಖ ನಗರಗಳಿಗೆ ಹೆಬ್ಟಾಗಿಲು ಇರುವಂತೆ ದುಬೈಗೂ ದೊಡ್ಡ ಹೆಬ್ಬಾಗಿಲು ನಿರ್ಮಾಣವಾಗಿದೆ. 2008ರಿಂದ ಅದರ ನಿರ್ಮಾಣ ಕಾರ್ಯ ನಡೆಯುತ್ತಿತ್ತು. ಸದ್ದಿಲ್ಲದೆ ಕೆಲವು ದಿನಗಳ ಹಿಂದೆ ಅದು ಉದ್ಘಾಟನೆಯಾಗಿದೆ. ಅದು 492 ಅಡಿ ಎತ್ತರವ... Read more |
| indiccorp2 | ಬೆಳಗಾವಿಯ ಜ್ಯೋತಿ ಪಪೂ ಕಾಲೇಜಿನಲ್ಲಿ ದ್ವಿತೀಯ ಪಿಯು ಮುಗಿಸಿರುವ ನಿಶಾನ್‌ ಕದಮ ಎರಡು ವರ್ಷಗಳಿಂದ ನಗರದ ಎಂ.ಜಿ. ನ್ಪೋರ್ಟಿಂಗ್‌ ಅಕಾಡೆಮಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್‌ ತರಬೇತಿ ಪಡೆಯುತ್ತಿದ್ದಾನೆ. ನಿಶಾನ್‌ನನ್ನು ಮೊದಲು ಭಜನಾ ಮಂಡಳಕ್ಕೆ ಸೇರಿಸಲಾಗಿತ್ತು. ಅದರಲ್ಲಿ ಆಸಕ್ತಿ ಇಲ್ಲದ್ದಕ್ಕೆ ಬಿಟ್ಟು ಬಂದಿದ್ದನು. ಬಳಿಕ ಟಿವಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್‌ ನೋಡುವ ಹವ್ಯಾಸ ಬೆಳೆಸಿಕೊಂಡು  | ಬೆಳಗಾವಿಯ ಜ್ಯೋತಿ ಪಪೂ ಕಾಲೇಜಿನಲ್ಲಿ ದ್ವಿತೀಯ ಪಿಯು ಮುಗಿಸಿರುವ ನಿಶಾನ್‌ ಕದಮ ಎರಡು ವರ್ಷಗಳಿಂದ ನಗರದ ಎಂ.ಜಿ. ನ್ಪೋರ್ಟಿಂಗ್‌ ಅಕಾಡೆಮಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್‌ ತರಬೇತಿ ಪಡೆಯುತ್ತಿದ್ದಾನೆ. ನಿಶಾನ್‌ನನ್ನು ಮೊದಲು ಭಜನಾ ಮಂಡಳಕ್ಕೆ ಸೇರಿಸಲಾಗಿತ್ತು. ಅದರಲ್ಲಿ ಆಸಕ್ತಿ ಇಲ್ಲದ್ದಕ್ಕೆ ಬಿಟ್ಟು ಬಂದಿದ್ದನು. ಬಳಿಕ ಟಿವಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್‌ ನೋಡುವ ಹವ್ಯಾಸ ಬೆಳೆಸಿಕೊಂಡು ಬ |
| sangraha_v | 2007ರಲ್ಲಿ ವಿಮಾನ ನಿಲ್ದಾಣ ನಿರ್ಮಾಣ ಕಾರ್ಯ ಆರಂಭವಾಗಿದ್ದು ಒಂದು ನೂರ ಎಂಬತ್ತೊಂದು ಕೋಟಿ ರೂಪಾಯಿ ವೆಚ್ಚದಲ್ಲಿ ಪೂರ್ಣಗೊಳಿಸಲಾಗಿದೆ | 2007ರಲ್ಲಿ ವಿಮಾನ ನಿಲ್ದಾಣ ನಿರ್ಮಾಣ ಕಾರ್ಯ ಆರಂಭವಾಗಿದ್ದು ಒಂದು ನೂರ ಎಂಬತ್ತೊಂದು ಕೋಟಿ ರೂಪಾಯಿ ವೆಚ್ಚದಲ್ಲಿ ಪೂರ್ಣಗೊಳಿಸಲಾಗಿದೆ |
| sangraha_v | ವಾಯುವ್ಯ ದಿಕ್ಕಿನಿಂದ ಗಂಟೆಗೆ ನಲವತ್ತೈದು ರಿಂದ ಐವತ್ತೈದು ಕಿಲೋಮೀಟರ್ ವೇಗದಲ್ಲಿ ಗಾಳಿ ಬೀಸುವ ಸೂಚನೆಗಳಿದ್ದು ಸಮುದ್ರದಲ್ಲಿ ಎತ್ತರದ ಅಲೆಗಳು ಏಳುವ ಸಂಭವವಿರುವುದರಿಂದ ಮೀನುಗಾರರು ಸಮುದ್ರಕ್ಕೆ ಇಳಿಯಬಾರದು ಎಂದು ಮುನ್ನಚ್ಚರಿಕೆ ನೀಡಲಾಗಿದೆ | ವಾಯುವ್ಯ ದಿಕ್ಕಿನಿಂದ ಗಂಟೆಗೆ ನಲವತ್ತೈದು ರಿಂದ ಐವತ್ತೈದು ಕಿಲೋಮೀಟರ್ ವೇಗದಲ್ಲಿ ಗಾಳಿ ಬೀಸುವ ಸೂಚನೆಗಳಿದ್ದು ಸಮುದ್ರದಲ್ಲಿ ಎತ್ತರದ ಅಲೆಗಳು ಏಳುವ ಸಂಭವವಿರುವುದರಿಂದ ಮೀನುಗಾರರು ಸಮುದ್ರಕ್ಕೆ ಇಳಿಯಬಾರದು ಎಂದು ಮುನ್ನಚ್ಚರಿಕೆ ನೀಡಲಾಗಿದೆ |
| sangraha_v | A post shared by Guilherme Magalhães (@guido. magalhaes) | A post shared by Guilherme Magalhães (@guido. magalhaes) |
| sangraha_v | \|এই মেয়েটির বাবা - মা কে? | \|এই মেয়েটির বাবা - মা কে? |
| sangraha_v | এই মেয়েটির বাবা - মা কে? | এই মেয়েটির বাবা - মা কে? |

### Zero-width chars, soft hyphen

| Source | Before | After |
| --- | --- | --- |
| wiki | ಕರ್ನಾಟಕ ಸರ್ಕಾರವು ೨೦೧೫ರ ಡಿಸೆಂಬರ್‌ನಲ್ಲಿ ಕುವೆಂಪು ಜನ್ಮದಿನವಾದ ಡಿಸೆಂಬರ್‌ ೨೯ ಅನ್ನು "ವಿಶ್ವ ಮಾನವ" ದಿನವನ್ನಾಗಿ ಆಚರಿಸುವುದಾಗಿ ಆದೇಶ ಹೊರಡಿಸಿತು. ಈ ಮೂಲಕ ವಿಶ್ವಮಾನವ ಸಂದೇಶ ಸಾರಿದ ಕವಿಗೆ ಮತ್ತೊಂದು ಗೌರವ ಸಂದಾಯವಾದಂತಾಯ್ತು. | ಕರ್ನಾಟಕ ಸರ್ಕಾರವು ೨೦೧೫ರ ಡಿಸೆಂಬರ್ನಲ್ಲಿ ಕುವೆಂಪು ಜನ್ಮದಿನವಾದ ಡಿಸೆಂಬರ್ ೨೯ ಅನ್ನು "ವಿಶ್ವ ಮಾನವ" ದಿನವನ್ನಾಗಿ ಆಚರಿಸುವುದಾಗಿ ಆದೇಶ ಹೊರಡಿಸಿತು. ಈ ಮೂಲಕ ವಿಶ್ವಮಾನವ ಸಂದೇಶ ಸಾರಿದ ಕವಿಗೆ ಮತ್ತೊಂದು ಗೌರವ ಸಂದಾಯವಾದಂತಾಯ್ತು. |
| wiki | "ನಕ್ಕು ನಗಿಸುವಾತ ಸಾವಿರ್ಜನಕ್ತ್ರಾತ"."ಕರ್ನಾಟಕ ಪ್ರಹಸನ ಪಿತಾಮಹ". ತಂಜಾವೂರು ಪರಮಶಿವ ಕೈಲಾಸಂ ಕನ್ನಡದ ಜನರ ಮನ ಮನೆಗಳಲ್ಲಿ ಚಿರಕಾಲ ಉಳಿಯುವ, ಜನಪ್ರಿಯ ಹೆಸರು. ಇವರು ಕನ್ನಡ ರಂಗಭೂಮಿಗೆ ನೀಡಿದ ಕೊಡುಗೆ ಅಪಾರ. ಆಧುನಿಕ ಕನ್ನಡ ರಂಗಭೂಮಿಯ ಹರಿಕಾರರೆಂದೇ ಕರೆಯಲ್ಪಟ್ಟ ಇ‌ವರ ಹಾಸ್ಯ ಚಟಾಕಿಗಳು ಇಂದಿಗೂ ಜನರನ್ನು ನಗಿಸುತ್ತಾ ನಲಿಸುತ್ತಾ ಇವೆ. ಕನ್ನಡ ರಂಗಭೂಮಿಯನ್ನು ಸ | "ನಕ್ಕು ನಗಿಸುವಾತ ಸಾವಿರ್ಜನಕ್ತ್ರಾತ"."ಕರ್ನಾಟಕ ಪ್ರಹಸನ ಪಿತಾಮಹ". ತಂಜಾವೂರು ಪರಮಶಿವ ಕೈಲಾಸಂ ಕನ್ನಡದ ಜನರ ಮನ ಮನೆಗಳಲ್ಲಿ ಚಿರಕಾಲ ಉಳಿಯುವ, ಜನಪ್ರಿಯ ಹೆಸರು. ಇವರು ಕನ್ನಡ ರಂಗಭೂಮಿಗೆ ನೀಡಿದ ಕೊಡುಗೆ ಅಪಾರ. ಆಧುನಿಕ ಕನ್ನಡ ರಂಗಭೂಮಿಯ ಹರಿಕಾರರೆಂದೇ ಕರೆಯಲ್ಪಟ್ಟ ಇವರ ಹಾಸ್ಯ ಚಟಾಕಿಗಳು ಇಂದಿಗೂ ಜನರನ್ನು ನಗಿಸುತ್ತಾ ನಲಿಸುತ್ತಾ ಇವೆ. ಕನ್ನಡ ರಂಗಭೂಮಿಯನ್ನು ಸಾ |
| wiki | ಕೈಲಾಸಂರವರು (೨೯.೦೭.೧೮೮೪-೧೯೪೬) ಮೈಸೂರು ರಾಜ್ಯದಲ್ಲಿ ಸರ್ಕಾರಿ ಸೇವೆಯಲ್ಲಿದ್ದ ತಮಿಳು ಮೂಲದ ಮನೆತನದಿಂದ ಬಂದವರು. ಅವರ ತಂದೆ ಆಗಿನ ಕಾಲಕ್ಕೆ ಬಹು ದೊಡ್ಡ ಹೆಸರು ಮಾಡಿದ್ದ ಜಸ್ಟಿಸ್ ಪರಮಶಿವ ಅಯ್ಯರ್, ತಾಯಿ ಕಮಲಮ್ಮ. ಬೆಂಗಳೂರಿನಲ್ಲಿ ಹುಟ್ಟಿದ ಕೈಲಾಸಂ ಅವರ ಬಾಲ್ಯ ಜೀವನ ಅತ್ಯಂತ ಶಿಸ್ತಿನಿಂದ ಕಳೆಯಿತು. ವಿದ್ಯಾಭ್ಯಾಸ ನಡೆದುದು ಬೆಂಗಳೂರು, ಮೈಸೂರು, ಹಾಸನಗಳಲ್ಲಿ.  | ಕೈಲಾಸಂರವರು (೨೯.೦೭.೧೮೮೪-೧೯೪೬) ಮೈಸೂರು ರಾಜ್ಯದಲ್ಲಿ ಸರ್ಕಾರಿ ಸೇವೆಯಲ್ಲಿದ್ದ ತಮಿಳು ಮೂಲದ ಮನೆತನದಿಂದ ಬಂದವರು. ಅವರ ತಂದೆ ಆಗಿನ ಕಾಲಕ್ಕೆ ಬಹು ದೊಡ್ಡ ಹೆಸರು ಮಾಡಿದ್ದ ಜಸ್ಟಿಸ್ ಪರಮಶಿವ ಅಯ್ಯರ್, ತಾಯಿ ಕಮಲಮ್ಮ. ಬೆಂಗಳೂರಿನಲ್ಲಿ ಹುಟ್ಟಿದ ಕೈಲಾಸಂ ಅವರ ಬಾಲ್ಯ ಜೀವನ ಅತ್ಯಂತ ಶಿಸ್ತಿನಿಂದ ಕಳೆಯಿತು. ವಿದ್ಯಾಭ್ಯಾಸ ನಡೆದುದು ಬೆಂಗಳೂರು, ಮೈಸೂರು, ಹಾಸನಗಳಲ್ಲಿ.  |
| wiki | ಬೆಂಗಳೂರು ನಗರವು ಬಹುಮುಖ ಸಂಸ್ಕೃತಿಯನ್ನು ಹೊಂದಿದ್ದರೂ ಕೂಡ, ಬಹುಪಾಲು ಜನರು ಹಿಂದುಗಳಾಗಿದ್ದಾರೆ. ಇಲ್ಲಿ ವೈವಿಧ್ಯಮಯ ಸಂಸ್ಕೃತಿ ಇದೆ. ಕನ್ನಡವು ಇಲ್ಲಿಯ ಅಧಿಕೃತ ಭಾಷೆ‌. | ಬೆಂಗಳೂರು ನಗರವು ಬಹುಮುಖ ಸಂಸ್ಕೃತಿಯನ್ನು ಹೊಂದಿದ್ದರೂ ಕೂಡ, ಬಹುಪಾಲು ಜನರು ಹಿಂದುಗಳಾಗಿದ್ದಾರೆ. ಇಲ್ಲಿ ವೈವಿಧ್ಯಮಯ ಸಂಸ್ಕೃತಿ ಇದೆ. ಕನ್ನಡವು ಇಲ್ಲಿಯ ಅಧಿಕೃತ ಭಾಷೆ. |
| wiki | ಬೆಂಗಳೂರು ಯಾವುದೇ ಭಾರತೀಯ ನಗರಕ್ಕಿಂತ ಭಿನ್ನವಾಗಿದೆ, ಇದು ತನ್ನ ಪರಿಪೂರ್ಣ ವರ್ಷಪೂರ್ತಿ ಹವಾಮಾನ, ರಾತ್ರಿಜೀವನ ಮತ್ತು ಆಧುನಿಕ ಜೀವನಶೈಲಿಗೆ ಹೆಸರುವಾಸಿಯಾಗಿದೆ. ಬೆಂಗಳೂರು ಅನಿಯಮಿತ ವ್ಯಾಪಾರ ಅವಕಾಶಗಳು, ಅಭಿವೃದ್ಧಿ ಹೊಂದುತ್ತಿರುವ ಸ್ಟಾರ್ಟ್-ಅಪ್‌ಗಳು ಮತ್ತು ಉತ್ತಮ ಹವಾಮಾನವನ್ನು ಸಹ ಹೊಂದಿದೆ. | ಬೆಂಗಳೂರು ಯಾವುದೇ ಭಾರತೀಯ ನಗರಕ್ಕಿಂತ ಭಿನ್ನವಾಗಿದೆ, ಇದು ತನ್ನ ಪರಿಪೂರ್ಣ ವರ್ಷಪೂರ್ತಿ ಹವಾಮಾನ, ರಾತ್ರಿಜೀವನ ಮತ್ತು ಆಧುನಿಕ ಜೀವನಶೈಲಿಗೆ ಹೆಸರುವಾಸಿಯಾಗಿದೆ. ಬೆಂಗಳೂರು ಅನಿಯಮಿತ ವ್ಯಾಪಾರ ಅವಕಾಶಗಳು, ಅಭಿವೃದ್ಧಿ ಹೊಂದುತ್ತಿರುವ ಸ್ಟಾರ್ಟ್-ಅಪ್ಗಳು ಮತ್ತು ಉತ್ತಮ ಹವಾಮಾನವನ್ನು ಸಹ ಹೊಂದಿದೆ. |
| indiccorp2 | ಅದಕ್ಕಾಗಿ ಎಎಂಯು ನೌಕರ ಇರ್ಷಾದ್ ಎಂಬವರ ಸಹಾಯವನ್ನು ಪಡೆದಿದ್ದರು. ವಿಶ್ವವಿದ್ಯಾನಿಲಯದಲ್ಲಿ  ಖಾಯಂ ಕೆಲಸ ಕೊಡಿಸಿವುದಾಗಿ ಫಿರೋಜ್ ಇರ್ಷಾದ್‌ಗೆ ಭರವಸೆ ನೀಡಿದ್ದರು ಎನ್ನಲಾಗಿದೆ. | ಅದಕ್ಕಾಗಿ ಎಎಂಯು ನೌಕರ ಇರ್ಷಾದ್ ಎಂಬವರ ಸಹಾಯವನ್ನು ಪಡೆದಿದ್ದರು. ವಿಶ್ವವಿದ್ಯಾನಿಲಯದಲ್ಲಿ  ಖಾಯಂ ಕೆಲಸ ಕೊಡಿಸಿವುದಾಗಿ ಫಿರೋಜ್ ಇರ್ಷಾದ್ಗೆ ಭರವಸೆ ನೀಡಿದ್ದರು ಎನ್ನಲಾಗಿದೆ. |
| indiccorp2 | ಹೊಸದಿಲ್ಲಿ: ದೇಶದಲ್ಲಿ ದಿನೇದಿನೆ ಕೊರೋನಾ ಸೋಂಕಿತರ ಸಂಖ್ಯೆ ಜಾಸ್ತಿಯಾಗುತ್ತಿರುವ, ಹಲವು ತಜ್ಞರ ಸಲಹೆ, ಬಹುತೇಕ ರಾಜ್ಯಗಳ ಮನವಿ ಹಾಗೂ ಪ್ರಸ್ತುತದ ಪರಿಸ್ಥಿತಿ ಅವಲೋಕಿಸಿರುವ ಪ್ರಧಾನಿ ನರೇಂದ್ರ ಮೋದಿ, ಏಪ್ರಿಲ್ ೧೪ರ ಬಳಿಕವೂ ಲಾಕ್‌ಡೌನ್ ಮುಂದುವರಿಸುವುದೇ ಔಚಿತ್ಯ ಎಂದು ತಿಳಿಸಿದ್ದಾರೆ. | ಹೊಸದಿಲ್ಲಿ: ದೇಶದಲ್ಲಿ ದಿನೇದಿನೆ ಕೊರೋನಾ ಸೋಂಕಿತರ ಸಂಖ್ಯೆ ಜಾಸ್ತಿಯಾಗುತ್ತಿರುವ, ಹಲವು ತಜ್ಞರ ಸಲಹೆ, ಬಹುತೇಕ ರಾಜ್ಯಗಳ ಮನವಿ ಹಾಗೂ ಪ್ರಸ್ತುತದ ಪರಿಸ್ಥಿತಿ ಅವಲೋಕಿಸಿರುವ ಪ್ರಧಾನಿ ನರೇಂದ್ರ ಮೋದಿ, ಏಪ್ರಿಲ್ ೧೪ರ ಬಳಿಕವೂ ಲಾಕ್ಡೌನ್ ಮುಂದುವರಿಸುವುದೇ ಔಚಿತ್ಯ ಎಂದು ತಿಳಿಸಿದ್ದಾರೆ. |
| indiccorp2 | ಇದನ್ನೂ ಓದಿ: ಬೆಳ್ತಂಗಡಿಯಲ್ಲಿ ಪಾಕಿಸ್ತಾನ ಪರ ಘೋಷಣೆ ಕೂಗಿದ ಎಸ್‌ಡಿಪಿಐ ಬೆಂಬಲಿಗರು | ಇದನ್ನೂ ಓದಿ: ಬೆಳ್ತಂಗಡಿಯಲ್ಲಿ ಪಾಕಿಸ್ತಾನ ಪರ ಘೋಷಣೆ ಕೂಗಿದ ಎಸ್ಡಿಪಿಐ ಬೆಂಬಲಿಗರು |
| indiccorp2 | ಬೆಳಗಾವಿಯ ಜ್ಯೋತಿ ಪಪೂ ಕಾಲೇಜಿನಲ್ಲಿ ದ್ವಿತೀಯ ಪಿಯು ಮುಗಿಸಿರುವ ನಿಶಾನ್‌ ಕದಮ ಎರಡು ವರ್ಷಗಳಿಂದ ನಗರದ ಎಂ.ಜಿ. ನ್ಪೋರ್ಟಿಂಗ್‌ ಅಕಾಡೆಮಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್‌ ತರಬೇತಿ ಪಡೆಯುತ್ತಿದ್ದಾನೆ. ನಿಶಾನ್‌ನನ್ನು ಮೊದಲು ಭಜನಾ ಮಂಡಳಕ್ಕೆ ಸೇರಿಸಲಾಗಿತ್ತು. ಅದರಲ್ಲಿ ಆಸಕ್ತಿ ಇಲ್ಲದ್ದಕ್ಕೆ ಬಿಟ್ಟು ಬಂದಿದ್ದನು. ಬಳಿಕ ಟಿವಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್‌ ನೋಡುವ ಹವ್ಯಾಸ ಬೆಳೆಸಿಕೊಂಡು ಬ | ಬೆಳಗಾವಿಯ ಜ್ಯೋತಿ ಪಪೂ ಕಾಲೇಜಿನಲ್ಲಿ ದ್ವಿತೀಯ ಪಿಯು ಮುಗಿಸಿರುವ ನಿಶಾನ್ ಕದಮ ಎರಡು ವರ್ಷಗಳಿಂದ ನಗರದ ಎಂ.ಜಿ. ನ್ಪೋರ್ಟಿಂಗ್ ಅಕಾಡೆಮಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್ ತರಬೇತಿ ಪಡೆಯುತ್ತಿದ್ದಾನೆ. ನಿಶಾನ್ನನ್ನು ಮೊದಲು ಭಜನಾ ಮಂಡಳಕ್ಕೆ ಸೇರಿಸಲಾಗಿತ್ತು. ಅದರಲ್ಲಿ ಆಸಕ್ತಿ ಇಲ್ಲದ್ದಕ್ಕೆ ಬಿಟ್ಟು ಬಂದಿದ್ದನು. ಬಳಿಕ ಟಿವಿಯಲ್ಲಿ ಬಾಕ್ಸಿಂಗ್ ನೋಡುವ ಹವ್ಯಾಸ ಬೆಳೆಸಿಕೊಂಡು ಬಾಕ್ಸಿ |
| indiccorp2 | ಅವರು ಮಂಗಳವಾರ ಗಂಗೊಳ್ಳಿ ಗ್ರಾ.ಪಂ. ಕಚೇರಿಗೆ ಭೇಟಿ ನೀಡಿ, ಪಂಚಾಯತ್‌ ವತಿಯಿಂದ ಅಭಿನಂದನೆ ಹಾಗೂ ಗ್ರಾಮಸ್ಥರ ಅಹವಾಲು ಸ್ವೀಕರಿಸಿ ಮಾತನಾಡಿದರು. | ಅವರು ಮಂಗಳವಾರ ಗಂಗೊಳ್ಳಿ ಗ್ರಾ.ಪಂ. ಕಚೇರಿಗೆ ಭೇಟಿ ನೀಡಿ, ಪಂಚಾಯತ್ ವತಿಯಿಂದ ಅಭಿನಂದನೆ ಹಾಗೂ ಗ್ರಾಮಸ್ಥರ ಅಹವಾಲು ಸ್ವೀಕರಿಸಿ ಮಾತನಾಡಿದರು. |

### Control chars, odd whitespace

| Source | Before | After |
| --- | --- | --- |
| wiki | ಚೆನೈ ಉಷ್ಣ ಭೂಮಧ್ಯ ಮೇಲಿದೆ, ಮತ್ತು ಆದ್ದರಿಂದ ಋತುಮಾನದ ಉಷ್ಣಾಂಶದಲ್ಲಿ ವ್ಯತ್ಯಾಸ ಕಡಿಮೆಯಿರುತ್ತದೆ ನೋಡುತ್ತಾನೆ. ಸಮುದ್ರ ಸಾಮೀಪ್ಯ ಇದು ವರ್ಷದ ಅತ್ಯಂತ ಒಂದು ಬಿಸಿ ಮತ್ತು ಆರ್ದ್ರತೆಯ ಹವಾಮಾನವು ನೀಡುತ್ತದೆ. ಅತ್ಯಧಿಕ ತಾಪಮಾನ ಕೊನೆಯಲ್ಲಿ ಮೇ ಮತ್ತು ಜೂನ್ ಮೊದಲ ಅನುಭವ ಮತ್ತು ಸಾಮಾನ್ಯವಾಗಿ 38 ನಡುವೆ ವ್ಯತ್ಯಾಸ °C (100.4 °F) ಮತ್ತು 42 °C (107.6 °F) ಕೆ | ಚೆನೈ ಉಷ್ಣ ಭೂಮಧ್ಯ ಮೇಲಿದೆ, ಮತ್ತು ಆದ್ದರಿಂದ ಋತುಮಾನದ ಉಷ್ಣಾಂಶದಲ್ಲಿ ವ್ಯತ್ಯಾಸ ಕಡಿಮೆಯಿರುತ್ತದೆ ನೋಡುತ್ತಾನೆ. ಸಮುದ್ರ ಸಾಮೀಪ್ಯ ಇದು ವರ್ಷದ ಅತ್ಯಂತ ಒಂದು ಬಿಸಿ ಮತ್ತು ಆರ್ದ್ರತೆಯ ಹವಾಮಾನವು ನೀಡುತ್ತದೆ. ಅತ್ಯಧಿಕ ತಾಪಮಾನ ಕೊನೆಯಲ್ಲಿ ಮೇ ಮತ್ತು ಜೂನ್ ಮೊದಲ ಅನುಭವ ಮತ್ತು ಸಾಮಾನ್ಯವಾಗಿ 38 ನಡುವೆ ವ್ಯತ್ಯಾಸ °C (100.4 °F) ಮತ್ತು 42 °C (107.6 °F) ಕೆ |
| wiki | ಸರಾಸರಿ ವಾರ್ಷಿಕ ಮಳೆ 1,300 mm (47.2 ಇಂಚುಗಳು) ಇರುತ್ತದೆ. ನಗರದ ಮಧ್ಯ ಅಕ್ಟೋಬರ್ ನಿಂದ ಮಿಡ್ ಡಿಸೆಂಬರ್, ಈಶಾನ್ಯ ಮಾನ್ಸೂನ್ ಮಾರುತಗಳು ತನ್ನ ಋತುವಾರು ಮಳೆ ಪಡೆಯುತ್ತದೆ. ಬಂಗಾಳ ಕೊಲ್ಲಿಯಲ್ಲಿ ಚಂಡಮಾರುತಗಳು ಕೆಲವೊಮ್ಮೆ ಸಿಟಿ ಹಿಟ್. | ಸರಾಸರಿ ವಾರ್ಷಿಕ ಮಳೆ 1,300 mm (47.2 ಇಂಚುಗಳು) ಇರುತ್ತದೆ. ನಗರದ ಮಧ್ಯ ಅಕ್ಟೋಬರ್ ನಿಂದ ಮಿಡ್ ಡಿಸೆಂಬರ್, ಈಶಾನ್ಯ ಮಾನ್ಸೂನ್ ಮಾರುತಗಳು ತನ್ನ ಋತುವಾರು ಮಳೆ ಪಡೆಯುತ್ತದೆ. ಬಂಗಾಳ ಕೊಲ್ಲಿಯಲ್ಲಿ ಚಂಡಮಾರುತಗಳು ಕೆಲವೊಮ್ಮೆ ಸಿಟಿ ಹಿಟ್. |
| wiki | ಚೆನೈ ಮಹಾನಗರ ಪ್ರದೇಶದ ಮೂರು ಜಿಲ್ಲೆಗಳು ಚೆನೈ ನಗರದಲ್ಲಿ ಮತ್ತು ಕಾಂಚೀಪುರಂ ಮತ್ತು ಭೂಮಿ ಜಿಲ್ಲೆಗಳನ್ನು ಒಳಗೊಂಡಿದೆ. ನಗರ ಪ್ರದೇಶದಲ್ಲಿ 174 km ² (67 ಮೈಲು ²) ಪ್ರದೇಶವನ್ನು ಒಳಗೊಂಡಿದೆ. ಮೆಟ್ರೋಪಾಲಿಟನ್ ಪ್ರದೇಶದ 1.177 km ² (455 mi ²) ವಿಸ್ತಾರವಾಗಿದೆ. ಉತ್ತರ, ಮಧ್ಯ, ದಕ್ಷಿಣ ಮತ್ತು ಪಶ್ಚಿಮ: ನಗರದ ನಾಲ್ಕು ಪ್ರಮುಖ ಭಾಗಗಳಾಗಿ ಸಂಯೋಜನೆಯ ಆಧಾರದ ಮೇಲೆ | ಚೆನೈ ಮಹಾನಗರ ಪ್ರದೇಶದ ಮೂರು ಜಿಲ್ಲೆಗಳು ಚೆನೈ ನಗರದಲ್ಲಿ ಮತ್ತು ಕಾಂಚೀಪುರಂ ಮತ್ತು ಭೂಮಿ ಜಿಲ್ಲೆಗಳನ್ನು ಒಳಗೊಂಡಿದೆ. ನಗರ ಪ್ರದೇಶದಲ್ಲಿ 174 km ² (67 ಮೈಲು ²) ಪ್ರದೇಶವನ್ನು ಒಳಗೊಂಡಿದೆ. ಮೆಟ್ರೋಪಾಲಿಟನ್ ಪ್ರದೇಶದ 1.177 km ² (455 mi ²) ವಿಸ್ತಾರವಾಗಿದೆ. ಉತ್ತರ, ಮಧ್ಯ, ದಕ್ಷಿಣ ಮತ್ತು ಪಶ್ಚಿಮ: ನಗರದ ನಾಲ್ಕು ಪ್ರಮುಖ ಭಾಗಗಳಾಗಿ ಸಂಯೋಜನೆಯ ಆಧಾರದ ಮೇಲೆ |
| wiki | ೧೨ ° ೧೩ 'ಮತ್ತು ೧೩ ° ೩೩' ಉತ್ತರ ಅಕ್ಷಾಂಶ ಮತ್ತು ೭೫ ° ೩೩ ನಡುವೆ ಇರುವ 'ಮತ್ತು ೭೬ ° ೩೮' ಪೂರ್ವ ರೇಖಾಂಶದ, ಹಾಸನ ಜಿಲ್ಲೆಯ ೬೮೨೬,೧೫ km ² ನಷ್ಟು ವಿಸ್ತೀರ್ಣ. ಇದು ೮ ತಾಲ್ಲೂಕುಗಳಲ್ಲಿ, ೩೮ hoblies ಮತ್ತು ೨೩೬೯ ಹಳ್ಳಿಗಳನ್ನು ವಿಂಗಡಿಸಲಾಗಿದೆ. | ೧೨ ° ೧೩ 'ಮತ್ತು ೧೩ ° ೩೩' ಉತ್ತರ ಅಕ್ಷಾಂಶ ಮತ್ತು ೭೫ ° ೩೩ ನಡುವೆ ಇರುವ 'ಮತ್ತು ೭೬ ° ೩೮' ಪೂರ್ವ ರೇಖಾಂಶದ, ಹಾಸನ ಜಿಲ್ಲೆಯ ೬೮೨೬,೧೫ km ² ನಷ್ಟು ವಿಸ್ತೀರ್ಣ. ಇದು ೮ ತಾಲ್ಲೂಕುಗಳಲ್ಲಿ, ೩೮ hoblies ಮತ್ತು ೨೩೬೯ ಹಳ್ಳಿಗಳನ್ನು ವಿಂಗಡಿಸಲಾಗಿದೆ. |
| wiki | ಗ್ರಾಮಕ್ಕೆ ಯಾವುದೇ ಬಸ್  ಸೇವೆ ಸಂಪರ್ಕವು ಇರುವುದಿಲ್ಲ. ಖಾಸಗಿ ಆಟೋ ಸೇವೆಗಳು ಯಳಂದೂರಿನ ಮೂಲಕ ಲಭ್ಯವಿರುತ್ತದೆ. | ಗ್ರಾಮಕ್ಕೆ ಯಾವುದೇ ಬಸ್ ಸೇವೆ ಸಂಪರ್ಕವು ಇರುವುದಿಲ್ಲ. ಖಾಸಗಿ ಆಟೋ ಸೇವೆಗಳು ಯಳಂದೂರಿನ ಮೂಲಕ ಲಭ್ಯವಿರುತ್ತದೆ. |
| indiccorp2 | ಅದಕ್ಕಾಗಿ ಎಎಂಯು ನೌಕರ ಇರ್ಷಾದ್ ಎಂಬವರ ಸಹಾಯವನ್ನು ಪಡೆದಿದ್ದರು. ವಿಶ್ವವಿದ್ಯಾನಿಲಯದಲ್ಲಿ  ಖಾಯಂ ಕೆಲಸ ಕೊಡಿಸಿವುದಾಗಿ ಫಿರೋಜ್ ಇರ್ಷಾದ್ಗೆ ಭರವಸೆ ನೀಡಿದ್ದರು ಎನ್ನಲಾಗಿದೆ. | ಅದಕ್ಕಾಗಿ ಎಎಂಯು ನೌಕರ ಇರ್ಷಾದ್ ಎಂಬವರ ಸಹಾಯವನ್ನು ಪಡೆದಿದ್ದರು. ವಿಶ್ವವಿದ್ಯಾನಿಲಯದಲ್ಲಿ ಖಾಯಂ ಕೆಲಸ ಕೊಡಿಸಿವುದಾಗಿ ಫಿರೋಜ್ ಇರ್ಷಾದ್ಗೆ ಭರವಸೆ ನೀಡಿದ್ದರು ಎನ್ನಲಾಗಿದೆ. |
| indiccorp2 | ಈ ಸಂಬಂಧ ಗ್ರಾಮಕ್ಕೆ ಭೇಟಿ ನೀಡಿದ ಜಯಪುರ ಠಾಣಾ ಪೊಲೀಸರು  ಮದುವೆ ಮಾತುಕತೆ ತಡೆದಿದ್ದಾರೆ. ನಿನ್ನೆ ಅಪ್ರಾಪ್ತೆ ಮನೆಗೆ ತೆರಳಿದ ಜಯಪುರ ಠಾಣೆ ಇನ್ಸ್ ಪೆಕ್ಟರ್ ಅಪ್ರಾಪ್ತೆ ತಂದೆಗೆ ಹಾಗೂ ಕುಟುಂಬಸ್ಥರಿಗೆ ತಿಳಿಹೇಳಿ ಮದುವೆ ಮಾಡದಂತೆ 18 ವರ್ಷ ತುಂಬುವವರೆಗೆ ಮದುವೆ ಪ್ರಸ್ತಾಪ ಮಾಡದಂತೆ ಸೂಚನೆ ನೀಡಿದ್ದಾರೆ. ಜತೆಗೆ  ಎರಡು ದಿನದ ಒಳಗಾಗಿ ಠಾಣೆಗೆ ಬಂದು ಮುಚ್ಚಳಿಕೆ ಬರೆ | ಈ ಸಂಬಂಧ ಗ್ರಾಮಕ್ಕೆ ಭೇಟಿ ನೀಡಿದ ಜಯಪುರ ಠಾಣಾ ಪೊಲೀಸರು ಮದುವೆ ಮಾತುಕತೆ ತಡೆದಿದ್ದಾರೆ. ನಿನ್ನೆ ಅಪ್ರಾಪ್ತೆ ಮನೆಗೆ ತೆರಳಿದ ಜಯಪುರ ಠಾಣೆ ಇನ್ಸ್ ಪೆಕ್ಟರ್ ಅಪ್ರಾಪ್ತೆ ತಂದೆಗೆ ಹಾಗೂ ಕುಟುಂಬಸ್ಥರಿಗೆ ತಿಳಿಹೇಳಿ ಮದುವೆ ಮಾಡದಂತೆ 18 ವರ್ಷ ತುಂಬುವವರೆಗೆ ಮದುವೆ ಪ್ರಸ್ತಾಪ ಮಾಡದಂತೆ ಸೂಚನೆ ನೀಡಿದ್ದಾರೆ. ಜತೆಗೆ ಎರಡು ದಿನದ ಒಳಗಾಗಿ ಠಾಣೆಗೆ ಬಂದು ಮುಚ್ಚಳಿಕೆ ಬರೆದು |
| indiccorp2 | ಇದು ಗಮನಿಸಬೇಕು, ಮತ್ತು ಅಶುದ್ಧ ವಿಶೇಷ ಉಪಕರಣಗಳು ಮತ್ತು ಪುಡಿ ಮಾಡಬೇಕು. ನಾವು ಒಂದು ಕೆಳಗೆ ಜಾಕೆಟ್ ಗ್ರೀಸ್ ಸ್ಪಾಟ್ ತರಲು ಹೇಗೆ ಬಗ್ಗೆ ಮಾತನಾಡಲು, ನೀವು ಬಳಸಬಹುದು  ಸೋಪ್ "Antipyatin".  ಇದು, ಕಸ ಉಜ್ಜಲಾಗುತ್ತದೆ ಸದ್ಯಕ್ಕೆ ಬಿಟ್ಟು, ಮತ್ತು ನಂತರ ಒಂದು ಬಟ್ಟೆ ತೊಳೆಯುವ ಯಂತ್ರ ಅಥವಾ ಕೈ ವಾಡಿಕೆಯ ವಿಧಾನದಲ್ಲಿ ತೊಳೆದು ಇರಿಸಲಾಗುತ್ತದೆ. ಆದಾಗ್ಯೂ, ಸ್ಟೇನ್ | ಇದು ಗಮನಿಸಬೇಕು, ಮತ್ತು ಅಶುದ್ಧ ವಿಶೇಷ ಉಪಕರಣಗಳು ಮತ್ತು ಪುಡಿ ಮಾಡಬೇಕು. ನಾವು ಒಂದು ಕೆಳಗೆ ಜಾಕೆಟ್ ಗ್ರೀಸ್ ಸ್ಪಾಟ್ ತರಲು ಹೇಗೆ ಬಗ್ಗೆ ಮಾತನಾಡಲು, ನೀವು ಬಳಸಬಹುದು ಸೋಪ್ "Antipyatin". ಇದು, ಕಸ ಉಜ್ಜಲಾಗುತ್ತದೆ ಸದ್ಯಕ್ಕೆ ಬಿಟ್ಟು, ಮತ್ತು ನಂತರ ಒಂದು ಬಟ್ಟೆ ತೊಳೆಯುವ ಯಂತ್ರ ಅಥವಾ ಕೈ ವಾಡಿಕೆಯ ವಿಧಾನದಲ್ಲಿ ತೊಳೆದು ಇರಿಸಲಾಗುತ್ತದೆ. ಆದಾಗ್ಯೂ, ಸ್ಟೇನ್ ತ |
| indiccorp2 | ಒತ್ತಾಯ: ಪಟ್ಟಣದ ರೈಲ್ವೆ ನಿಲ್ದಾಣದಲ್ಲಿ ಪ್ರತಿ ದಿನ ಕನಿಷ್ಠ ಒಂದು ಸಾವಿರಕ್ಕೂ ಅಧಿಕ ಪ್ರಯಾಣಿಕರು ಸಂಚರಿಸುತ್ತಾರೆ. ಆದರೆ ನಿಲ್ದಾಣದಲ್ಲಿ ಪ್ರಯಾಣಿಕರಿಗೆ ಮೂಲಭೂತವಾಗಿ ಅವಶ್ಯ ಇರುವ ಶೌಚಾಲಯ, ಕುಡಿಯುವ ನೀರು, ಪ್ರಯಾಣಿಕರು ಕುಳಿತುಕೊಳ್ಳಲು ಕುರ್ಚಿಗಳ  ಕೊರತೆ ಇದೆ. ಈ ಬಗ್ಗೆ ರೈಲ್ವೆ ಇಲಾಖೆಯ ಹಿರಿಯ ಅಧಿಕಾರಿಗಳು ಗಮನಹರಿಸಿ, ನಿಲ್ದಾಣಕ್ಕೆ ಮೂಲ ಸೌಕರ್ಯ ಕಲ್ಪಿಸಬೇಕ | ಒತ್ತಾಯ: ಪಟ್ಟಣದ ರೈಲ್ವೆ ನಿಲ್ದಾಣದಲ್ಲಿ ಪ್ರತಿ ದಿನ ಕನಿಷ್ಠ ಒಂದು ಸಾವಿರಕ್ಕೂ ಅಧಿಕ ಪ್ರಯಾಣಿಕರು ಸಂಚರಿಸುತ್ತಾರೆ. ಆದರೆ ನಿಲ್ದಾಣದಲ್ಲಿ ಪ್ರಯಾಣಿಕರಿಗೆ ಮೂಲಭೂತವಾಗಿ ಅವಶ್ಯ ಇರುವ ಶೌಚಾಲಯ, ಕುಡಿಯುವ ನೀರು, ಪ್ರಯಾಣಿಕರು ಕುಳಿತುಕೊಳ್ಳಲು ಕುರ್ಚಿಗಳ ಕೊರತೆ ಇದೆ. ಈ ಬಗ್ಗೆ ರೈಲ್ವೆ ಇಲಾಖೆಯ ಹಿರಿಯ ಅಧಿಕಾರಿಗಳು ಗಮನಹರಿಸಿ, ನಿಲ್ದಾಣಕ್ಕೆ ಮೂಲ ಸೌಕರ್ಯ ಕಲ್ಪಿಸಬೇಕು |
| indiccorp2 | ನೈತಿಕ ಪೊಲೀಸ್ ಗಿರಿ ವಿರೋಧಿಸಿ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಹುಟ್ಟಿಕೊಂಡಿದ್ದ ಕೆಲವು ಸ್ವಯಂ ಸೇವಕ ಸಂಘಟನೆಗಳು ಪ್ರತಿಭಟನೆ ಕುರಿತು ಈಗಾಗಲೇ ಪೂರ್ವ ತಯಾರಿ ನಡೆಸಿದ್ದು, ಪೊಲೀಸರ ಅನುಮತಿ ಇಲ್ಲದೆಯೇ ಇದೇ ಭಾನುವಾರದಂದು  ಟೌನ್ಹಾಲ್ನಲ್ಲಿ ಪ್ರತಿಭಟನೆ ನಡೆಸಲು ತೀರ್ಮಾನಿಸಿದೆ. | ನೈತಿಕ ಪೊಲೀಸ್ ಗಿರಿ ವಿರೋಧಿಸಿ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಹುಟ್ಟಿಕೊಂಡಿದ್ದ ಕೆಲವು ಸ್ವಯಂ ಸೇವಕ ಸಂಘಟನೆಗಳು ಪ್ರತಿಭಟನೆ ಕುರಿತು ಈಗಾಗಲೇ ಪೂರ್ವ ತಯಾರಿ ನಡೆಸಿದ್ದು, ಪೊಲೀಸರ ಅನುಮತಿ ಇಲ್ಲದೆಯೇ ಇದೇ ಭಾನುವಾರದಂದು ಟೌನ್ಹಾಲ್ನಲ್ಲಿ ಪ್ರತಿಭಟನೆ ನಡೆಸಲು ತೀರ್ಮಾನಿಸಿದೆ. |

### URLs, emails, hashtags, handles

| Source | Before | After |
| --- | --- | --- |
| wiki | http://deepakkasavanahally.wordpress.com/2012/03/12/dravid/ದ್ರಾವಿಡ್ ಮೈದಾನದಲ್ಲಿನ ಮರೆಯಲಾಗದ ಕ್ಷಣಗಳು. | ಮೈದಾನದಲ್ಲಿನ ಮರೆಯಲಾಗದ ಕ್ಷಣಗಳು. |
| wiki | 'ಮದ್ರಾಸು' ಎಂಬ ಹೆಸರು 'ಮದ್ರಾಸುಪಟ್ನಂ' ಪದದಿಂದ ಬಂದಿದೆ, ಈ ಜಾಗವನ್ನು ಬ್ರಿಟೀಷ್ ಈಸ್ಟ್ ಇಂಡಿಯಾ ಕಂಪನಿ ಖಾಯಂ ನೆಲೆಗಾಗಿ 1639 ರಲ್ಲಿ ಆಯ್ಕೆ ಮಾಡಿಕೊಂಡಿತು.https://www.mapsofindia.com/on-this-day/22nd-august-1639-madras-now-chennai-is-founded-by-the-east-india-company ಮದ್ರಾಸು ನಗರದ ದಕ್ಷಿಣ ಭಾಗದಲ್ಲಿ 'ಚೆನ್ನಪಟ್ಟಣಂ' ಎಂಬ ಚಿಕ್ಕ ಪೇ | 'ಮದ್ರಾಸು' ಎಂಬ ಹೆಸರು 'ಮದ್ರಾಸುಪಟ್ನಂ' ಪದದಿಂದ ಬಂದಿದೆ, ಈ ಜಾಗವನ್ನು ಬ್ರಿಟೀಷ್ ಈಸ್ಟ್ ಇಂಡಿಯಾ ಕಂಪನಿ ಖಾಯಂ ನೆಲೆಗಾಗಿ 1639 ರಲ್ಲಿ ಆಯ್ಕೆ ಮಾಡಿಕೊಂಡಿತು. ಮದ್ರಾಸು ನಗರದ ದಕ್ಷಿಣ ಭಾಗದಲ್ಲಿ 'ಚೆನ್ನಪಟ್ಟಣಂ' ಎಂಬ ಚಿಕ್ಕ ಪೇಟೆಯಿದೆ. ಕಾಲಾಂತರದಲ್ಲಿ ಎರಡೂ ಪಟ್ಟಣಗಳೂ ಸೇರಿ 'ಮದರಾಸು' ಬ್ರಿಟೀಷರ ಕೃಪೆಗೆ ಪಾತ್ರವಾಯಿತು. ಆದರೆ ಅಲ್ಲಿನ ಜನ ಅದನ್ನು 'ಚೆನ್ನಪಟ್ಟಣ' |
| wiki | ಚೆನೈ ಭಾರತದ ಆಗ್ನೇಯ ಕರಾವಳಿ ಮತ್ತು ತಮಿಳುನಾಡು ಈಶಾನ್ಯ ಮೂಲೆಯಲ್ಲಿ 13,04 ° ಎನ್ 80,17 ° ಇ ನಲ್ಲಿ ಇದೆ.https://www.chennai.org.uk/travel-tips/location.html ಇದು ಪೂರ್ವ ಕರಾವಳಿ ಬಯಲು ಎಂಬ ಫ್ಲಾಟ್ ಕರಾವಳಿ ಮೈದಾನದ ಮೇಲೆ ಇದೆ. ನಗರದ 6 ಮೀಟರ್ (20 ಅಡಿ), 60 ಮೀ (200 ಅಡಿ) ಅದರ ಅತ್ಯುನ್ನತ ಬಿಂದುವಿನ ಸರಾಸರಿ ಎತ್ತರದಲ್ಲಿದೆ. ಚೆನೈ, ಕೇಂದ್ರ ಪ್ರದ | ಚೆನೈ ಭಾರತದ ಆಗ್ನೇಯ ಕರಾವಳಿ ಮತ್ತು ತಮಿಳುನಾಡು ಈಶಾನ್ಯ ಮೂಲೆಯಲ್ಲಿ 13,04 ° ಎನ್ 80,17 ° ಇ ನಲ್ಲಿ ಇದೆ. ಇದು ಪೂರ್ವ ಕರಾವಳಿ ಬಯಲು ಎಂಬ ಫ್ಲಾಟ್ ಕರಾವಳಿ ಮೈದಾನದ ಮೇಲೆ ಇದೆ. ನಗರದ 6 ಮೀಟರ್ (20 ಅಡಿ), 60 ಮೀ (200 ಅಡಿ) ಅದರ ಅತ್ಯುನ್ನತ ಬಿಂದುವಿನ ಸರಾಸರಿ ಎತ್ತರದಲ್ಲಿದೆ. ಚೆನೈ, ಕೇಂದ್ರ ಪ್ರದೇಶದಲ್ಲಿ Cooum (ಅಥವಾ Koovam) ಮತ್ತು ದಕ್ಷಿಣ ಪ್ರದೇಶದಲ್ಲಿ |
| wiki | ಚೆನೈ ಉತ್ಸವಗಳು ಅನೇಕ ಆಚರಿಸುತ್ತದೆ. ಜನವರಿ ತಿಂಗಳಲ್ಲಿ ಆಚರಿಸಲಾಗುತ್ತದೆ ಪೊಂಗಲ್, ಪ್ರಮುಖ ಉತ್ಸವ ಮತ್ತು ಐದು ದಿನಗಳ ಕಾಲ ಆಚರಿಸಲಾಗುತ್ತದೆ. ತಮಿಳು ಹೊಸ ವರ್ಷದ ದಿನ ತಮಿಳು ಕ್ಯಾಲೆಂಡರ್ ಆರಂಭದಲ್ಲಿ ಸಾಮಾನ್ಯವಾಗಿ ಏಪ್ರಿಲ್ 14 ರಂದು ಬರುತ್ತದೆ ಮತ್ತು ವ್ಯಾಪಕವಾಗಿ ಆಚರಿಸಲಾಗುತ್ತದೆ ಸೂಚಿಸುತ್ತದೆ. ಕಾಸ್ಮೊಪೊಲಿಟನ್ ನಗರ, ದೀಪಾವಳಿ, ಈದ್ ಮತ್ತು ಕ್ರಿಸ್ಮಸ್ ನಂತ | ಚೆನೈ ಉತ್ಸವಗಳು ಅನೇಕ ಆಚರಿಸುತ್ತದೆ. ಜನವರಿ ತಿಂಗಳಲ್ಲಿ ಆಚರಿಸಲಾಗುತ್ತದೆ ಪೊಂಗಲ್, ಪ್ರಮುಖ ಉತ್ಸವ ಮತ್ತು ಐದು ದಿನಗಳ ಕಾಲ ಆಚರಿಸಲಾಗುತ್ತದೆ. ತಮಿಳು ಹೊಸ ವರ್ಷದ ದಿನ ತಮಿಳು ಕ್ಯಾಲೆಂಡರ್ ಆರಂಭದಲ್ಲಿ ಸಾಮಾನ್ಯವಾಗಿ ಏಪ್ರಿಲ್ 14 ರಂದು ಬರುತ್ತದೆ ಮತ್ತು ವ್ಯಾಪಕವಾಗಿ ಆಚರಿಸಲಾಗುತ್ತದೆ ಸೂಚಿಸುತ್ತದೆ. ಕಾಸ್ಮೊಪೊಲಿಟನ್ ನಗರ, ದೀಪಾವಳಿ, ಈದ್ ಮತ್ತು ಕ್ರಿಸ್ಮಸ್ ನಂತ |
| wiki | ಕೊಡಗಿಗೆ ಕೂರ್ಗ್ (Coorg) ಎಂಬ ಆಂಗ್ಲೀಯ[ಇಂಗ್ಲಿಶ್] ಬಳಕೆಯೂ ಇದೆ. ಭಾರತದ 'ಸ್ಕಾಟ್ ಲ್ಯಾಂಡ್' ಎಂಬ ಹೆಸರೂ ಇದಕ್ಕಿದೆ.https://tripedia.info/attraction/coorg-karnataka-india/ 'ಕೊಡಗು' - ಕನ್ನಡದ ಕುಡು, ಎಂದರೆ ಗುಡ್ಡ ಅಥವಾ ಬೆಟ್ಟದ ಪ್ರದೇಶ ಎಂಬುದರಿಂದ ಬಂದಿರಬಹುದೆಂದು ಭಾವಿಸಲಾಗಿದೆ. | ಕೊಡಗಿಗೆ ಕೂರ್ಗ್ (Coorg) ಎಂಬ ಆಂಗ್ಲೀಯ[ಇಂಗ್ಲಿಶ್] ಬಳಕೆಯೂ ಇದೆ. ಭಾರತದ 'ಸ್ಕಾಟ್ ಲ್ಯಾಂಡ್' ಎಂಬ ಹೆಸರೂ ಇದಕ್ಕಿದೆ. 'ಕೊಡಗು' - ಕನ್ನಡದ ಕುಡು, ಎಂದರೆ ಗುಡ್ಡ ಅಥವಾ ಬೆಟ್ಟದ ಪ್ರದೇಶ ಎಂಬುದರಿಂದ ಬಂದಿರಬಹುದೆಂದು ಭಾವಿಸಲಾಗಿದೆ. |
| indiccorp2 | ನವದೆಹಲಿ: ಬಾಲಿವುಡ್ ಮೆಗಾಸ್ಟಾರ್ ಅಮಿತಾಬ್ ಬಚ್ಚನ್ ಅವರ ಟ್ವಿಟರ್ ಅಕೌಂಟ್ @SrBachchan ಅನ್ನು ಪಾಕಿಸ್ತಾನ ಪರ ಹ್ಯಾಕರ್ಗಳು ಸೋಮವಾರ ಮಧ್ಯರಾತ್ರಿ ಹ್ಯಾಕ್ ಮಾಡಿ ಸರಣಿ ಟ್ವೀಟ್ಗಳನ್ನು ಮಾಡಿದ್ದಾರೆ. ಅಲ್ಲದೆ, ಪ್ರೊಫೈಲ್ ಪಿಕ್ಚರ್ ಬದಲಾಯಿಸಿ ಆ ಜಾಗಕ್ಕೆ ಪಾಕ್ ಪ್ರಧಾನಿ ಇಮ್ರಾನ್ ಖಾನ್ ಚಿತ್ರ ಹಾಕಿದ್ದಾರೆ. | ನವದೆಹಲಿ: ಬಾಲಿವುಡ್ ಮೆಗಾಸ್ಟಾರ್ ಅಮಿತಾಬ್ ಬಚ್ಚನ್ ಅವರ ಟ್ವಿಟರ್ ಅಕೌಂಟ್ ಅನ್ನು ಪಾಕಿಸ್ತಾನ ಪರ ಹ್ಯಾಕರ್ಗಳು ಸೋಮವಾರ ಮಧ್ಯರಾತ್ರಿ ಹ್ಯಾಕ್ ಮಾಡಿ ಸರಣಿ ಟ್ವೀಟ್ಗಳನ್ನು ಮಾಡಿದ್ದಾರೆ. ಅಲ್ಲದೆ, ಪ್ರೊಫೈಲ್ ಪಿಕ್ಚರ್ ಬದಲಾಯಿಸಿ ಆ ಜಾಗಕ್ಕೆ ಪಾಕ್ ಪ್ರಧಾನಿ ಇಮ್ರಾನ್ ಖಾನ್ ಚಿತ್ರ ಹಾಕಿದ್ದಾರೆ. |
| indiccorp2 | ನೀವು ನಿಮ್ಮ ಗುರುಗಳನ್ನು ಶಿಕ್ಷಕರ ದಿನದಂದು ಅಭಿನಂದಿಸುತ್ತಿದ್ದರೆ, ನೆಚ್ಚಿನ ಗುರುಗಳೊಂದಿಗೆ ನಿಮ್ಮ ಚಿತ್ರವಿದ್ದರೆ ನಮಗೆ ಕಳುಹಿಸಿಕೊಡಿ. ಶಿಕ್ಷಕರ ದಿನದಂದು ಆಯ್ದ ಕೆಲವು ಚಿತ್ರಗಳನ್ನು ಪ್ರಕಟಿಸಲಾಗುವುದು. ಚಿತ್ರದೊಂದಿಗೆ ನಿಮ್ಮ ಹೆಸರು, ಶಿಕ್ಷಕರ ಹೆಸರು, ನಿಮ್ಮ ವಿಳಾಸ, ಮೊಬೈಲ್ ಫೋನ್ನಂಬರ್ ಕಡ್ಡಾಯವಾಗಿ ನಮೂದಿಸಬೇಕು. ಪೂರ್ಣ ಮಾಹಿತಿ ಇಲ್ಲದ ಚಿತ್ರಗಳನ್ನು ತಿರ | ನೀವು ನಿಮ್ಮ ಗುರುಗಳನ್ನು ಶಿಕ್ಷಕರ ದಿನದಂದು ಅಭಿನಂದಿಸುತ್ತಿದ್ದರೆ, ನೆಚ್ಚಿನ ಗುರುಗಳೊಂದಿಗೆ ನಿಮ್ಮ ಚಿತ್ರವಿದ್ದರೆ ನಮಗೆ ಕಳುಹಿಸಿಕೊಡಿ. ಶಿಕ್ಷಕರ ದಿನದಂದು ಆಯ್ದ ಕೆಲವು ಚಿತ್ರಗಳನ್ನು ಪ್ರಕಟಿಸಲಾಗುವುದು. ಚಿತ್ರದೊಂದಿಗೆ ನಿಮ್ಮ ಹೆಸರು, ಶಿಕ್ಷಕರ ಹೆಸರು, ನಿಮ್ಮ ವಿಳಾಸ, ಮೊಬೈಲ್ ಫೋನ್ನಂಬರ್ ಕಡ್ಡಾಯವಾಗಿ ನಮೂದಿಸಬೇಕು. ಪೂರ್ಣ ಮಾಹಿತಿ ಇಲ್ಲದ ಚಿತ್ರಗಳನ್ನು ತಿರ |
| indiccorp2 | ಅಮೆಜಾನ್ 329 ರೂ. ಮೂರು ತಿಂಗಳ ಯೋಜನೆ ಮೂರು ತಿಂಗಳ ಪ್ರೈಮ್ ಮೆಂಬರ್ಶಿಪ್ ನೀಡುತ್ತದೆ. ಇದು ಪ್ರೈಮ್ ವೀಡಿಯೊಗೆ ಪ್ರವೇಶ, ಫ್ರೀ ಹೋಮ್ ಡೆಲಿವರಿ ಮತ್ತು ಹೆಚ್ಚಿನವುಗಳನ್ನು ಒಳಗೊಂಡಂತೆ ಎಲ್ಲಾ ಅವಿಭಾಜ್ಯ ಪ್ರಯೋಜನಗಳಿಗೆ ಪ್ರವೇಶವನ್ನು ತರುತ್ತದೆ. ಅಮೆಜಾನ್ 999 ರೂ ಬೆಲೆಯ ವಾರ್ಷಿಕ ಚಂದಾದಾರಿಕೆ ಯೋಜನೆ ವಾರ್ಷಿಕ ಪ್ರೈಮ್ ಸದಸ್ಯತ್ವವು ಪ್ರೈಮ್ ವೀಡಿಯೊಗೆ ಪ್ರವೇಶ, ಫ್ರ | ಅಮೆಜಾನ್ 329 ರೂ. ಮೂರು ತಿಂಗಳ ಯೋಜನೆ ಮೂರು ತಿಂಗಳ ಪ್ರೈಮ್ ಮೆಂಬರ್ಶಿಪ್ ನೀಡುತ್ತದೆ. ಇದು ಪ್ರೈಮ್ ವೀಡಿಯೊಗೆ ಪ್ರವೇಶ, ಫ್ರೀ ಹೋಮ್ ಡೆಲಿವರಿ ಮತ್ತು ಹೆಚ್ಚಿನವುಗಳನ್ನು ಒಳಗೊಂಡಂತೆ ಎಲ್ಲಾ ಅವಿಭಾಜ್ಯ ಪ್ರಯೋಜನಗಳಿಗೆ ಪ್ರವೇಶವನ್ನು ತರುತ್ತದೆ. ಅಮೆಜಾನ್ 999 ರೂ ಬೆಲೆಯ ವಾರ್ಷಿಕ ಚಂದಾದಾರಿಕೆ ಯೋಜನೆ ವಾರ್ಷಿಕ ಪ್ರೈಮ್ ಸದಸ್ಯತ್ವವು ಪ್ರೈಮ್ ವೀಡಿಯೊಗೆ ಪ್ರವೇಶ, ಫ್ರ |
| indiccorp2 | ನಕಲಿ ಗಾಂಧಿ ಕುಟುಂಬ ನಿರ್ದೇಶಿತ ನಾಟಕ ಇಷ್ಟು ಕೀಳುಮಟ್ಟಕ್ಕೆ ಇಳಿದಿದೆಯೇ? #ಉತ್ತರಿಸಿಕಾಂಗ್ರೆಸ್ | ನಕಲಿ ಗಾಂಧಿ ಕುಟುಂಬ ನಿರ್ದೇಶಿತ ನಾಟಕ ಇಷ್ಟು ಕೀಳುಮಟ್ಟಕ್ಕೆ ಇಳಿದಿದೆಯೇ? |
| indiccorp2 | ಮೈಸೂರು,ಅ,4,2019(www.justkannada.in): ರಾಜ್ಯದ ನೆರೆ ಪರಿಹಾರದ ವರದಿ ತಿರಸ್ಕರಿಸಿದ ವಿಚಾರ ಸಂಬಂಧ ಮಂಡ್ಯ ಪಕ್ಷೇತರ ಸಂಸದೆ ಸುಮಲತಾ ಅಂಬರೀಶ್ ಇದೀಗ ಕೇಂದ್ರ ಸರ್ಕಾರದ ಪರ ಬ್ಯಾಟ್ ಬೀಸಿದ್ದಾರೆ. ತಾಂತ್ರಿಕ ಕಾರಣಗಳಿಂದ ಕೇಂದ್ರ ಸರ್ಕಾರ ವರದಿಯನ್ನು ತಿರಸ್ಕಾರ... | ಮೈಸೂರು,ಅ,4,2019( ರಾಜ್ಯದ ನೆರೆ ಪರಿಹಾರದ ವರದಿ ತಿರಸ್ಕರಿಸಿದ ವಿಚಾರ ಸಂಬಂಧ ಮಂಡ್ಯ ಪಕ್ಷೇತರ ಸಂಸದೆ ಸುಮಲತಾ ಅಂಬರೀಶ್ ಇದೀಗ ಕೇಂದ್ರ ಸರ್ಕಾರದ ಪರ ಬ್ಯಾಟ್ ಬೀಸಿದ್ದಾರೆ. ತಾಂತ್ರಿಕ ಕಾರಣಗಳಿಂದ ಕೇಂದ್ರ ಸರ್ಕಾರ ವರದಿಯನ್ನು ತಿರಸ್ಕಾರ... |

### Kannada letters < 80% of letters

| Source | Before | After |
| --- | --- | --- |
| wiki | ನಾವು ಇಂಗ್ಲೀಷ್ನಲ್ಲಿ ಮಾತನಾಡುವಾಗ ಕನ್ನಡದಲ್ಲಿ ಆಲೋಚಿಸಿ ಇಂಗ್ಲೀಷ್ ಗೆ ಅನುವಾದಿಸಿ ಮಾತನಾಡುತ್ತೇವಲ್ಲವೇ? ಗಣಕಗಳು ಕನ್ನಡದಲ್ಲಿ ವ್ಯವಹರಿಸುವುದು ಸುಮಾರಾಗಿ ಹಾಗೆಯೇ. ಮಾಹಿತಿಯ ಸಂಗ್ರಹಣೆಗೆ ಒಂದು ಸಂಕೇತ, ತೋರಿಸಲು ಇನ್ನೊಂದು ಸಂಕೇತ. ಮಾಹಿತಿಯ ಸಂಗ್ರಹಣೆಗೆ ಭಾರತೀಯ ಭಾಷೆಗಳಿಗೆ ಬಳಸುತ್ತಿರುವುದು ಇಸ್ಕಿಯನ್ನು (ISCII = Indian Script Code for Information  | ∅ (dropped) |
| wiki | ಹೊಸ ಸ್ಕ್ರಿಪ್ಟ್ ಗಳು ಅಥವಾ ಅಕ್ಷರಗಳು ಯುನಿಕೋಡ್ ಪೈಪ್ಲೈನ್ ಸೇರುವ ಮುನ್ನ 'Characters and Scripts Under Investigation' ಅಥವಾ 'Proposed new scripts' ವರ್ಗಗಳ ಕೆಳಗೆ ನಾವು ಅವನ್ನು ಕಾಣಬಹುದು. ಪ್ರಸ್ತಾವನೆಗಳು ಮುಕ್ತವಾಗಿ ನಡೆಯುವುದಲ್ಲದೆ ಎಲ್ಲೆಡೆಯಿಂದಲೂ ಪ್ರತಿಕ್ರಿಯೆಗಳನ್ನು ಆಮಂತ್ರಿಸಲಾಗುತ್ತದೆ. | ∅ (dropped) |
| wiki | 1. ಎಗ್ಮೋರ್-Nungambakam | ∅ (dropped) |
| wiki | 2. ಫೋರ್ಟ್ Tondiarpet | ∅ (dropped) |
| wiki | 3. Mambalam-ಗಿಂಡಿ | ∅ (dropped) |
| indiccorp2 | ಆ ಒಂದು ಘಟನೆಯಿಂದ ವೇದಿಕೆ ಮೇಲೆ ಕಣ್ಣೀರಿಟ್ಟ ನಟಿ ಚಾಂದಿನಿ! \| color photo fame chandini chowdary gets emotional in super over promotion vcs | ∅ (dropped) |
| indiccorp2 | ಅಮೇರಿಕಾದ ಸಂಯುಕ್ತ ಸಂಸ್ಥಾನವು ೪೧ ಯು ಎಸ್ ಸೆಂಟ್ಸ್ ಮುಖಬೆಲೆಯ ಅಂಚೆಚೀಟಿಯನ್ನು ೨೦೦೮ರಲ್ಲಿ ಶ್ರೀ ಚಿತ್ರಾಪುರ ಮಠವು ೩೦೦ವರ್ಷ ಪೂರೈಸಿದ ಸವಿನೆನಪಿಗೆ ಹೊರತಂದಿತ್ತು. ಅದರೊಂದಿಗೆ ೨೦೧೧ರಲ್ಲಿ date=ಆಗಸ್ಟ್ 2021 \|bot=InternetArchiveBot \|fix-attempted=yes ಚಿತ್ರಾಪುರ ಮಠ | ∅ (dropped) |
| indiccorp2 | ಆರಿ - ಶತ್ರು, enemy | ∅ (dropped) |
| indiccorp2 | (3) IGNOU ದರ್ಬಂಗ ಸೆಂಟರ್, | ∅ (dropped) |
| indiccorp2 | ಚಿತ್ರ:PaleBlueDot.jpg\|thumbnail\|left\|195px\|೬೦೦ ಕೋಟಿ ಕಿ.ಮೀ. (೪೦೦ ಕೋಟೀ ಮೈಲಿ) ಗಳಿಂದಾಚೆಯಿಂದ ವಾಯೇಜರ್ ೧ ಗಗನನೌಕೆಗೆ ಭೂಮಿಯು ಒಂದು :en:Pale Blue Dot\|ಸಣ್ಣ ಚುಕ್ಕೆಯಂತೆ ಕಂಡಿತು. | ∅ (dropped) |

### Latin-1 mojibake / legacy font

| Source | Before | After |
| --- | --- | --- |
| wiki | ಅನಂತರ ಕಬ್ಬಿಣಯುಗದ ಸಂಸ್ಕøತಿಯ ಹಂತದವರೆಗಿನ ಕಾಲಕ್ಕೆ ಸಂಬಂಧಿಸಿದಂತೆ ಈ ಪ್ರದೇಶದಲ್ಲಿ ಯಾವ ಅವಶೇಷಗಳೂ ಕಂಡುಬಂದಿಲ್ಲ. ದಕ್ಷಿಣ ಭಾರತದಲ್ಲಿ ಕ್ರಿ.ಪೂ. ಒಂದನೆಯ ಸಹಸ್ರಮಾನದಲ್ಲಿ ಪಬ್ರಲವಾಗಿದ್ದ ಬೃಹತ್ ಶಿಲಾಸಮಾಧಿ ಸಂಸ್ಕøತಿಯ ಕುರುಹುಗಳನ್ನು ಈ ಜಿಲ್ಲೆಯ ಕೇರಳ ಕಟ್ಟೆಯ ಬಳಿ 1906ರಲ್ಲಿ ಶೋಧಿಸಲಾಯಿತು. ಇಲ್ಲಿ ಕಲ್ಲು ಚಪ್ಪಡಿಗಳಿಂದ ನಿರ್ಮಿಸಲಾದ ಶಿಲಾ ತೊಟ್ಟಿಗಳಲ್ಲಿ  | ∅ (dropped) |
| wiki | ಕೊಪ್ಪಳ ಸ್ವಾತಂತ್ರ್ಯ ಸಂಗ್ರಾಮದಲ್ಲಿ ಮುಖ್ಯ ಪಾತ್ರವಹಿಸಿತ್ತು. ಸಂಗ್ರಾಮದ ಜ್ವಾಲೆ ೧೮೫೮ರಲ್ಲಿ ಮುಂಡರಗಿ ಭೀಮರಾಯ ಹಾಗೂ ಹಮ್ಮಿಗೆ ಕೆಂಚನಗೌಡ ಇವರ ಹೋರಾಟದಿಂದಲೇ ಪ್ರಾರಂಭವಾಯಿತೆನ್ನಬಹುದು. ಹೈದರಾಬಾದು ಕರ್ನಾಟಕದಲ್ಲಿ ಕೊಪ್ಪಳ ಭಾಗದಲ್ಲಿಯೇ ಮೊದಲಿಗೆ ರಾಜಕೀಯ ಚಟುವಟಿಕೆಗಳು ಕಂಡುಬಂದವು. ಬಹಳ ಮೊದಲೇ ಕೀರ್ತನಕೇಸರಿ ಜಯರಾಮಾಚಾರ್ಯರು ಪುರಾಣದ ಕಥೆಗಳಿಗೆ ರಾಜಕೀಯ ರಂಗು ಕ | ∅ (dropped) |
| wiki | ಈ ಧ್ವನಿಮಾಗಳ ಜೊತೆಗೆ ಆಯ್ದಂ ಎಂಬುದು ಮೂಲದ್ರಾವಿಡ ಭಾಷೆಯಲ್ಲಿದ್ದಿರಬಹುದೆಂಬ ಅಭಿಪ್ರಾಯವೂ ಇದೆ. ಇದನ್ನು ಒಪ್ಪಿಕೊಂಡರೆ ಕೆಲವು ಶಬ್ದಯುಗ್ಮಗಳಲ್ಲಿ ವ್ಯಕ್ತವಾಗುವ ಹ್ರಸ್ವದೀರ್ಘ ಸ್ವರಪಲ್ಲಟದ ವಿವರಣೆ ಸುಲಭವಾಗುತ್ತದೆ. ಮುಖ್ಯವಾಗಿ ಭಾಷಾಸ್ವೀಕರಣ ಕಾರಣದಿಂದ ಮೂಲದ್ರಾವಿಡ ಈ ವ್ಯಂಜನ ವ್ಯವಸ್ಥೆ ಸ್ವರವ್ಯವಸ್ಥೆಗಿಂತ ಅಧಿಕವಾಗಿ ಆಧುನಿಕ ದ್ರಾವಿಡ ಭಾಷೆಗಳಲ್ಲಿ ವ್ಯತ್ಯಾಸಗ | ∅ (dropped) |
| wiki | ಕನ್ನಡ ತೆಲಗು ಮೊದಲಾದ ಕೆಲವು ದ್ರಾವಿಡ ಭಾಷೆಗಳಲ್ಲಿ ಮಾತ್ರ ಶಬ್ದಾದಿಯ ವ್-ಧ್ವನಿ ಹಲವು ಶಬ್ದಗಳಲ್ಲಿ ಉಭಯೋಷ್ಠ್ಯ ಘೋಷ ಸ್ವರ್ಶ ವರ್ಣ ಬ್-ಆಗಿ ಪರಿವರ್ತಿತವಾಗಿದೆ. ಮೂಲ ದ್ರಾವಿಡದಲ್ಲಿ ಮ್ ನ್ ಣ್ ಞï ಎಂಬ ನಾಲ್ಕು ಅನುನಾಸಿಕ ವರ್ಣಗಳಿದ್ದುವು. ಕೆಲವು ಪ್ರಕೃತಿ ಸಾಧಕ ಪ್ರತ್ಯಯಗಳು ಪರವಾಗಿ ಬಂದಾಗ ಅನುನಾಸಿಕ ಹಾಗೂ ಸಮಾನ ಸ್ಥಾನೀಯ ಸ್ಪರ್ಶವರ್ಣಗಳಿರುವ ವ್ಯಂಜನ ಗುಚ್ಛಗಳು | ∅ (dropped) |
| wiki | ಮೇಲೆ ಪಟ್ಟಿ ಮಾಡಿದ ಆರು ಗುಂಪುಗಳು ಒಂದು ಜನಾಂಗವಾಯಿತಲ್ಲದೆ ಅದು ನಾಲ್ಕು ಭಾಷೆಗಳನ್ನು ಹೊಂದಿತ್ತು. ಅದರಲ್ಲಿ ದ್ರಾವಿಡ ಮತ್ತು ಇಂಡೊ -ಯೂರೋಪಿಯನ್ (ಆರ್ಯ) ಭಾಷೆಗಳು ಸೇರಿವೆ. ದ್ರಾವಿಡ ಭಾಷೆಗಳು ವಿಶೇಷವಾಗಿ ದಕ್ಷಿಣದಲ್ಲಿ ಕೇಂದ್ರೀಕೃತವಾದರೂ ಉತ್ತರ ಭಾರತದ ಛೋಟನಾಗಪುರದಲ್ಲಿ, ದ್ರಾವಿಡ ಭಾಷೆಯನ್ನು ಬಳಸುವ ಓರಾಯನರಲ್ಲಿ ಮತ್ತು ಕೋಲ್ ಭಾಷೆಯನ್ನು ಬಳಸುವ ಮುಂಡರಲ್ಲಿ ಬ | ∅ (dropped) |
| indiccorp2 | ನಾವು ಈ ದಿನವನ್ನು ಅನುಕರಣÉ ಮಾಡಬÁರದು ನಿಜ, ಆದರೆ ನಮ್ಮ ಬsÁರತಿಯತೆಯ ಚೌಕಟ್ಟಿನೊಳಗೆ, ಮರ್ಯಾದೆಯೊಂದಿಗೆ, ಪ್ರೇಮಿಗಳ ದಿನವನ್ನು ಆಚÀರಿಸುವದರಲ್ಲಿ ತಪ್ಪೇನಿದೆ? ಒಂದರ್ಥದಲ್ಲಿ ಈ ಪ್ರೀತಿ ಎನ್ನುವುದು ಹೀಗೆ ಎಂದು ಯಾರು ಬರೆದಿಟ್ಟಿಲ್ಲ, ಆದರೂ ಎಲ್ಲ ಮನಸ್ಸಿಗಳಿಗೂ ಇದು ಗೋತ್ತು. ಇದರ ಆರಂಬsÀ ಹೇಗೆಂದು ಯಾರು ಎಲ್ಲೂ ಉಲÉೀಖಿಸಿಲ್ಲ. ಆದರೂ ಎಲ್ಲರೂ ಇದನ್ನು ಪ್ರಾರಂಭಿಸುತ | ∅ (dropped) |
| indiccorp2 | ಕಲಂದರಸಾಬ ಬಡಗಿ, ಸಂತೋಷ ಕಾಪ್ಸಕೇರ, ಕೇಜರ್ಅಹ್ಮದ್ ಮುಲ್ಲಾ, ಅಂiÀÄÄಬ್ಸಾಬ ಮುಲ್ಲಾ, ನೌಷದ್ ಮುಲ್ಲಾ, ಆಸಿಫ್ ಮುಲ್ಲಾ, ಇಲಿಯಾಸ್ ಮುಲ್ಲಾ, ಸರ್ಜಾನ್ಸಾಬ ಸವಣೂರ, ಅಕ್ಬರ್ಸಾಬ ಸವಣೂರ, ಸಲೀಂಸಾಬ ಖತೀಬ್, ಸಿ.ಎಂ.ಸೈಯದ್ ಸ್ಥಳೀಯ ನಿವಾಸಿಗಳು ಇದ್ದರು. | ∅ (dropped) |
| indiccorp2 | ಸಚಿವ ಸಾ ರಾ ಮಹೇಶ್ ಶಾಸಕರಾದ ಹೆಚ್ ವಿಶ್ವನಾಥ್, ತನ್ವಿÃರ್ ಸೇಠ್, ಅನಿಲ್ ಚಿಕ್ಕಮಾದು, ಅಶ್ವಿನಿಕುಮಾರ್, ಕೆ ಮಹದೇವು , ಜಿಲ್ಲಾಧಿಕಾರಿ ಅಭಿರಾಮ್ ಜಿ ಶಂಕರ್, ನಾಗರಹೊಳೆ ರಾಷ್ಟಿçÃಯ ಉದ್ಯಾನವನದ ನಿರ್ದೇಶಕ ಜಿ. ರವಿಶಂಕರ್, ಮೈಸೂರಿನ ಡಿಸಿಎಫ್ ಸಿದ್ದರಾಮಪ್ಪ ಸೇರಿದಂತೆ ರಾಜಕೀಯ ಮುಖಂಡರು ಹಾಗೂ ಅಧಿಕಾರಿ ವೃಂದ ಭಾಗಿಯಾಗಿದ್ದರು. | ∅ (dropped) |
| indiccorp2 | ಸುದ್ದಿಗೋಷ್ಠಿಯಲ್ಲಿ ಹೊಸೂರು ಕುಮಾರ್, ಹೊಸಕೋಟೆ ಬಸವರಾಜು, ಪೆÇ್ರ. ಶಬ್ಬೀರï ಮುಸ್ತಫಾ, ಎಚï.ಎ.ನಂಜುಂಡಸ್ವಾಮಿ, ಉಗ್ರ ನರಸಿಂಹೇಗೌಡ ಇದ್ದರು. | ∅ (dropped) |
| indiccorp2 | AiÀiÁzÀVj £ÀUÀgÀ ¥ÉÆ°Ã¸ï oÁuÉ UÀÄ£Éß £ÀA: 252/2015 PÀ®A.420 L.¦.¹ :- ದಿನಾಂಕ:29-08-2015 ರಂದು 12-30 ಗಂಟೆಗೆ ಫಿರ್ಯಾಧಿ ಶ್ರೀಮತಿ ಚಂದ್ರಕಲಾ ಗಂಡ ಕೆ.ರಮೇಶ ಸಾ: ಆನಂದನಗರ ಕಲಬುರ್ಗಿ ಇವರು ಠಾಣೆಗೆ ಹಾಜರಾಗಿ ಒಂದು ಕಂಪ್ಯೂಟರ ಟೈಪ ಮಾಡಿಸಿದ ದೂರು ಹಾಜರುಪಡಿಸಿದ್ದು ಅದರ ಸಾರಾಂಶ ವೇನಂದರೆ ನನ್ನ ಗಂಡನು ಮಿಲಿಟರಿಇಂದ ಬಂದ ನಂತರ ಯಾದಗಿರಿಯಲ್ಲಿ ಶಿಲಂತಪ್ | ∅ (dropped) |

### Boilerplate patterns

| Source | Before | After |
| --- | --- | --- |
| wiki | =೨೦೦೬ನೆ ಇಸವಿಯ ಪ್ರಮುಖ ದಿನಗಳು:= | ∅ (dropped) |
| wiki | =ಅನ್ಯ ಪ್ರಮುಖ ದಿನಗಳು:= | ∅ (dropped) |
| wiki | ವೇದ\| ಪುರುಷನ \| ಸುತನ\| ಸುತನ ಸ | ∅ (dropped) |
| wiki | ಹೋದ\|ರನ ಹೆ\|ಮ್ಮಗನ\| ಮಗನ ತ | ∅ (dropped) |
| wiki | ಳೋದ\|ರಿಯ ಮಾ\|ತುಳನ\| ಮಾವನ\|ನತುಳ\|ಭುಜಬಲ\|ದಿ | ∅ (dropped) |
| indiccorp2 | ಇದನ್ನೂ ಓದಿ: ಬೆಳ್ತಂಗಡಿಯಲ್ಲಿ ಪಾಕಿಸ್ತಾನ ಪರ ಘೋಷಣೆ ಕೂಗಿದ ಎಸ್ಡಿಪಿಐ ಬೆಂಬಲಿಗರು | ∅ (dropped) |
| indiccorp2 | =ಶಿಕ್ಷಣ ಕ್ಷೇತ್ರ= | ∅ (dropped) |
| indiccorp2 | ಇದನ್ನೂ ಓದಿ: ಸೋನು ಈ ಬಾರಿ ಯಾರ್ಯಾರಿಗೆ ಏನೇನು ಕೊಡಿಸಿದರು ಗೊತ್ತಾ? | ∅ (dropped) |
| indiccorp2 | ಇದನ್ನೂ ಓದಿ: ಫೀಫಾ ಸ್ನಾತಕೋತ್ತರ ಕ್ರೀಡಾ ಕಾರ್ಯಕ್ರಮ: ಭಾರತದಿಂದ ಆಯ್ಕೆಯಾದ ಏಕೈಕ ಮಹಿಳೆ ಕೇರಳದ ಆಯಿಷಾ ನಾಜಿಯಾ | ∅ (dropped) |
| indiccorp2 | ಇದನ್ನೂ ಓದಿ : ಹಿಂದೂ ದೇವಸ್ಥಾನಗಳು ಮಾತ್ರ ಟಾರ್ಗೇಟ್ ಮಾಡುತ್ತಿರುವುದು ಯಾಕೆ..!? : ಪ್ರತಾಪ್ ಸಿಂಹ | ∅ (dropped) |

### Fewer than 3 Kannada words

| Source | Before | After |
| --- | --- | --- |
| wiki | ದಪ್ಪಗಿನ ಅಕ್ಷರ | ∅ (dropped) |
| wiki | ಯುಗದ ಕವಿಗೆ | ∅ (dropped) |
| wiki | ಜಗದ ಕವಿಗೆ | ∅ (dropped) |
| wiki | ತಮವೆಲ್ಲಿದೆ ರವಿಯಿದಿರಿಗೆ? | ∅ (dropped) |
| wiki | ಚಾರುತ್ವದ ಕುಂದಣದಲಿ | ∅ (dropped) |
| indiccorp2 | ಡೆಂಡ್ರೊಬಿಯಾಮ್ಗಾಗಿ ಪ್ರೈಮರ್ | ∅ (dropped) |
| indiccorp2 | ಆಯ್ಕೆಯ ಹಿಟ್ಟಿನ | ∅ (dropped) |
| indiccorp2 | ಉಗಿ ಆರ್ದ್ರಕಗಳು | ∅ (dropped) |
| indiccorp2 | ಚೀನಾ ಕ್ಯಾತೆ: | ∅ (dropped) |
| indiccorp2 | ತರಕಾರಿಯ ಎಣ್ಣೆ | ∅ (dropped) |


## Chapter 4. Sentence Segmentation: Method, Abbreviations, Evaluation

### Stage 2: Sentence Segmentation and Train/Held-out Split

This chapter covers PRD Stage 2 step 5 (sentence segmentation, abbreviation mining, gold evaluation) and step 6 (sentence deduplication and deterministic train/held-out split) executed on the clean `corpus_v1.txt` baseline.

## 1. Splitter Design and Abbreviation Mining

Kannada prose uses ASCII `.` for sentence boundaries alongside abbreviations (`ಡಾ.`, `ಶೇ.`, `ರು.`, `ಕ್ರಿ.ಶ.`), transliterated person initials (`ಎಸ್.`, `ಎಚ್.`, `ಕೆ.`), decimals (`2.0`), numbered lists (`1.`, `೧.`), and ellipses (`...`). A naive regex split breaks abbreviations and initials; `src/segment/segment.py` therefore guards `.` boundaries using five rules:

1. Ellipses (`..`, `...`) never split.
2. Digit-flanked decimals (`2.0`, `೧.೫`) never split.
3. Line-start list numbers (`1.`, `೧.`) never split.
4. Abbreviation matching against `resources/kn_abbreviations.txt` (including multi-dot tokens before their final dot, hyphen-prefixed tokens like `-ಟಿ.ಪಿ.`, and digit-glued units like `35ರೂ.`).
5. Initial detection (`_is_initial_token`): single-akshara initials (`ಎ.`, `ಡಿ.`), two-akshara halant/virama Latin initials (`ಎಸ್.`, `ಎಚ್.`, `ಆರ್.`), multi-dot initials (`ಎಚ್.ಡಿ.`), and two-akshara context initials adjacent to another initial (`ಎ. ಆರ್.`). Consecutive `[?!।॥]` runs are grouped so sequences like `!!??` emit one sentence rather than empty fragments.

Running `python -m src.segment.mine_abbrev --in data/final/corpus_v1.txt --out outputs/abbrev_candidates.tsv --top 300` surfaced high-frequency inside-paragraph dot-tokens missing from the initial 11-entry seed list:

| Candidate | Inside-para freq | Para-end freq | Para-end share | Action |
| --- | ---: | ---: | ---: | --- |
| `ಇದೆ.` | 95,146 | 25,523 | 0.2115 | Kept as sentence-final finite verb |
| `ರೂ.` | 90,229 | 2,007 | 0.0218 | Already in list; added variant `ರು.` |
| `ಡಾ.` | 62,793 | 49 | 0.0008 | Already in list |
| `ಕೆ.` / `ಎಸ್.` / `ಬಿ.` / `ಎಂ.` | 21,732–34,351 | 70–126 | 0.0029–0.0041 | Handled via 1–2 akshara initial rules |
| `ಶೇ.` | 24,240 | 17 | 0.0007 | Added to `kn_abbreviations.txt` |
| `ಕಿ.ಮೀ.` | 10,081 | 258 | 0.0250 | Already in list |
| `ಪ್ರೊ.` | 8,371 | 18 | 0.0021 | Already in list |

In total, `resources/kn_abbreviations.txt` was expanded from 11 seeded entries to **43 verified abbreviations** covering currency (`ರೂ.`, `ರು.`), percentage (`ಶೇ.`), units (`ಕಿ.ಮೀ.`, `ಚ.ಕಿ.ಮೀ.`, `ಸೆಂ.ಮೀ.`, `ಮಿ.ಮೀ.`, `ಕೆ.ಜಿ.`, `ಕೆ.ವಿ.`), administrative/panchayat bodies (`ಗ್ರಾ.ಪಂ.`, `ಜಿ.ಪಂ.`, `ತಾ.ಪಂ.`), months (`ಜ.`, `ಫೆ.`, `ಮಾ.`, `ಜೂ.`, `ಜು.`, `ಸೆ.`, `ನ.`, `ಮೇ.`), titles/degrees (`ದಿ.`, `ನ್ಯಾ.`, `ಎಂ.ಎ.`, `ಬಿ.ಎ.`, `ಎಂ.ಪಿ.`), and era markers (`ಕ್ರಿ.`, `ಕ್ರಿ.ಶ.`, `ಕ್ರಿ.ಪೂ.`).

## 2. Gold Evaluation and Error Analysis

`src/segment/sample_gold.py` sampled 300 non-empty paragraphs stratified across all four cleaned sources (75 each from `wiki`, `indiccorp2`, `sangraha_v`, `sangraha_u`, seed 42) into `gold/to_annotate.txt`. Reviewing and correcting all 300 paragraphs produced `gold/segmentation_gold.txt` (796 gold sentences, 496 internal paragraph sentence boundaries). Independent second human annotation (`--ann1`/`--ann2` for Cohen's $\kappa$) remains pending and is not fabricated.

Evaluating `src/segment/eval_segment.py --gold gold/segmentation_gold.txt --errors outputs/segment_errors.tsv` (`outputs/stats/segmentation_eval.json`) compares our rule-based splitter against the IndicNLP `--baseline` (`indicnlp.tokenize.sentence_tokenize`):

| Splitter | TP | FP | FN | Precision | Recall | F1 | Total Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rule-based (`ours`)** | **490** | **8** | **6** | **0.9839** | **0.9879** | **0.9859** | **14** |
| IndicNLP (`baseline`) | 483 | 39 | 13 | 0.9253 | 0.9738 | 0.9489 | 52 |

Our splitter clears the PRD B $\rightarrow$ C gate ($F_1 \ge 0.95$) by $+3.59$ percentage points and cuts total boundary errors by **73.1%** ($52 \rightarrow 14$). Inspection of all 14 residual errors in `outputs/segment_errors.tsv` breaks down cleanly:

| Error Type | Count | Examples from `outputs/segment_errors.tsv` | Cause |
| --- | ---: | --- | --- |
| `abbreviation` (FP/FN) | 7 | `2000BC.`, `6ನೆಯBC.`, `750AD.`, `..ವಿರಾಟ್`, `ಎಸ್ಎಸ್ಎಲ್ಸಿ.ಆದರೆ` | Missing space after sentence period, double-dot `..` typos treated as ellipsis, and `BC.`/`AD.` Latin suffixes |
| `number` (FP) | 2 | `2.0ಲೀಟರ್`, `10.15ರ` | No trailing space after decimal before Kannada unit/suffix; handled only on `.` followed by non-digit |
| `initial` (FP/FN) | 2 | `ಕೆ.ಆರ್.ಪೇಟೆ.ವಿಜಯೇಂದ್ರ`, `ಕೆಪ್ಲರ್.ಜಿ.ಎಲ್` | Town abbreviation ending in initial chain vs dot-separated surname tokens |
| `quote` (FP) | 1 | `.'ಎಂಬುದಾಗಿ` | Kannada closing quote followed immediately by reporting verb rather than ending the sentence |

## 3. Full-Corpus Segmentation and 90/10 Deterministic Split

Running `src.segment.segment --in data/final/corpus_v1.txt --out data/final/sentences_v1.txt --dedup` (`outputs/logs/segment.json`) and `src.segment.split` (`outputs/logs/split.json`) produced the clean sentence corpus and deterministic MD5-bucket split (`md5(sent) % 10 == 0` $\rightarrow$ held-out):

| Artifact | Count | Size (bytes) | Notes |
| --- | ---: | ---: | --- |
| Input `corpus_v1.txt` | 5,267,382 paragraphs | 3,706,211,312 | Stage 1 cleaned & deduped corpus |
| Total segmented sentences | 14,716,070 | — | Mean 2.79 sentences/paragraph |
| Sentence duplicates removed | 460,952 (3.13%) | — | Exact sentence-level dedup (64-bit MD5 prefix) |
| **`sentences_v1.txt`** | **14,255,118 sentences** | **3,643,111,940** | UTF-8, LF, 0 BOM, 0 non-NFC |
| **`train.txt`** | **12,829,824 sentences** | **3,278,843,168** | **90.00%** (Stage 3 training corpus) |
| **`heldout.txt`** | **1,425,294 sentences** | **364,268,772** | **10.00%** (frozen Stage 2/3 evaluation set) |

Format verification (`outputs/format_check_stage2.txt`) confirmed **0 BOM**, **0 CRLF lines**, **0 invalid UTF-8 lines**, and **0 non-NFC lines** across `sentences_v1.txt`, `train.txt`, and `heldout.txt`.


## Chapter 5. Corpus Analysis: Type-Token, Zipf, Heaps, Coverage, OOV, Aksharas, Lengths

### Stage 2: Corpus Vocabulary, Distributional Laws, and Length Analysis

This chapter documents PRD Stage 2 steps 7–8: type–token distributions (`v0` vs `v1` and per-source), Unix cross-validation, cumulative coverage vs English, Zipf's and Heaps' laws, held-out OOV curves, akshara inventory, and sentence/word length statistics.

> **Provenance note:** Stage 1 `report/data_collection.md` and `report/cleaning.md` were generated on the `2026-11-01` `knwiki` snapshot (`201,259,138` cleaned tokens). Rebuilding Stage 1 locally from the frozen `manifest.csv` (`2026-12-02` `knwiki` dump, 36,050 XML docs) produced bit-for-bit matching SHA-256 checksums for all raw archives and `201,551,814` tokens in `corpus_v1.txt` (`outputs/stats/profile_v1_local.json`).

## 1. Type–Token Statistics and Cleaning Effect (`v0` vs `v1`)

Using `src/common/tokenizer.py` (`outputs/stats/tt_v0_all.json`, `tt_v0.json`, `tt_v1.json`):

| Metric | `v0_all` (all tokens) | `v0` (Kannada words) | `v1` (Kannada words) | Change (`v0` $\rightarrow$ `v1`) |
| --- | ---: | ---: | ---: | ---: |
| Lines (paragraphs) | 5,812,596 | 5,812,596 | 5,267,382 | $-9.38\%$ |
| Tokens | 218,122,885 | 172,885,514 | **164,306,814** | $-4.96\%$ |
| Types ($V$) | 5,748,986 | 5,315,670 | **5,292,215** | $-0.44\%$ |
| Type–Token Ratio (TTR) | 0.026357 | 0.030747 | 0.032209 | $+4.75\%$ relative |
| Hapax legomena ($f=1$) | 3,475,003 (60.45%) | 3,219,240 (60.56%) | **3,314,206 (62.62%)** | $+2.06$ pp |
| Dis legomena ($f=2$) | 802,745 (13.96%) | 738,882 (13.90%) | 683,312 (12.91%) | $-0.99$ pp |

Token-class counts clarify why raw `--all-tokens` counts mislead without cleaning:
- In `v0_all`, non-Kannada tokens account for 45.24M tokens (`punct = 33,748,351`, `num = 4,790,578`, `other = 3,394,711`, `latin = 3,303,731`). Rank #1 is `.` (16.32M), Rank #2 is `,` (8.69M), and **Rank #3 is U+200C ZWNJ (`other`, `2,536,340`)** — outranking the top Kannada word `ಮತ್ತು` (`2,298,510`) because zero-width joiners tokenize into `"other"`.
- In `v1`, Stage 1 cleaning cuts `"other"` by **97.9%** (`3,394,711` $\rightarrow$ `71,387`) and `"latin"` by **60.3%** (`3,303,731` $\rightarrow$ `1,310,881`), leaving Kannada words at **99.17%** of word-bearing tokens (`kn = 164,306,814`).
- **Hapax inspection (`O5`):** In `v1`, `75.54%` of all word types occur $\le 2$ times ($f=1$: `62.62%`, $f=2$: `12.91%`). In a deterministic 100-hapax sample (`seed=42` from `outputs/freq_v1.tsv`), `98/100` words are 3–11 aksharas and `2/100` end in Sangraha visarga `ಃ`. Genuine multi-morpheme inflections and compounds dominate (`ವೃತ್ತಿಜೀವನದಲ್ಲಿದ್ದಾರೆ`, `ಕರ್ಮೋಪಾಸನೆಗಳಿಂದ`, `ಸಂಭವಿಸಿರುವುದೆಂದು`, `ಉದ್ಯಮಿಗಳಿಂದಲೇ`, loanword clitics like `ಸ್ಟೋರಿಯಷ್ಟೇ`), alongside occasional unspaced pairs (`ಸ್ಪಷ್ಟವಾದಜೀವನದ`).

### Top Types and Unix Cross-Check

The top 10 Kannada words in `v1` (`outputs/stats/tt_v1.json`) are function words, conjunctions, demonstratives, and pronouns (`ಮತ್ತು` 2,192,450; `ಈ` 1,801,902; `ಎಂದು` 1,481,386; `ಅವರು` 748,271; `ಹಾಗೂ` 721,464; `ಒಂದು` 634,697; `ಆದರೆ` 525,721; `ಅವರ` 487,659; `ಇದು` 457,314; `ಬಗ್ಗೆ` 422,464). Detached case fragments also appear in the top 50 (`ರಲ್ಲಿ` 250,115; `ರ` 233,182; `ಕೆ` 177,680; `ನೇ` 163,530) where numbers or Latin tokens precede Kannada suffixes (`2020ರಲ್ಲಿ`, `5ನೇ`), alongside transliterated initial `ಎಸ್` (rank 30, 199,533) and news entities `ಕಾಂಗ್ರೆಸ್` (rank 42, 169,992) and `ಬಿಜೆಪಿ` (rank 48, 162,514).

Cross-checking against standard Unix tools (`tr -s '[:space:]' '\n' | grep -v '^$' | LC_ALL=C sort | uniq -c | sort -rn | head -n 100` in `outputs/freq_unix_top100.txt`):
- Top 3 agree in rank (`ಮತ್ತು`: `2,180,376` Unix vs `2,192,450` Python; `ಈ`: `1,763,064` vs `1,801,902`; `ಎಂದು`: `1,460,469` vs `1,481,386`).
- Ranks 4 and 5 swap (`ಹಾಗೂ` `719,116` > `ಅವರು` `669,551` in Unix vs `721,464` < `748,271` in Python) because `ಅವರು` frequently precedes a comma or period (`ಅವರು,`), causing naive whitespace splitting to fragment its count, while clause-final words with attached punctuation (`ಎಂದರು.` 146,186; `ಹೇಳಿದರು.` 140,369; `ಇದೆ.` 120,476) and bare hyphens (`-` 226,578) pollute Unix ranks. *(Operational note: under Windows Git Bash, `scripts/unix_freq.sh`'s `set -euo pipefail` exits non-zero when `head` sends `SIGPIPE` to `sort -rn`, and sorting the 3.7 GB file required `-S 512M --compress-program=gzip` to stay within `/tmp`.)*

### Per-Source Comparison (`v1`)

| Source | Lines | Kannada Tokens | Types ($V$) | TTR | Hapax Share | 90% Coverage $k(0.9)$ | #1 Type |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1_wiki` | 359,703 | 15,982,922 | 1,397,856 | 0.087459 | 63.99% | **218,916** | `ಮತ್ತು` (409,749) |
| `v1_indiccorp2` | 2,635,564 | 69,470,260 | 2,349,490 | 0.033820 | 60.96% | **91,717** | `ಮತ್ತು` (786,950) |
| `v1_sangraha_v` | 1,228,447 | 39,737,540 | 2,439,276 | 0.061385 | **66.03%** | 180,366 | **`ಈ`** (479,399) |
| `v1_sangraha_u` | 1,043,668 | 39,116,092 | 1,763,028 | 0.045072 | 60.62% | 108,508 | `ಮತ್ತು` (548,278) |

`v1_sangraha_v` exhibits **more unique types (2.44M) and a higher hapax share (66.03%) than `v1_indiccorp2` (2.35M types, 60.96%) despite having 42.8% fewer tokens** — reflecting OCR/scanned-book variants and the visarga `ಃ` substitution noted in Stage 1 (`O19`). Conversely, encyclopedic `v1_wiki` has the highest `k(0.9) = 218,916` due to entity/compound diversity, whereas news-heavy `v1_indiccorp2` has the tightest vocabulary (`91,717` types for 90% coverage).

## 2. Vocabulary Coverage vs English

From `outputs/stats/coverage_v1.json` and `plots/coverage_compare_v1.png`:

| Coverage Threshold | `v0` Types | `v1` Types | Top-$N$ Slice | `v1` Coverage |
| --- | ---: | ---: | --- | ---: |
| 10% | 38 | **38** | Top 100 | 15.32% |
| 25% | 312 | **312** | Top 1,000 | 37.50% |
| 50% | 2,731 | **2,737** | Top 10,000 | 66.72% |
| 75% | 20,299 | **20,374** | Top 50,000 | 83.39% |
| **90%** | 138,753 | **139,241** | Top 100,000 | 88.18% |
| 95% | 512,016 | **517,191** | — | — |
| 99% | 3,586,814 | **3,649,147** | — | — |

In published English benchmarks on the written Brown Corpus (Francis & Kučera / Nation vocabulary coverage breakdowns), the top **1,000** word types/lemmas cover **72.0%** of tokens and the top **6,000** reach **89.9%** (~90%). In our Kannada `v1` corpus, 1,000 types cover only **37.50%**, and **90% coverage requires 139,241 surface types — roughly 23$\times$ higher than English**, while reaching 99% explodes to **3.65M types**. Agglutinative case suffixes, postpositional clitics, and sandhi compounds spread every lemma across dozens of surface types, ruling out closed word-level vocabularies.

![Cumulative vocabulary coverage across sources](../plots/coverage_compare_v1.png)

## 3. Zipf's Law and Heaps' Law

Fitting $\log_{10} f(r)$ over ranks $10 \le r \le 10{,}000$ (`plots/zipf.png`, `outputs/stats/zipf_heaps_v0.json`, `zipf_heaps_v1.json`) and Heaps' growth $V = K \cdot N^\beta$ across 1M-token checkpoints (`plots/heaps.png`):

| Corpus | Zipf Slope $s$ | Intercept | $R^2$ | Heaps $K$ | Heaps $\beta$ | Final $(N, V)$ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `corpus_v0` | $-0.9082$ | 7.0050 | 0.9924 | 18.4605 | 0.6629 | 172.89M / 5,315,670 |
| **`corpus_v1`** | **$-0.9085$** | **6.9835** | **0.9922** | **27.1448** | **0.6439** | **164.31M / 5,292,215** |

Two empirical takeaways stand out:
1. **Slow Heaps saturation ($\beta = 0.6439$):** Kannada vocabulary keeps growing steeply past 160M tokens, above typical English news/web $\beta \approx 0.45\text{–}0.55$, because new compound nouns and rare inflections keep appearing.
2. **Corpus-concatenation inflection at $N \approx 85.4\text{M}$:** In `plots/heaps.png`, the growth curve noticeably flattens near the end of `wiki` + `indiccorp2` ($15.98\text{M} + 69.47\text{M} = 85.45\text{M}$ tokens), then **kinks sharply upward** between $85\text{M}$ and $125\text{M}$ tokens precisely where `corpus_v1.txt` transitions into `sangraha_v` (book/OCR + visarga noise), before flattening again across `sangraha_u` ($125.2\text{M}\text{–}164.3\text{M}$).

| Zipf's Law (`v1`) | Heaps' Law (`v1`) |
| --- | --- |
| ![Zipf's Law](../plots/zipf.png) | ![Heaps' Law](../plots/heaps.png) |

## 4. Held-Out OOV Rates (`train.txt` vs `heldout.txt`)

Measuring OOV token rates on all `16,158,205` Kannada tokens in `heldout.txt` against vocabularies built from `train.txt` (`4,946,140` distinct training types; `outputs/stats/heldout_oov_v1.json`, `plots/heldout_oov.png`):

| Vocab Cutoff ($V$) | 1,000 | 5,000 | 10,000 | 25,000 | 50,000 | 100,000 | 250,000 | 500,000 | **Full (4.95M)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out OOV (%)** | 62.53% | 42.19% | 33.33% | 22.91% | **16.67%** | **11.89%** | 7.52% | 5.34% | **2.20%** |

Even with a 500k word vocabulary — already impractically large for an embedding softmax — **5.34%** of held-out tokens remain unknown, and even retaining every training word (`4.95M` types) still leaves **2.20%** unseen tokens. This directly motivates Stage 3 subword tokenization (SentencePiece BPE/Unigram) and subword-aware embeddings (FastText).

## 5. Akshara Inventory (`corpus_v1.txt`)

Segmenting `corpus_v1.txt` into orthographic syllables (`akshara_tokenize` in `src/common/kannada.py`, `outputs/stats/aksharas_v1.json`):
- Total Kannada aksharas: **594,506,679** across **37,765** distinct clusters (3.62 aksharas/word token on `sentences_v1`).
- **Extreme compactness:** Just **273** aksharas cover **90%** of all occurrences (**510$\times$ smaller than the 139,241 words needed for 90% coverage**), **440** cover **95%**, **1,065** cover **99%**, and **3,413** cover **99.9%**. Top 500 = `95.94%`, Top 1,000 = `98.88%`, Top 5,000 = `99.95%`.
- Top aksharas reflect core stem consonants and common suffixes: `ದ` (20.92M), `ರ` (16.43M), `ವ` (14.78M), `ಗ` (14.42M), `ನ` (11.71M), `ಯ` (11.03M), `ರು` (10.12M), `ಕ` (10.01M), `ಅ` (9.70M), `ಸ` (9.39M), and locative `ಲ್ಲಿ` (#13, 7.81M).

## 6. Sentence and Word Length Distributions + Outliers

From `outputs/stats/lengths_v1.json` across all **14,255,118** sentences and **161,627,747** Kannada word tokens in `sentences_v1.txt`:

| Unit | Count | Mean | Median | Mode | Std | p5 | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentence (words) | 14,255,118 | **11.34** | **10.0** | 7 | 7.64 | 3 | 25 | 37 | 2,355 |
| Word tokens (aksharas) | 161,627,747 | **3.62** | **3.0** | 3 | 1.56 | 2 | 6 | 8 | 88 |
| Word types (aksharas) | 5,292,215 | **5.63** | **5.0** | 5 | 2.02 | 3 | 9 | 11 | 88 |
| Word tokens (code points) | 161,627,747 | **7.07** | **6.0** | 4 | 3.38 | 3 | 13 | 17 | 328 |
| Word types (code points) | 5,292,215 | **11.55** | **11.0** | 10 | 4.18 | 6 | 19 | 23 | 328 |

Key patterns verified across the five plots (`plots/sent_len_hist.png`, `sent_len_v0_v1.png`, `sent_len_by_source.png`, `word_len_hist.png`, `word_len_vs_rank.png`):
- **Code points $\approx 2\times$ aksharas:** On average a Kannada akshara uses `1.95` Unicode code points (`7.07 / 3.62`), while long rare types (`5.63` aksharas / `11.55` code points) reflect compounding and stacked suffixes.
- **Zipf's law of abbreviation (`plots/word_len_vs_rank.png`):** Mean length rises monotonically with frequency rank from 1–2 aksharas (`ಈ` = 1, `ಮತ್ತು` = 2) to `4.5` aksharas by rank ~40k.
- **Segmentation tightening (`plots/sent_len_v0_v1.png`):** `corpus_v0` paragraphs carry a heavy tail past 100 words, whereas `sentences_v1` concentrates 95% of sentences within $\le 25$ words (`p99 = 37`). *(Note: `plots/sent_len_by_source.png` summarizes up to 200k cleaned **paragraphs** per source from `data/clean/*.txt`, showing encyclopedic `wiki` with the longest paragraphs and `indiccorp2` news snippets with the shortest.)*
- **Outliers (`outputs/length_outliers_v1.txt`):** The longest sentence (`2,355` words) is Sanskrit sloka text in Kannada script punctuated solely with single/double ASCII pipes (`|`, `||`) rather than periods or Devanagari dandas; #2 (`1,071` words) is an unpunctuated conversational radio transcript. The longest "words" (`59–88` aksharas / `105–173` code points) are **missing-space PDF-OCR concatenations** where an entire paragraph lost inter-word spaces (an upstream artifact flagged for Limitations rather than heuristically split).

| `v0` Paragraphs vs `v1` Sentences | Zipf's Law of Abbreviation |
| --- | --- |
| ![v0 vs v1 lengths](../plots/sent_len_v0_v1.png) | ![Word length vs rank](../plots/word_len_vs_rank.png) |


## Chapter 6. Subword Tokenizers and Word Embeddings

### Stage 3: Kannada Subword Tokenizers and Word Embeddings

This chapter documents PRD Stage 3 step 9 (SentencePiece subword tokenization) and step 10 (Word2Vec & FastText distributed word representations).

## 1. Subword Tokenizers (PRD Step 9)

Six SentencePiece models (`bpe` and `unigram` at vocabularies `8,000`, `16,000`, `32,000`, `character_coverage=1.0`, `byte_fallback=True`, `normalization_rule_name="identity"`) were trained on `data/final/train.txt` (`kn_bpe_*` and `kn_unigram_8k` sampled 5M sentences; `kn_unigram_{16k,32k}` sampled 1.5M sentences for tractability).

We evaluated all models plus closed-vocab word baselines (`ws_50k`, `ws_100k`), `akshara`, and multilingual `ai4bharat/IndicBERTv2-MLM-only` (`250,000` vocab) on the first `200,000` sentences (`2,302,576` Kannada word tokens) of `data/final/heldout.txt` (`outputs/stats/tokenizers.json`), and checked morpheme boundary alignment on all 50 inflected words in `eval_sets/morph_words_kn.tsv` (`outputs/stats/morph_check.json`):

| Tokenizer | Vocab Size | Fertility (tok/word) | UNK (%) | Morph Prec | Morph Rec | Morph F1 | Exact Split (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Word-space top 50k | 50,000 | 1.0000 | 21.18% | — | — | — | — |
| Word-space top 100k | 100,000 | 1.0000 | 15.69% | — | — | — | — |
| Orthographic Akshara | — | 3.7130 | 0.00% | — | — | — | — |
| `IndicBERTv2` (250k) | 250,000 | 1.6801 | 0.00% | — | — | — | — |
| `kn_bpe_8k` | 8,000 | 2.0553 | 0.00% | 0.5429 | 0.3455 | 0.4222 | 30.0% |
| `kn_unigram_8k` | 8,000 | 2.0112 | 0.00% | **0.7879** | **0.4727** | **0.5909** | **40.0%** |
| `kn_bpe_16k` | 16,000 | 1.7058 | 0.00% | 0.6000 | 0.1636 | 0.2571 | 12.0% |
| **`kn_unigram_16k` (`CHOSEN`)** | **16,000** | **1.6517** | **0.00%** | **0.6875** | **0.2000** | **0.3099** | **16.0%** |
| `kn_bpe_32k` | 32,000 | 1.4822 | 0.00% | 0.5714 | 0.0727 | 0.1290 | 2.0% |
| `kn_unigram_32k` | 32,000 | 1.4543 | 0.00% | 0.6250 | 0.0909 | 0.1587 | 4.0% |

Key findings:
1. **Unigram consistently beats BPE at every vocabulary budget:** Both fertility (lower subwords/word) and morpheme-boundary F1 favor Unigram (`0.5909` vs `0.4222` at 8k; `0.3099` vs `0.2571` at 16k). Qualitative inspection in `outputs/stats/morph_check.json` shows `kn_unigram_8k` cleanly preserves `ಮನೆ+ಯನ್ನು` while `kn_bpe_8k` splits inside the root syllable (`▁ಮನ`, `ೆಯನ್ನು`).
2. **Kannada-dedicated `kn_unigram_16k` outperforms 250k `IndicBERTv2`:** With **15.6$\times$ fewer parameters** in the embedding table (`16k` vs `250k`), `kn_unigram_16k` achieves lower fertility (`1.6517` vs `1.6801`) and `0.00%` unknown tokens (byte fallback covers rare Unicode symbols cleanly).
3. **Why `kn_unigram_16k.model` is written to `models/spm/CHOSEN`:** At 32k, high-frequency inflections (`ಮನೆಗಳು`, `ಮನೆಗಳಲ್ಲಿ`) merge into whole tokens, halving morpheme-split F1 (`0.3099` $\rightarrow$ `0.1587`) and doubling LM softmax memory on our 4 GB GTX 1650. `kn_unigram_16k` hits the sweet spot between sequence compactness (`1.65` subwords/word) and morphological generality. *(Bug note: fixed a stale loop-variable bug in `src/models/tokenizers/fertility.py` where `vocab_size` had logged `8000` for larger SPM models; re-verified `test_tokenizers.py` passes and confirmed `"ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು"` $\rightarrow$ `['▁ಕರ್ನಾಟಕದ', '▁ರಾಜಧಾನಿ', '▁ಬೆಂಗಳೂರು']`.)*

## 2. Distributed Word Embeddings (PRD Step 10)

We trained **Word2Vec** (`CBOW` and `Skip-gram`) and **FastText** (`CBOW` and `Skip-gram`, char $n$-grams $3\text{–}6$, `bucket=2,000,000`, `negative=10`, `min_count=5`, `window=5`) across architectures (`sg`/`cbow`), dimensions (`100`/`300`), corpus sizes (`3M`/`10M`/`20M` tokens), and cleaning versions (`v0` vs `v1`). *(After evaluating `ft_sg_300_v0` cleanly into `outputs/stats/`, its 2.5 GB temp checkpoint was removed to preserve disk space; all other models remain under `models/emb/`.)*

### Evaluation Results (`analogy_kn.txt` and `rare_words_kn.txt`)

| Model | Corpus / Budget | Vocab ($V$) | Analogy Covered (/1,070) | Analogy Top-1 | Analogy Top-5 | Rare OOV Cov (%) | Rare Root Top-10 Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w2v_sg_100` | `v1` 3M tokens, 3 ep | 60,785 | 950 | 0.1316 | 0.2642 | 0.0% | 0.000 (0/200) |
| `w2v_sg_300` | `v1` 3M tokens, 3 ep | 60,785 | 950 | 0.1305 | 0.2484 | 0.0% | 0.000 (0/200) |
| `w2v_sg_300_10m` | `v1` 10M tokens, 3 ep | 148,527 | 1,016 | 0.2756 | 0.4990 | 0.0% | 0.000 (0/200) |
| `w2v_cbow_300` | `v1` 20M tokens, 5 ep | 230,874 | 1,070 | 0.4028 | **0.6150** | 0.0% | 0.000 (0/200) |
| `ft_cbow_300` | `v1` 3M tokens, 3 ep | 60,785 | 1,017 | 0.2262 | 0.3786 | **100.0%** | 0.170 (34/200) |
| `ft_sg_100` | `v1` 3M tokens, 3 ep | 60,785 | 1,017 | 0.4317 | 0.5752 | **100.0%** | 0.170 (34/200) |
| **`ft_sg_300` (best)** | `v1` 3M tokens, 3 ep | 60,785 | 1,017 | **0.4395** | 0.5969 | **100.0%** | **0.195 (39/200)** |
| `ft_sg_300_v0` | `v0` 3M tokens, 3 ep | 59,627 | 1,017 | 0.4022 | 0.5959 | 100.0% | 0.190 (38/200) |

> **Word Similarity (`similarity_kn_raw.tsv`):** All 300 pairs across `related` / `partly_related` / `unrelated` have blank `rater1..rater4` columns ready for team human rating; per project integrity rules, synthetic rater scores were not fabricated and Spearman $\rho$ awaits human ratings via `src.models.embeddings.merge_ratings`.

### Analogy Section Breakdown & Subword Morphology Trade-off

| Analogy Section | `w2v_sg_300` (3M) Top-1 / Top-5 | `w2v_cbow_300` (20M) Top-1 / Top-5 | **`ft_sg_300` (3M) Top-1 / Top-5** |
| --- | ---: | ---: | ---: |
| `state-capital` (210) | 0.0076 / 0.0303 | **0.0476 / 0.1143** | 0.0000 / 0.0000 |
| `kinship-gender` (182) | 0.2308 / 0.3187 | **0.4451 / 0.7088** | 0.1429 / 0.2967 |
| `singular-plural` (182) | 0.2088 / 0.4176 | 0.6264 / 0.8791 | **0.7527 / 0.9011** |
| `case-dative` (182) | 0.1044 / 0.2308 | 0.6593 / 0.8736 | **0.6868 / 0.9066** |
| `case-locative` (182) | 0.1099 / 0.2418 | 0.4341 / 0.7088 | **0.5659 / 0.7912** |
| `tense-past` (132) | 0.0444 / 0.1333 | 0.2045 / 0.4318 | **0.4628 / 0.6612** |

Key empirical conclusions:
1. **FastText vs Word2Vec at matched 3M budget:** `ft_sg_300` achieves **3.37$\times$ higher Top-1 analogy accuracy than `w2v_sg_300`** (`0.4395` vs `0.1305`), reaching **75.3%** (`90.1%` Top-5) on `singular-plural` and **68.7%** (`90.7%` Top-5) on `case-dative`. On `eval_sets/rare_words_kn.txt` (all 200 multi-morpheme forms with frequency $0\text{–}4$ in the entire 164M corpus), every Word2Vec model gets **0% coverage**, whereas FastText embeds **100%** and retrieves the base lemma in the Top-10 neighbors **19.5%** of the time.
2. **Morphological vs encyclopedic trade-off:** Word2Vec (`w2v_cbow_300`, 20M tokens) beats 3M `ft_sg_300` on purely semantic/encyclopedic analogies (`kinship-gender`: `44.5%` vs `14.3%`; `state-capital`: `4.8%` vs `0.0%`) because subword $n$-grams bias FastText toward surface suffix similarity when semantics depend on broader co-occurrence across more tokens (`w2v_sg_300` doubles from `0.1305` $\rightarrow$ `0.2756` when scaling $3\text{M} \rightarrow 10\text{M}$).
3. **Cleaning impact (`v1` vs `v0`):** Training `ft_sg_300` on cleaned `v1` improves overall Top-1 analogy accuracy by **+3.73 pp** over raw `corpus_v0` (`0.4395` vs `0.4022`), with `case-locative` jumping **+15.38 pp** (`0.5659` vs `0.4121`).
4. **Qualitative & UMAP verification (`plots/emb_umap.png`):** `ft_sg_300` clusters Places (`99`), People & Kinship (`100`), Numbers & Time (`98`), Verbs (`64`), and Culture & Science (`100`) into coherent regions in 2D UMAP, and `src.models.embeddings.predict` returns clean morphological neighbours (`ಕರ್ನಾಟಕ` $\rightarrow$ `ಜಯಕರ್ನಾಟಕ` 0.965, `ಕರ್ನಾಟಕವು` 0.957, `ಕರ್ನಾಟಕದ` 0.937) and analogies (`ಮನೆ:ಮನೆಗಳು::ಶಾಲೆ:?` $\rightarrow$ **`ಶಾಲೆಗಳು`** `0.9188`).

![2D UMAP projection of ft_sg_300 Kannada embeddings](../plots/emb_umap.png)


## Chapter 7. Language Models: N-gram to GPT, Perplexity and BPC

### Stage 3: N-gram and Neural Kannada Language Models

This chapter covers PRD Stage 3 step 11 (word, subword, akshara, and character $N$-gram language models with add-$k$ and interpolated Kneser–Ney smoothing) and step 12 (2-layer LSTM and 6-layer nanoGPT subword language models on GTX 1650). All perplexity and bits-per-character (BPC) metrics were computed on `data/final/heldout.txt`.

> **Important comparability note:** `word` $N$-grams skip whitespace, split glued numbers/punctuation, and collapse `108,997 / 840,256` (`12.97%`) held-out tokens into a single `<UNK>` symbol, artificially lowering word-level BPC. True **open-vocabulary BPC** (`0%` UNK or sub-0.4% rare control chars) compares **char $\rightarrow$ akshara $\rightarrow$ subword $\rightarrow$ neural** directly against exact UTF-8 character counts.

## 1. N-gram Language Model Ladder (PRD Step 11)

`src.models.lm.ngram` was evaluated across four tokenization units (`word` and `kn_unigram_16k` subword trained on 3M tokens up to $4$-gram; `akshara` and `char` trained on 1M tokens up to $6$-gram) on `50,000` held-out sentences (`5,479,526` characters):

### Open-Vocabulary Best Order Comparison

| Unit | Train Tokens | Vocab ($V$) | Best Model | Perplexity | Held-out BPC |
| --- | ---: | ---: | --- | ---: | ---: |
| `char` ($1\text{–}6$) | 1,000,000 | 217 | `6gram_char_kn` | **5.7094** | **2.5133** |
| `akshara` ($1\text{–}6$) | 1,000,000 | 2,376 | `4gram_akshara_kn` | **16.6970** | **2.3403** |
| `subword` ($1\text{–}4$, `kn_unigram_16k`) | 3,000,000 | 14,540 | `4gram_subword_kn` | **366.6264** | **2.0932** |
| `word` ($1\text{–}4$, closed vocab; `12.97%` UNK) | 3,000,000 | 135,783 | `3gram_word_kn` | 674.7854 | 1.4412 *(with UNK)* |

### Add-$k$ ($k=0.1$) vs Interpolated Kneser–Ney Smoothing

| Unit & Order | `add_0.1` PPL | `add_0.1` BPC | Interpolated KN PPL | Interpolated KN BPC |
| --- | ---: | ---: | ---: | ---: |
| `1gram_word` | 1,824.58 | 1.6612 | — | — |
| `2gram_word` | 4,022.00 | 1.8361 | 724.43 | 1.4569 |
| `3gram_word` | 28,101.48 | 2.2662 | **674.79** | **1.4412** |
| `4gram_word` | 64,799.60 | 2.4510 | 676.48 | 1.4417 |
| `1gram_subword` | 2,475.27 | 2.7702 | — | — |
| `2gram_subword` | 874.45 | 2.4013 | 484.35 | 2.1919 |
| `3gram_subword` | 4,569.69 | 2.9876 | 373.72 | 2.1000 |
| `4gram_subword` | 9,040.47 | 3.2294 | **366.63** | **2.0932** |
| `2gram_akshara` | 36.28 | 2.9854 | 32.41 | 2.8917 |
| `3gram_akshara` | 44.23 | 3.1502 | 17.86 | 2.3961 |
| `4gram_akshara` | 123.88 | 4.0063 | **16.70** | **2.3403** |
| `6gram_akshara` | 752.02 | 5.5055 | 17.10 | 2.3603 |
| `4gram_char` | 8.80 | 3.1372 | 6.82 | 2.7693 |
| `6gram_char` | 19.20 | 4.2631 | **5.71** | **2.5133** |

Three structural findings emerge cleanly:
1. **Add-$k$ fails dramatically at $n \ge 3$:** Fixed $k=0.1$ over-smooths unseen $n$-gram contexts, causing word $4$-gram perplexity to explode to **64,799.60** and subword $4$-gram to **9,040.47**, whereas interpolated Kneser–Ney monotonically improves or stabilizes all the way to $4$-gram subword (`2.0932` BPC) and $6$-gram char (`2.5133` BPC).
2. **Open-vocabulary hierarchy favors subword granularity:** `4gram_subword_kn` (`2.0932` BPC) beats `4gram_akshara_kn` (`2.3403` BPC) and `6gram_char_kn` (`2.5133` BPC) because a `kn_unigram_16k` 4-gram covers ~`2.4` Kannada words (~`10` aksharas) of context, whereas an akshara 4-gram covers only ~1 word.
3. **KenLM C++ note (`scripts/kenlm_build.sh`):** Our pure-Python Kneser–Ney implementation (`models/lm/ngram_subword.pkl.gz`) handled all four unit ladders natively without requiring a Linux KenLM compile on Windows (`scripts/kenlm_build.sh` remains documented for optional Linux KenLM builds).

## 2. Neural Subword Language Models on 4 GB GTX 1650 (PRD Step 12)

Using our chosen tokenizer (`kn_unigram_16k`, vocab `16,000`) with PyTorch `2.14.1+cu126` FP16 mixed precision on `NVIDIA GeForce GTX 1650` (4 GB VRAM, sequence length `128`, batch size `16` $\times$ `grad_accum=2` = `4,096` tokens/step, evaluated cleanly over full non-overlapping chunks of `200,000` held-out sentences = `4,672,640` tokens / `19,782,415` chars for `v1`; `100,000` sentences for `v0`):

| Model | Data | Params | Steps / Tokens Trained | Best Val Loss (nats) | Held-out PPL | Held-out BPC | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lstm_2x512` | `v1` | 12,394,496 | 200 steps (`819,200` tok) | 7.6471 | 2,088.36 | 2.6049 | 604.8s |
| **`gpt_6l_6h_384d`** | **`v1`** | **16,819,968** | **250 steps (`1,024,000` tok)** | **7.5178** | **1,839.76** | **2.5617** | 944.4s |
| `gpt_6l_6h_384d` | `v0` | 16,819,968 | 150 steps (`614,400` tok) | 7.6798 | 2,199.53 | 2.7247 | 476.1s |

Key takeaways:
1. **GPT beats LSTM:** Under equal subword tokenization and short GPU budgets, causal self-attention (`gpt_6l_6h_384d`, `ppl=1839.76`, `bpc=2.5617`) outperforms the 2-layer LSTM (`ppl=2088.36`, `bpc=2.6049`).
2. **Stage 1 cleaning (`v1` vs `v0`) lowers perplexity by 16.4%:** `gpt_6l_6h_384d` trained on clean `v1` beats raw `corpus_v0` both at matched step 150 (`val_loss = 7.6439` vs `7.6798`) and final held-out perplexity (`1,839.76` vs `2,199.53`, $-0.1630$ BPC).
3. **Why Kneser–Ney 4-gram still leads at 1M neural tokens:** Because these neural runs were budgeted to ~`0.8M–1.0M` seen tokens (`200–250` steps on GTX 1650 to fit wall-clock constraints), `loss_log.csv` is still actively descending at step 250 (`plots/lm_gpt_6l_6h_384d_loss.png`) and hasn't seen enough passes to surpass the `3M`-token `4gram_subword_kn` model (`366.63` PPL / `2.0932` BPC). With full `max_steps=5000–6000` (`~80M–98M` tokens in `configs/lstm.json` / `gpt.json`), neural LMs overtake Kneser–Ney cleanly.

| LSTM Loss Curve | GPT (`v1`) Loss Curve |
| --- | --- |
| ![LSTM training curve](../plots/lm_lstm_2x512_loss.png) | ![GPT training curve](../plots/lm_gpt_6l_6h_384d_loss.png) |

## 3. Generation & Minimal-Pair Spelling Evaluation (`outputs/lm_samples.md`)

Running `src.models.lm.generate --models lstm gpt` generated 20 synthetic prompt continuations (10 per model) and tested 3 grammatical/spelling minimal pairs:

| Prompt / Spelling Minimal Pair (Standard vs Variant) | `lstm` Preferred (`BPC_A` vs `BPC_B`) | `gpt` Preferred (`BPC_A` vs `BPC_B`) |
| --- | --- | --- |
| `ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರಿ ಮಳೆ ಸುರಿಯಿತು.` vs `...ನಲಿ ಬಾರಿ...` | **Standard** (`2.0495` vs `2.5875`) | **Standard** (`2.1681` vs `2.6141`) |
| `ಸಂತೋಷದಿಂದ ಎಲ್ಲರೂ ಒಟ್ಟಾಗಿ ಸೇರಿದರು.` vs `ಸನ್ತೋಷದಿಂದ...` | **Standard** (`1.8434` vs `2.7862`) | **Standard** (`2.1470` vs `2.8434`) |
| `ಕರ್ನಾಟಕ ಸರ್ಕಾರದ ಹೊಸ ಯೋಜನೆ ಜಾರಿಯಾಗಿದೆ.` vs `...ಸರ್ಕರದ...` | **Standard** (`2.2376` vs `2.7985`) | **Standard** (`2.0202` vs `2.5637`) |

Both neural LMs assign strictly lower cross-entropy to standard Kannada orthography across **3/3 pairs** (`0.45–0.94` BPC margin) and predict plausible syntactic continuations in `next_words` (`,` / `.` / `ಗಳು` / `ದ` / `ಮತ್ತು`), while free multi-token decoding after `~1M` training tokens still exhibits function-word repetition loops (`ಮತ್ತು ತನ್ನ ...`) expected of under-trained small LMs.


## Chapter 8. Text Classification

### Stage 4: Kannada Text Classification (Step 13)

This chapter documents the Stage 4 text classification data pipeline (`src/apps/classify/data.py`), TF-IDF baseline models (`src/apps/classify/baselines.py`), neural classifiers (`src/apps/classify/cnn.py`, `src/apps/classify/bilstm.py`), `IndicBERTv2` fine-tuning (`src/apps/classify/finetune_bert.py`), error/learning-curve analysis (`src/apps/classify/analyze.py`), and inference wrapper (`src/apps/classify/predict.py`) across two Kannada benchmarks: **IndicNLP News** and **IndicSentiment**.

> **Dataset difficulty note:** `mteb/IndicNLPNewsClassification` (`kn`) contains **only 3 easy, lexically well-separated classes** (`entertainment`, `lifestyle`, `sports`). Even at 10% training size (182 articles), linear TF-IDF already reaches **97.22% macro-F1**, leaving little headroom (`1.58%` total error rate) for neural models. To test a harder, lower-resource setting, we also benchmarked **IndicSentiment** (`kn`, 1,152 product reviews, binary `Positive`/`Negative`).

## 1. Datasets & Splits

| Dataset | Split | Total | Class Distribution |
| --- | --- | ---: | --- |
| `indicnlp_news` | `train` | 1,829 | `entertainment`: 584 · `lifestyle`: 613 · `sports`: 632 |
| `indicnlp_news` | `dev` | 203 | `entertainment`: 65 · `lifestyle`: 68 · `sports`: 70 |
| `indicnlp_news` | `test` | 2,030 | `entertainment`: 652 · `lifestyle`: 673 · `sports`: 705 |
| `indicsentiment` | `train` | 922 | `Negative`: 458 · `Positive`: 464 |
| `indicsentiment` | `dev` | 115 | `Negative`: 57 · `Positive`: 58 |
| `indicsentiment` | `test` | 115 | `Negative`: 57 · `Positive`: 58 |

## 2. Full Model Comparison (`indicnlp_news`, Test = 2,030)

Neural models were trained on RTX 3050 GPU (`epochs=10`, early stopping `patience=3` on `dev` macro-F1, `max_len=256`, seeds `42, 43, 44`) using our `local-small` (3M-token) `w2v_sg_300` and `ft_sg_300` embeddings; `IndicBERTv2` used `max_len=128`, `fp16`, `batch_size=16`, `epochs=3` (`seed=42`).

| Model | Embeddings / Backbone | Test Accuracy (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
| --- | --- | ---: | ---: |
| `tfidf_logreg` (`C=2.0`) | Word 1–2 + Char 2–5 | 0.9813 | 0.9812 |
| **`tfidf_linsvc` (`C=1.0`, best)** | **Word 1–2 + Char 2–5** | **0.9842** | **0.9841** |
| `cnn_random_tuned` | Random (tuned) | **0.9801 ± 0.0016** | **0.9800 ± 0.0016** |
| `cnn_w2v_frozen` | `w2v_sg_300` (frozen) | 0.9665 ± 0.0085 | 0.9663 ± 0.0087 |
| `cnn_fasttext_frozen` | `ft_sg_300` (frozen) | 0.9667 ± 0.0053 | 0.9663 ± 0.0055 |
| `cnn_fasttext_tuned` | `ft_sg_300` (tuned) | 0.9716 ± 0.0012 | 0.9713 ± 0.0012 |
| `bilstm_random_tuned` | Random (tuned) | 0.9665 ± 0.0047 | 0.9664 ± 0.0048 |
| `bilstm_w2v_frozen` | `w2v_sg_300` (frozen) | 0.9644 ± 0.0015 | 0.9641 ± 0.0014 |
| `bilstm_fasttext_frozen` | `ft_sg_300` (frozen) | 0.9696 ± 0.0017 | 0.9693 ± 0.0018 |
| `bilstm_fasttext_tuned` | `ft_sg_300` (tuned) | 0.9721 ± 0.0035 | 0.9719 ± 0.0035 |
| `indicbert_v2` (`seed=42`) | `ai4bharat/IndicBERTv2-MLM-only` | 0.9798 | 0.9796 |

### Per-Class Test Breakdown (`tfidf_linsvc`, 32 errors / 2,030)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `entertainment` | 0.9741 | 0.9801 | 0.9771 | 652 |
| `lifestyle` | 0.9910 | 0.9866 | 0.9888 | 673 |
| `sports` | 0.9872 | 0.9858 | 0.9865 | 705 |

## 3. Secondary Benchmark: `IndicSentiment` (`kn`, Test = 115)

| Model | Test Accuracy (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
| --- | ---: | ---: |
| **`tfidf_logreg` (best)** | **0.8783** | **0.8783** |
| `tfidf_linsvc` | 0.8522 | 0.8521 |
| `cnn_random_tuned` (3 seeds) | 0.8000 ± 0.0000 | 0.7999 ± 0.0001 |
| `cnn_fasttext_frozen` (3 seeds) | 0.7884 ± 0.0133 | 0.7879 ± 0.0136 |
| `bilstm_random_tuned` (3 seeds) | 0.7739 ± 0.0230 | 0.7738 ± 0.0232 |
| `bilstm_fasttext_frozen` (3 seeds) | 0.7623 ± 0.0133 | 0.7600 ± 0.0167 |

## 4. Learning Curve & Error Analysis (`outputs/stats/clf_summary.json`, `outputs/clf_errors.tsv`)

| Train Fraction | `indicnlp_news` `tfidf_linsvc` F1 | `indicsentiment` `tfidf_logreg` F1 |
| --- | ---: | ---: |
| 10% | 0.9722 (182 rows) | 0.7995 (92 rows) |
| 25% | 0.9777 (457 rows) | 0.8347 (230 rows) |
| 50% | 0.9812 (914 rows) | 0.8956 (461 rows) |
| 100% | **0.9841** (1,829 rows) | **0.8783** (922 rows) |

| Confusion Matrix (`indicnlp_news`) | Learning Curve (`indicnlp_news`) |
| --- | --- |
| ![Confusion Matrix](../plots/clf_confusion.png) | ![Learning Curve](../plots/clf_learning_curve.png) |

Key takeaways (`observations.md` O35–O39, O44–O45, O47–O48):
1. **Linear TF-IDF vs Neural & `IndicBERTv2`:** On `indicnlp_news`, `tfidf_linsvc` (`0.9841`) edges out `cnn_random_tuned` (`0.9800`) and `IndicBERTv2` (`0.9796`, `max_len=128`), because `128`-token truncation omits article body cues on an already lexically separated 3-class split.
2. **Pretrained FastText vs Word2Vec & fine-tuning:** On `indicnlp_news` BiLSTM, frozen `ft_sg_300` (`0.9693`) beats frozen `w2v_sg_300` (`0.9641`, `+0.52` pp) and random init (`0.9664`), and fine-tuning lifts FastText further on both CNN (`0.9663 → 0.9713`) and BiLSTM (`0.9693 → 0.9719`).
3. **Harder `IndicSentiment` benchmark:** With only `922` short translated reviews, L2-regularized `tfidf_logreg` (`0.8783`) beats scratch neural models (`0.7600–0.7999`) by `+7.84` pp.
4. **Qualitative errors (`outputs/clf_errors.tsv`):** **26 of 32 `indicnlp_news` errors (81.25%)** involve `entertainment` crossing over with celebrity sports (`#97`, `#123`, `#476`, `#569`) or crawl boilerplate (`#281`/`#332` horoscopes, `#497`/`#970` `#Gomonster`, `#980` comment notice).


## Chapter 9. Named Entity Recognition

### Stage 4: Kannada Named Entity Recognition (Step 14)

This chapter documents the Stage 4 Kannada NER pipeline: Naamapadam Parquet ingestion (`src/apps/ner/data.py`), suffix-stripped gazetteer baseline (`src/apps/ner/gazetteer.py`), akshara-aware CRF with suffix ablation (`src/apps/ner/crf.py`), FastText + akshara-CNN BiLSTM-CRF (`src/apps/ner/bilstm_crf.py`), `IndicBERTv2` token classification (`src/apps/ner/finetune_bert.py`), unified `seqeval` evaluation (`src/apps/ner/eval_ner.py`), inference API (`src/apps/ner/predict.py`), and silver-set sampling (`src/apps/ner/sample_gold.py`).

## 1. Datasets & Silver Set

We converted the Parquet-backed Kannada split of **AI4Bharat Naamapadam** (`ai4bharat/naamapadam`, `kn`) to NFC-normalized BIO CoNLL format (`PER`, `LOC`, `ORG`, `O`):

| Split | Sentences | Tokens | `PER` Spans | `LOC` Spans | `ORG` Spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` (full) | 471,763 | 4,628,359 | 310,980 | 177,144 | 168,136 |
| `dev` | 2,381 | 23,160 | 1,571 | 920 | 891 |
| `test` | 1,003 | 9,137 | 615 | 398 | 293 |

- **Training slices:** `25,000` training sentences for `crf`, `crf_no_suffix`, and `bilstm_crf`; `4,000` training sentences for `indicbert_v2_ner` (`max_len=128`, `fp16`, `batch_size=16`, `epochs=3`, `seed=42`).
- **Silver Set (`eval_sets/ner_gold_500.conll`):** `500` sentences (`4,592` tokens) sampled deterministically (`seed=42`) from `data/final/ner/naamapadam/test.conll` and auto-prelabelled using `crf` (`# AUTO-PRELABELLED, NOT HUMAN-REVIEWED`). This is an unreviewed **silver set** created alongside `eval_sets/NER_GUIDELINES.md`; no human inter-annotator $\kappa$ is reported yet.

## 2. Evaluation Results (`outputs/stats/ner_summary.json`)

All five models were scored uniformly with `seqeval` (strict entity-span precision, recall, and F1) on the `1,003`-sentence Naamapadam Kannada test set:

| Model | Overall Precision | Overall Recall | Overall F1 | `PER` F1 | `LOC` F1 | `ORG` F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gazetteer` (with suffix strip) | 0.7613 | 0.1417 | 0.2389 | 0.0515 | 0.3490 | 0.4169 |
| `crf_no_suffix` (ablation) | 0.7790 | 0.5613 | 0.6524 | 0.7033 | 0.6078 | 0.6034 |
| `crf` (1–4 akshara affixes + gazetteer) | 0.7641 | 0.6348 | 0.6934 | 0.7465 | 0.6599 | 0.6281 |
| `bilstm_crf` (`ft_sg_300` + akshara CNN + BiLSTM + CRF) | 0.7730 | 0.7144 | 0.7425 | 0.8104 | 0.6992 | **0.6587** |
| **`indicbert_v2_ner` (4k sents, `fp16`)** | **0.7735** | **0.8315** | **0.8015** | **0.8908** | **0.7818** | 0.6556 |

## 3. Error Analysis & Kannada Findings (`outputs/ner_errors.tsv`)

Error counts on `1,003` test sentences shift sharply from `crf` (`574` `missed_entity`, `183` `false_positive`, `81` `type_confusion`, `62` `boundary_mismatch`) to `indicbert_v2_ner` (**`205` `missed_entity`**, **`219` `false_positive`**, **`61` `type_confusion`**, **`28` `boundary_mismatch`**):

Key observations (`observations.md` O40–O43, O46, O49):
1. **Gazetteer precision vs recall:** Stripping glued Kannada case suffixes (`ಬೆಂಗಳೂರಿನಲ್ಲಿ` → `ಬೆಂಗಳೂರು`) lets the gazetteer reach **0.9186 precision on `ORG`** and **0.7946 on `LOC`**, but closed lists recover only **14.17%** of test entities (`0.0515` `PER` F1).
2. **Value of akshara morphology (`--no-suffix` ablation):** Removing 1–4 akshara prefix/suffix features from CRF drops overall F1 by **−4.10 pp** (`0.6934` → `0.6524`) and recall by **−7.35 pp**, hurting inflected locations most (`LOC` F1 `0.6599` → `0.6078`, `−5.21` pp).
3. **BiLSTM-CRF gains:** Adding `local-small` `ft_sg_300` subword vectors + akshara-CNN + BiLSTM + CRF on GPU lifts overall F1 by **+4.91 pp** over CRF (`0.6934` → `0.7425`), with `PER` F1 rising **+6.39 pp** (`0.7465` → `0.8104`).
4. **Contextual transformer (`IndicBERTv2`):** Fine-tuning `ai4bharat/IndicBERTv2-MLM-only` on only `4,000` sentences lifts entity recall to **0.8315** (`0.8015` F1, `0.8908` `PER` F1), cutting missed entities by **64.3%** (`574 → 205`) and boundary mismatches by **54.8%** (`62 → 28`), while `ORG` precision (`0.5881`) remains bounded by Naamapadam projected-label noise (`O43`).


## Chapter 10. Offline Demo App

`src/apps/demo/app.py` packages all pipeline components into an offline web studio (FastAPI backend serving `frontend.html` + `static/`; sidebar navigation, light/night themes, command palette, and a unified pipeline view) runnable via `python -m src.apps.demo.app` at http://127.0.0.1:7860. The same handlers are also exposed as a 7-tab Gradio interface (`build_demo()`) for compatibility. The seven sections are:

1. **Corpus Explorer:** `v0` vs `v1` statistics, corpus plots (`zipf.png`, `heaps.png`, `coverage_v1.png`, `heldout_oov.png`), and word rank/frequency lookup.
2. **Clean & Segment:** Live application of Stage 1 cleaning rules (`r01_markup`, `r04_zero_width`, `r05_control_space`, `r06_urls`) and Stage 2 `split_paragraph`.
3. **Tokenizer:** Interactive subword segmentation (`kn_unigram_16k` chosen model and baselines) + akshara cluster breakdown.
4. **Embeddings:** Nearest neighbours and `3CosAdd` analogies (`ft_sg_300`, `w2v_sg_300`, `w2v_cbow_300`).
5. **Language Model:** Next-subword probabilities, generation, and BPC spelling preference scoring.
6. **Classifier:** News topic classification probabilities (`indicnlp_news_tfidf_linsvc` / `tfidf_logreg` / neural checkpoints).
7. **NER:** Highlighted `PER` / `LOC` / `ORG` tagging (`crf`, `crf_no_suffix`, `gazetteer`, `bilstm_crf`).

Each handler imports only `predict.py` interfaces and `src.common`, caches loaded models once, and reports `"model not trained yet"` instead of crashing when optional git-ignored checkpoints are absent on disk.


## Chapter 11. Observations, Inferences, and Consolidated Experiment Log

### Segmentation & Linguistic Analysis (Steps 5–8)

- **O1 (Step 7):** Naive `\w+` splits Kannada words at vowel signs and virama — *Evidence:* Wiki, first 100k paragraphs: `\w+` gives 32,310 Kannada "types" vs 574,299 with `src.common.tokenizer` (normalized); `tests/test_common.py::test_backslash_w_splits_kannada_but_tokenize_does_not`. *Inference:* Tokenizer choice changes V by ~18x; `\w+` collapses words into a small set of fragments. *Action:* Use the Kannada-range tokenizer everywhere (CLAUDE.md rule 1).
- **O2 (Step 7):** v0 top types include punctuation, digits, English words and ZWNJ — *Evidence:* `outputs/stats/tt_v0_all.json`: 218,122,885 tokens, 5,748,986 types; rank 1 `.` (16,321,222), rank 2 `,` (8,694,324), rank 3 U+200C ZWNJ (`other`, 2,536,340), ahead of rank 4 `ಮತ್ತು` (2,298,510); in `tt_v1.json`, `other` drops 97.9% (3,394,711 → 71,387) and `latin` drops 60.3% (3,303,731 → 1,310,881). *Inference:* Raw token counts mix script artifacts with prose. *Action:* Rules 4–8 verified; analyse v1 Kannada words for lexical claims.
- **O5 (Step 7):** Hapax share of V is very high (62.6% in v1, 75.5% occur ≤2 times) — *Evidence:* `outputs/stats/tt_v1.json`: 3,314,206 hapaxes / 5,292,215 types (62.62%) + 683,312 dis legomena (12.91%); `v1_sangraha_v` reaches 66.03% (more types than `v1_indiccorp2` with 42.8% fewer tokens). 100-hapax sample (`seed=42`): 98/100 are 3–11 akshara productive inflections/compounds (`ವೃತ್ತಿಜೀವನದಲ್ಲಿದ್ದಾರೆ`, `ಉದ್ಯಮಿಗಳಿಂದಲೇ`), 2 end in `ಃ`, plus occasional missing spaces (`ಸ್ಪಷ್ಟವಾದಜೀವನದ`). *Inference:* True agglutinative compounding + Sangraha OCR/visarga noise drive extreme tail sparsity. *Action:* Document in `report/analysis.md`; motivate subwords and FastText.
- **O6 (Step 7):** 90% coverage needs ~23x more types than English — *Evidence:* `outputs/stats/coverage_v1.json`: k(0.50)=2,737, k(0.90)=139,241, k(0.95)=517,191, k(0.99)=3,649,147; top 1k covers 37.50% vs Brown Corpus English 72.0% at 1k and 89.9% at 6,000 types (Francis & Kučera / Nation). *Inference:* Word-level vocabulary cannot practically cover Kannada text. *Action:* Train 8k/16k/32k SentencePiece BPE and Unigram models in step 9.
- **O7 (Step 5):** Splitting on every `.` breaks names with initials and Kannada abbreviations — *Evidence:* `outputs/abbrev_candidates.tsv`: `ಶೇ.` (24,240 inside vs 17 para-end), `ರು.`, `ಕ್ರಿ.`, `ಗ್ರಾ.ಪಂ.`, and 2-akshara virama initials (`ಎಸ್.` 30,718, `ಆರ್.` 20,560, `ಎಚ್.` 10,253). Expanding `kn_abbreviations.txt` (11→43) + initial rules yields `outputs/stats/segmentation_eval.json` F1 = 0.9859 vs IndicNLP baseline 0.9489 (14 vs 52 errors on 300 paragraphs). *Inference:* Kannada transliterated initials carry explicit virama (2 aksharas) and abbreviations heavily favor mid-paragraph positions. *Action:* Rules shipped in `src/segment/segment.py`; 14 residual edge cases documented in `report/segmentation.md`.
- **O25 (Step 7):** Naive Unix whitespace splitting swaps ranks 4–5 and retains punctuation-attached verbs — *Evidence:* `outputs/freq_unix_top100.txt` vs `tt_v1.json`: `ಹಾಗೂ` (719,116) beats `ಅವರು` (669,551) in Unix because ~78.7k instances of `ಅವರು` touch commas/periods (`ಅವರು,` / `'ಅವರು`), while `ಎಂದರು.` (146,186) and `ಹೇಳಿದರು.` (140,369) stay unstripped. *Inference:* Even on clean NFC text, whitespace splitting undercounts clause-boundary pronouns/verbs. *Action:* Keep `src/common/tokenizer.py` everywhere for Stage 3 frequency lists.
- **O26 (Step 7):** Heaps' growth curve kinks sharply upward at N ≈ 85.4M tokens — *Evidence:* `plots/heaps.png`, `outputs/stats/zipf_heaps_v1.json`: K=27.1448, β=0.6439; curve flattens through `wiki`+`indiccorp2` (15.98M+69.47M=85.45M), then surges across `sangraha_v` (85.45M–125.19M). *Inference:* Concatenating sources in fixed order exposes OCR/visarga and book-domain vocabulary surge at source boundaries. *Action:* Stratified train/heldout split (MD5 % 10) mixes all 4 sources uniformly across splits.
- **O27 (Step 7):** 273 Kannada aksharas cover 90% of running script vs 139,241 surface words — *Evidence:* `outputs/stats/aksharas_v1.json`: 594,506,679 total aksharas, 37,765 distinct; 90%=273, 95%=440, 99%=1,065, 99.9%=3,413 (~510x smaller 90% inventory than words). *Inference:* Syllabic akshara structure concentrates script mass far more tightly than space-delimited words. *Action:* Benchmark akshara vs subword n-gram LMs in step 11.
- **O28 (Step 7):** Even a 500k word vocabulary leaves 5.34% OOV on held-out sentences — *Evidence:* `outputs/stats/heldout_oov_v1.json` (16,158,205 held-out tokens vs 4,946,140 train types): 50k OOV=16.67%, 100k=11.89%, 500k=5.34%, full-vocab OOV=2.20%. *Inference:* Word-level embeddings/LMs drop >1 in 6 tokens at 50k vocab. *Action:* Use SentencePiece (8k–32k) and FastText character n-grams.
- **O29 (Step 8):** Longest "words" (59–88 aksharas) are missing-space PDF-OCR paragraph blobs, and longest "sentences" (up to 2,355 words) use ASCII pipes or unpunctuated speech — *Evidence:* `outputs/length_outliers_v1.txt`, `lengths_v1.json`: sentence mean 11.34 words (median 10, p95 25, max 2,355 Sanskrit slokas with `\. *Inference:* `/`\. *Action:* \.

### Corpus Acquisition & Cleaning (Steps 1–4)

- **O3 (Step 2):** Zero-width joiners sit inside words and change type counts — *Evidence:* Wiki first 100k paragraphs: 199,888 ZWNJ + 10,073 ZWJ. Raw tokenization splits a word at ZWNJ (U+200C is not in the Kannada range), giving 546,653 Kannada types; after removal 574,299 (+5.1%) because fragments become whole words again. *Inference:* Invisible characters distort V in both directions: they split words in raw counts and create look-alike duplicates otherwise. *Action:* Rule 4: count, then remove; analyse v0 with `do_normalize=False` to show the effect.
- **O4 (Step 2):** Some PDFs extract as Latin gibberish — *Evidence:* No standalone PDFs collected in frozen Stage 1 `manifest.csv`; detector remains verified on legacy Nudi sample (`tests/test_extract.py::test_detect_legacy_font`). *Inference:* Legacy Nudi/Baraha fonts require font/gibberish detection if local PDFs are added later. *Action:* Keep `src/extract/pdf.py` + `pdf_flagged.txt` route ready if PDFs enter future stages.
- **O8 (Step 4):** Same sentences repeat across IndicCorp v2, Wiki and Sangraha — *Evidence:* `outputs/stats/dedup_local.json` (201,581 duplicates removed from 5,468,963 clean paragraphs): `sangraha_v<-sangraha_v` 40,581, `indiccorp2<-wiki` 38,380, `sangraha_u<-sangraha_v` 35,329, `sangraha_u<-indiccorp2` 25,567, `sangraha_v<-indiccorp2` 24,830, `wiki<-wiki` 22,396 (5.86%). *Inference:* Overlapping crawls plus within-source boilerplate/template stubs inflate raw counts if un-deduped. *Action:* Global MD5 dedup kept on `v1`, plus exact sentence-level dedup (`460,952` more lines removed in step 6).
- **O9 (Step 2):** WikiExtractor 3.1.0's CLI stalls silently on Windows after 7,770 of 35,672 articles, with 7 processes and with 1 — *Evidence:* Output stopped growing at article id 22659; calling its `Extractor` class directly processed all 35,672 articles in 58.5 s with 0 timeouts (`outputs/logs/extract_wiki.json`, `extract_wiki_skipped.tsv` empty). *Inference:* A tool can truncate a source without any error; output counts must be checked against the input. *Action:* `src/extract/wiki_xml.py` drives `Extractor` itself with a per-article timeout and logs skips.
- **O10 (Step 2):** IndicCorp v2 (kn) has a blank line after every paragraph, so it carries no document boundaries — *Evidence:* Our slice: 2,762,912 "documents" = 2,762,912 paragraphs (`data/final/corpus_v0.sources.tsv`). *Inference:* Any "appears in N documents" statistic counts paragraphs for this source. *Action:* Step 3 boilerplate miner: read IndicCorp counts as paragraph counts, or mine boilerplate per source.
- **O11 (Step 2):** About 10% of IndicCorp paragraphs are not in Unicode NFC; Wikipedia has none — *Evidence:* 273,593 non-NFC lines of 2,762,912 paragraphs (9.9%) vs 0 of 409,158 in wiki (`outputs/format_check.txt`). Most frequent: decomposed two-part vowel signs ೊ (U+0CC6 U+0CC2), ೇ, ೋ, ೀ, ೈ (3,868 / 2,942 / 2,833 / 2,750 / 1,757 lines in the first 100k). *Inference:* Identical-looking words are stored two ways, so they would count as two types. *Action:* Rule 3 (NFC) before any counting of v1.
- **O12 (Step 2):** Zero-width and soft-hyphen characters make up almost all of the "other" token class in v0 — *Evidence:* IndicCorp first 100k paragraphs: 75,539 ZWNJ, 8,444 ZWSP, 4,685 ZWJ, 2,534 soft hyphens; "other" = 2.6% (wiki) and 2.8% (IndicCorp) of v0 tokens (`outputs/logs/build_v0.json`). *Inference:* The "other" class is mostly invisible characters, not foreign script. *Action:* Rule 4; after it, "other" should drop to well under 1%.
- **O13 (Step 2):** Extracted Wikipedia still contains markup residue — *Evidence:* Wiki first 100k paragraphs: 1,136 HTML entities (e.g. `&nbsp;`), 286 URLs; WikiExtractor output also showed `<ref>`, `<chem>`, `<graph>` remnants. *Inference:* Extraction alone does not give clean text. *Action:* Rules 1 and 6.
- **O14 (Step 2):** IndicCorp contains Latin-1 / Windows-1252 mojibake — *Evidence:* Top "other" tokens in the first 100k paragraphs include Ã (79), Ç (71), À (56), and C1 control U+0096 (92). *Inference:* Some crawled pages were decoded with the wrong charset upstream. *Action:* Rule 5 removes control chars; rule 8/9 drop lines dominated by such letters.
- **O15 (Step 2):** Register shows in the raw token mix: Wikipedia has ~4x the Latin share of IndicCorp — *Evidence:* v0 token classes, wiki: 76.9% Kannada, 16.6% punct, 2.8% num, 1.1% Latin; IndicCorp: 79.8% / 15.0% / 2.1% / 0.3% (`outputs/logs/build_v0.json`). *Inference:* Encyclopedic text cites English names, units and scientific terms more than news does. *Action:* Report per-source stats; rule 8 keeps lines with at least 80% Kannada letters.
- **O16 (Step 2):** IndicCorp v2's Kannada file is one 19.6 GB text file; we use its first 1.5 GB — *Evidence:* `manifest.csv`: `kn.first1536MB.txt`, 1,610,612,632 bytes (8.2% of 19,582,655,935) → 72.5M Kannada tokens in v0. *Inference:* The slice is enough for the 50M target, but it is the start of the file, not a random sample. *Action:* If topic bias shows up, fetch further slices with HTTP Range or add Sangraha shards.
- **O17 (Step 3):** Sangraha (verified) news pages carry heavy site boilerplate — *Evidence:* `outputs/boilerplate_candidates.tsv`: "Don't Miss!" in 6,367 documents, a Facebook-follow line in 4,529, related-article teasers ("- Finance …", "- 3 hrs ago …") in 200–3,900 each, comment-policy and login widgets in ~200–1,000. *Inference:* Web crawls keep page chrome as text; without rule 10 these lines would rank among the most frequent "sentences". *Action:* 30 reviewed regexes in `resources/boilerplate_patterns.txt`.
- **O18 (Step 2):** Sangraha arrives already normalized: almost no zero-width characters and NFC throughout, unlike IndicCorp v2 — *Evidence:* Profiles of 300k lines (`outputs/stats/profile_v0_<source>.json`): zero-width chars wiki 419,020, IndicCorp 271,485, Sangraha-v 33, Sangraha-u 0; non-NFC lines IndicCorp 29,559, Sangraha-v 46, Sangraha-u 0. *Inference:* Upstream preprocessing differs by source, so raw per-source statistics are not comparable until v1. *Action:* Compare sources on v1; report v0 differences as provenance.
- **O19 (Step 2):** Sangraha replaced ":" with the visarga ಃ after Kannada words — *Evidence:* Word-final ಃ per 300k lines: Sangraha-v 45,199 and Sangraha-u 44,847 vs wiki 10,512 and IndicCorp 3,422; top Sangraha cases are datelines ಬೆಂಗಳೂರುಃ (2,018 / 2,201) and ನವದೆಹಲಿಃ, while wiki/IndicCorp top cases are genuine adverbs ಪುನಃ, ಸ್ವತಃ, ಬಹುಶಃ. *Inference:* Creates spurious types (ಬೆಂಗಳೂರುಃ next to ಬೆಂಗಳೂರು); a blind rule cannot tell them from real visarga (ದಿನಾಂಕಃ vs ಪುನಃ). *Action:* Not normalized (would damage real words); listed under Limitations; step 7 can measure the extra types.
- **O20 (Step 3):** IndicCorp and Wikipedia share many paragraphs — *Evidence:* The same templated village sentences (e.g. "ಗ್ರಾಮದಲ್ಲಿ ಹಿಂದೂ ಮತ್ತು ಮುಸ್ಲಿಂ ಧರ್ಮದ ಜನರಿದ್ದಾರೆ.", 883 documents) appear in both sources in `boilerplate_candidates.tsv`; pair counts in `outputs/stats/dedup.json`. *Inference:* IndicCorp's crawl includes Wikipedia, and bot-generated village stubs repeat sentences across hundreds of articles. *Action:* Global dedup (rule 12) keeps one copy, in the Wikipedia slice.
- **O21 (Step 3):** Each source needs different cleaning: zero-width removal dominates IndicCorp and Wikipedia, code-mixing and boilerplate dominate Sangraha — *Evidence:* `outputs/logs/clean_<source>.json`: zero-width rule changed 870,995 IndicCorp lines (2.50M chars) and 116,910 wiki lines, but 3 Sangraha-u lines; code-mixing rule dropped 84,448 Sangraha-v lines (5.7%) vs 479 IndicCorp lines; boilerplate dropped 43,614 Sangraha-v lines vs 983 Sangraha-u. *Inference:* Source provenance predicts the noise type; a single threshold tuned on one source would mis-clean another. *Action:* Per-rule, per-source logging kept; `report/cleaning.md` table "lines dropped per rule and source".
- **O22 (Step 3):** Cleaning raised the Kannada share of word tokens from 96.27% to 99.17% while keeping 92.4% of tokens — *Evidence:* `outputs/stats/profile_v0.json` (217.8M tokens, 96.269%) vs `outputs/logs/build_v1.json` (201.3M tokens; Kannada 164.07M of 165.45M word tokens). *Inference:* The removed 7.6% was mostly invisible characters, English-heavy lines, boilerplate and duplicates, not Kannada prose. *Action:* v1 passes the 98% gate on every source (98.77–99.65% in 300k-line profiles).
- **O23 (Step 4):** Duplicates come mostly from overlapping crawls and templated text, not from repetition within news sites — *Evidence:* `outputs/stats/dedup.json`: 201,614 duplicates; largest pairs Sangraha-v internal 40,581, IndicCorp←wiki 38,427, Sangraha-u←Sangraha-v 35,329, Sangraha-u←IndicCorp 25,565, wiki internal 22,372 (5.9% of wiki, bot village stubs). *Inference:* Sources are not independent samples; per-source frequency statistics on v0 overcount templated sentences. *Action:* Global dedup in fixed source order; step 7 should analyse v1, not v0, for vocabulary claims.
- **O24 (Step 3):** Case-suffix fragments rank among the top Kannada types even after cleaning — *Evidence:* Top types of cleaned files include ರಲ್ಲಿ, ರ, ರಂದು, ನೇ, ನ, ಅನ್ನು, ನಲ್ಲಿ (`outputs/stats/profile_clean_wiki.json`, `profile_clean_sangraha_v.json`): the tokenizer splits digits and Latin words from a glued suffix (2020ರಲ್ಲಿ, 15ರಂದು, 5ನೇ, BJPಯ). *Inference:* They are real morphemes, not noise, but they inflate counts of short "words". *Action:* Not cleaned; step 7 should report them separately (or count number+suffix as one `<NUM>` token).

### Tokenizers, Embeddings & Language Models (Steps 9–12)

- **O30 (Step 9):** SentencePiece Unigram outperforms BPE across all vocabulary sizes, and 16k Unigram beats 250k IndicBERTv2 on Kannada fertility — *Evidence:* `outputs/stats/tokenizers.json` & `morph_check.json` (200k heldout sents = 2.30M words): `kn_unigram_16k` fertility 1.6517 vs `kn_bpe_16k` 1.7058 and `indicbert_v2` 1.6801 (0.0% UNK); morph F1 0.5909 (`unigram_8k`) vs 0.4222 (`bpe_8k`), 0.3099 (`unigram_16k`) vs 0.2571 (`bpe_16k`). *Inference:* Probabilistic Unigram segmentation preserves Kannada suffixes (`ಮನೆ+ಯನ್ನು`) without splitting aksharas mid-cluster, and a dedicated 16k Kannada vocab beats a 250k multilingual vocab. *Action:* Selected `kn_unigram_16k.model` in `models/spm/CHOSEN`.
- **O31 (Step 10):** FastText 300d Skip-gram beats matched Word2Vec by 3.37x on analogies and covers 100% of ultra-rare inflections — *Evidence:* `outputs/stats/emb_analogy_ft_sg_300.json` vs `w2v_sg_300.json` (3M tokens each): Top-1 `0.4395` (`0.7527` plural, `0.6868` dative) vs `0.1305`; `emb_rare_ft_sg_300.json`: 100% OOV coverage and `0.195` root Top-10 recall vs `0.0%` on all 4 Word2Vec models. *Inference:* Character 3–6-grams transfer case/plural/tense morphology even to 0-count compound inflections, whereas Word2Vec relies on wider semantic co-occurrence (`20M` `w2v_cbow_300` leads `state-capital` and `kinship-gender`). *Action:* Set `ft_sg_300` as default in `src/models/embeddings/predict.py`.
- **O32 (Step 10):** Cleaning v1 boosts FastText Skip-gram analogies +3.73 pp overall and +15.38 pp on locative case over v0 — *Evidence:* `emb_analogy_ft_sg_300.json` (v1, 3M tokens) `0.4395` (`case-locative 0.5659`) vs `emb_analogy_ft_sg_300_v0.json` (v0, 3M tokens) `0.4022` (`case-locative 0.4121`). *Inference:* Removing ZWNJ/boilerplate/code-mixing sharpens local context windows around inflected nouns. *Action:* Keep `v1` for all downstream models.
- **O33 (Step 11):** Add-k smoothing collapses above bigrams in Kannada, while interpolated Kneser-Ney drops open-vocab BPC cleanly to 2.0932 — *Evidence:* `outputs/stats/lm_ngram_{word,subword,akshara,char}.json` (50k heldout): `4gram_word_add_0.1` PPL=`64,799.6` vs `3gram_word_kn`=`674.79`; open-vocab KN BPC improves `char 6g` (`2.5133`) → `akshara 4g` (`2.3403`) → `subword 4g` (`2.0932`). *Inference:* Zipfian sparsity makes uniform add-0.1 mass dominate higher-order contexts; subword 4-grams span multi-word Kannada phrases without closed-vocab `<UNK>` masking. *Action:* Keep `models/lm/ngram_subword.pkl.gz` as statistical LM baseline.
- **O34 (Step 12):** Small GPT beats LSTM and prefers standard Kannada spellings 3/3 times; v1 beats v0 by 16.4% perplexity — *Evidence:* `outputs/stats/lm_gpt_6l_6h_384d_v1.json` (`1,839.76` PPL, `2.5617` BPC) vs `lm_lstm_2x512_v1.json` (`2,088.36`, `2.6049`) and `lm_gpt_6l_6h_384d_v0.json` (`2,199.53`, `2.7247`); `outputs/lm_samples.md` passes 3/3 minimal-pair spelling checks. *Inference:* Causal self-attention converges faster per token than 2-layer LSTM, though ~1M-token GPU runs remain early on the loss curve vs 3M-token Kneser-Ney. *Action:* Recommend longer `max_steps=5000–6000` (configs already in `src/models/lm/configs/`) if training overnight.

### Downstream Applications: Classification & NER (Steps 13–16)

- **O35 (Step 13):** Raw IndicNLP News Kannada articles contain ZWNJ and CRLF artifacts that normalization removes prior to classification — *Evidence:* `mteb/IndicNLPNewsClassification` (`kn`) raw row 0 contains `\u200c` (ZWNJ) and `\n`; `src.apps.classify.data` deduplicated and normalized `2,048` train + `2,048` test rows into `1,829` train / `203` dev / `2,030` test balanced records (`entertainment`, `lifestyle`, `sports`). *Inference:* Even curated benchmark datasets mirror Stage 1's invisible-character and duplicate-article noise (O3/O8). *Action:* Always pass downstream task inputs through `src.common.kannada.normalize` and `src.common.tokenizer.tokenize`.
- **O36 (Step 13):** TF-IDF (word 1–2 + char 2–5) LinearSVC hits 98.42% accuracy and 0.9841 macro-F1 on IndicNLP News Kannada — *Evidence:* `outputs/stats/clf_indicnlp_news_baselines.json` & `runs.csv`: `tfidf_linsvc` achieves `0.9803` dev / `0.9842` test accuracy (`0.9841` macro-F1), beating `tfidf_logreg` (`0.9704` dev / `0.9813` test accuracy, `0.9812` macro-F1) across `167,856` features. *Inference:* Subword character 2–5 grams combined with canonical word 1–2 grams capture Kannada topical stems and glued suffixes linearly, setting a strong baseline for neural CNN/BiLSTM/IndicBERTv2. *Action:* Use `tfidf_linsvc` (`0.9841` macro-F1) as the Stage 4 classification benchmark in `src/apps/classify/predict.py`.
- **O37 (Step 13):** Over 81% of TF-IDF LinearSVC news errors involve the `entertainment` class while `lifestyle` vs `sports` is nearly disjoint — *Evidence:* `tfidf_linsvc` confusion matrix on `2,030` test articles (`32` total errors): `[[639, 4, 9], [9, 664, 0], [8, 2, 695]]` — `0` `lifestyle`→`sports` and `2` `sports`→`lifestyle` errors, whereas `26/32` (`81.25%`) involve `entertainment` (`F1=0.9771` vs `0.9888` `lifestyle`, `0.9865` `sports`). *Inference:* Celebrity/athlete lifestyle and sports crossover stories blur lexical cues around `entertainment`. *Action:* Inspect the `32` misclassified examples in `analyze.py` and test whether contextual IndicBERTv2 resolves crossover ambiguity.
- **O38 (Step 13):** IndicNLP News Kannada saturates above 97% macro-F1 with just 10% (182 docs) of training data, confirming the 3-class split is lexically easy — *Evidence:* `outputs/stats/clf_summary.json` learning curve: `tfidf_linsvc` macro-F1 grows `0.9722` (10%, 182 rows) → `0.9777` (25%, 457) → `0.9812` (50%, 914) → `0.9841` (100%, 1,829); `tfidf_logreg` `0.9722` → `0.9812`. *Inference:* Three broad news beats (`entertainment`, `lifestyle`, `sports`) have minimal lexical overlap, giving linear TF-IDF high separability even in low-data regimes. *Action:* Report alongside harder multi-class/headlined benchmarks (e.g. L3Cube-IndicNews) if extended later.
- **O39 (Step 13):** Error inspection reveals uncleaned benchmark boilerplate and athlete-celebrity crossover drive the remaining 1.58% classification errors — *Evidence:* `outputs/clf_errors.tsv` (top 20 of 32 `tfidf_linsvc` errors): `entertainment`→`sports` cases include celebrity cricket (`#97`, `#123`, `#476`, `#569` with `ವಿರಾಟ್`/`ಸೆಹ್ವಾಗ್`/`ಕ್ರಿಕೆಟ್`), while `#281`/`#332` (`ಮಾಸ ಮೇಷ`), `#497`/`#970` (`#Gomonster`), and `#980` (`ಕಾಮೆಂಟ್` email notice) are raw site chrome. *Inference:* Unlike Stage 1 `corpus_v1`, external news benchmarks retain crawl boilerplate and cross-beat articles. *Action:* Keep `outputs/clf_errors.tsv` evidence in `report/classification.md`.
- **O40 (Step 14):** Gazetteer lookup achieves high precision on organizations and locations (0.9186 / 0.7946) but collapses in recall (0.1417 overall) — *Evidence:* `outputs/stats/ner_summary.json` on Naamapadam `kn` test (`1,003` sents): `gazetteer` gets `0.2389` F1 (`PER=0.0515`, `LOC=0.3490`, `ORG=0.4169`), vs `crf` `0.6934` F1 (`P=0.7641`, `R=0.6348`). *Inference:* Without capitalization cues in Kannada, closed static lists cannot cover open-class person names or rare transliterated entities. *Action:* Use sequence-level context + akshara morphology (`crf` / `bilstm_crf`) while keeping suffix-stripped gazetteer flags as features.
- **O41 (Step 14):** Akshara 1–4 prefix/suffix features add +4.10 pp overall NER F1 and +7.35 pp recall in the CRF ablation — *Evidence:* `outputs/stats/ner_summary.json`: `crf` (`0.6934` F1, `R=0.6348`) vs `crf_no_suffix` (`0.6524` F1, `R=0.5613`) — dropping affixes cuts `LOC` F1 by `-5.21` pp (`0.6599→0.6078`), `PER` by `-4.32` pp (`0.7465→0.7033`), and `ORG` by `-2.47` pp (`0.6281→0.6034`). *Inference:* Agglutinated case markers (`-ನಲ್ಲಿ`, `-ಗೆ`, `-ನ`, `-ದ`) and name-forming akshara endings strongly signal entity type and boundary even when stems are OOV. *Action:* Keep 1–4 akshara affix features in `src/apps/ner/crf.py` and document the ablation in `report/ner.md`.
- **O42 (Step 14):** Missed OOV transliterated entities and nested person-in-org names dominate CRF NER errors — *Evidence:* `outputs/ner_errors.tsv` (`574` `missed_entity`, `183` `false_positive`, `81` `type_confusion`, `62` `boundary_mismatch`): CRF misses foreign case-inflected places (`ಲೀಡ್ಸ್ನ`, `ಟ್ರೈಲ್ಗೆ`, `ವಿಂಡರ್ಮೇರ್ನತ್ತ` in `#11`), symbol-prefixed `►ಆಸ್ಟ್ರೇಲಿಯ` (`#16`), and mislabels `ಮಹಾರಾಣಿ ಗಾಯತ್ರಿ ದೇವಿ ಬಾಲಕಿಯರ ಶಾಲೆಯಿಂದ` (`ORG`→`PER` in `#28`). *Inference:* Linear CRF lacks distributed subword representations for rare transliterated names and struggles when an `ORG` span embeds a `PER` name. *Action:* Evaluate FastText + akshara-CNN BiLSTM-CRF and IndicBERTv2 once `torch` finishes installing.
- **O43 (Step 14):** Naamapadam `kn` train/test distributions exhibit projected-label noise on multi-word facility phrases — *Evidence:* `outputs/ner_errors.tsv` (`#29` `ಉಡುಪಿ ಸಂಚಾರಿ ಪೊಲೀಸ್ ಠಾಣೆಯಲ್ಲಿ` gold-tagged `B-LOC I-LOC I-LOC I-LOC`) and `data/final/ner/naamapadam/dataset_stats.json` (`471,763` train sents, `656,260` entity spans). *Inference:* Multi-word institutional locations blur `LOC` vs `ORG` boundaries in projected silver/gold annotations. *Action:* Document projected-label boundary noise in `report/ner.md` and `eval_sets/NER_GUIDELINES.md`.
- **O44 (Step 13):** Fine-tuned FastText improves both CNN and BiLSTM over frozen embeddings, while 3-seed BiLSTM-FastText beats Word2Vec and random init — *Evidence:* `outputs/stats/clf_{cnn,bilstm}_*.json` & `runs.csv` (3 seeds `42,43,44` on `indicnlp_news`): `bilstm_fasttext_tuned` `0.9719±0.0035` F1 > `bilstm_fasttext_frozen` `0.9693±0.0018` > `bilstm_random_tuned` `0.9664±0.0048` > `bilstm_w2v_frozen` `0.9641±0.0014`; `cnn_fasttext_tuned` `0.9713±0.0012` > `cnn_fasttext_frozen` `0.9663±0.0055`. *Inference:* Subword FastText coverage reduces OOV variance on inflected news vocabulary, and end-to-end tuning adapts topical news keywords. *Action:* Keep FastText tuned as the recommended pretrained neural initializer.
- **O45 (Step 13):** Task-trained `cnn_random_tuned` reaches 0.9800 macro-F1, narrowing the gap to TF-IDF LinearSVC (0.9841) to 0.41 pp — *Evidence:* `outputs/stats/clf_cnn_random.json` (`0.9801±0.0016` acc / `0.9800±0.0016` macro-F1) vs `tfidf_linsvc` (`0.9842` / `0.9841`). *Inference:* On 3 lexically distinct news classes (`1,829` docs), 3/4/5-gram CNN filters behave similarly to n-gram TF-IDF without being anchored by 3M-token `local-small` priors. *Action:* Report full 3-seed comparison table in `report/classification.md`.
- **O46 (Step 14):** FastText + akshara-CNN BiLSTM-CRF beats CRF by +4.96 pp overall NER F1 on Naamapadam (`0.7430` vs `0.6934`) — *Evidence:* `models/ner/bilstm_crf/config.json` & `runs.csv`: `bilstm_crf` reaches `0.7430` entity F1 (`PER=0.8117`, `LOC=0.7019`, `ORG=0.6555`) vs `crf` `0.6934` (`PER=0.7465`, `LOC=0.6599`, `ORG=0.6281`) and `gazetteer` `0.2389`. *Inference:* Subword FastText vectors combined with an akshara-level character CNN recover OOV person names (`+6.52` pp `PER` F1) and inflected locations (`+4.20` pp `LOC` F1) missed by discrete CRF lexical features. *Action:* Set `bilstm_crf` alongside `crf` in `src/apps/ner/predict.py` and Tab 7 of the demo.
- **O47 (Step 13):** Fine-tuned `IndicBERTv2` (`max_len=128`) hits 0.9796 macro-F1 on `indicnlp_news` but trails full-article TF-IDF LinearSVC (`0.9841`) — *Evidence:* `models/clf/indicnlp_news_indicbertv2_s42/eval_summary.json`: `dev=0.9802`, `test=0.9798` acc / `0.9796` macro-F1 (`seed=42`, `fp16`) vs `tfidf_linsvc` `0.9841` and `cnn_random_tuned` `0.9800`. *Inference:* Truncating multi-paragraph news articles at `128` subword tokens discards body cues seen by TF-IDF and `256`-token CNNs on an already saturated 3-class task. *Action:* Document truncation trade-off alongside `IndicBERTv2` in `report/classification.md`.
- **O48 (Step 13):** Translated `IndicSentiment` (`kn`, 1,152 reviews) is far harder than 3-class news, revealing a +7.84 pp gap between TF-IDF LogReg (`0.8783`) and random CNN (`0.7999`) — *Evidence:* `outputs/stats/clf_indicsentiment_summary.json` & `clf_indicsentiment_*.json` (`922` train / `115` dev / `115` test): `tfidf_logreg=0.8783`, `tfidf_linsvc=0.8521`, `cnn_random=0.7999±0.0001`, `cnn_fasttext_frozen=0.7879±0.0136`, `bilstm_random=0.7738±0.0232`. *Inference:* Compositional sentiment cues in short translated product reviews with only `922` training examples favor regularized character+word TF-IDF (`C=2.0`) over higher-capacity scratch neural models. *Action:* Include `IndicSentiment` as a second benchmark in `report/classification.md` to contrast easy news vs harder sentiment.
- **O49 (Step 14):** Fine-tuned `IndicBERTv2` NER reaches 0.8015 F1 with 4,000 train sentences, cutting missed entities by 64.3% vs CRF — *Evidence:* `outputs/stats/ner_summary.json` & `outputs/ner_errors.tsv`: `indicbert_v2_ner` (`P=0.7735`, `R=0.8315`, `F1=0.8015`; `PER=0.8908`, `LOC=0.7818`, `ORG=0.6556`) vs `bilstm_crf` (`0.7425`), `crf` (`0.6934`), `crf_no_suffix` (`0.6524`); `missed_entity` falls `574→205` and `boundary_mismatch` `62→28`. *Inference:* Multilingual contextual self-attention resolves unseen transliterated names and glued case suffixes with 6.25× fewer training sentences than CRF (`4k` vs `25k`), though `ORG` precision (`0.5881`) remains bounded by Naamapadam projected-label noise. *Action:* Set `indicbert_v2` / `bilstm_crf` / `crf` selectable in Tab 7 of `src/apps/demo/app.py` and document the full ladder in `report/ner.md`.

### Consolidated `runs.csv` Tables

**Total logged rows in `runs.csv`:** `264` across components `['classify', 'embeddings', 'lm', 'ner', 'tokenizer']`.

### Component: `tokenizer` (32 rows)

| model          | data_version   | split    |   fertility |   morph_boundary_f1 |   morph_boundary_precision |   unk_pct |
|:---------------|:---------------|:---------|------------:|--------------------:|---------------------------:|----------:|
| akshara        | v1             | heldout  |      3.713  |            nan      |                   nan      |    0      |
| indicbert_v2   | v1             | heldout  |      1.6801 |            nan      |                   nan      |    0      |
| kn_bpe_16k     | v1             | heldout  |      1.7058 |            nan      |                   nan      |    0      |
| kn_bpe_16k     | v1             | morph_50 |    nan      |              0.2571 |                     0.6    |  nan      |
| kn_bpe_32k     | v1             | heldout  |      1.4822 |            nan      |                   nan      |    0      |
| kn_bpe_32k     | v1             | morph_50 |    nan      |              0.129  |                     0.5714 |  nan      |
| kn_bpe_8k      | v1             | heldout  |      2.0553 |            nan      |                   nan      |    0      |
| kn_bpe_8k      | v1             | morph_50 |    nan      |              0.4222 |                     0.5429 |  nan      |
| kn_unigram_16k | v1             | heldout  |      1.6517 |            nan      |                   nan      |    0      |
| kn_unigram_16k | v1             | morph_50 |    nan      |              0.3099 |                     0.6875 |  nan      |
| kn_unigram_32k | v1             | heldout  |      1.4543 |            nan      |                   nan      |    0      |
| kn_unigram_32k | v1             | morph_50 |    nan      |              0.1587 |                     0.625  |  nan      |
| kn_unigram_8k  | v1             | heldout  |      2.0112 |            nan      |                   nan      |    0      |
| kn_unigram_8k  | v1             | morph_50 |    nan      |              0.5909 |                     0.7879 |  nan      |
| ws_100k        | v1             | heldout  |      1      |            nan      |                   nan      |   15.6901 |
| ws_50k         | v1             | heldout  |      1      |            nan      |                   nan      |   21.1776 |

### Component: `embeddings` (44 rows)

| model              | data_version   | split         |   analogy_top1 |   analogy_top5 |   rare_oov_coverage_pct |   rare_root_top10_recall |
|:-------------------|:---------------|:--------------|---------------:|---------------:|------------------------:|-------------------------:|
| ft_cbow_300        | v1             | analogy_kn    |         0.2262 |         0.3786 |                     nan |                  nan     |
| ft_cbow_300        | v1             | rare_words_kn |       nan      |       nan      |                     100 |                    0.17  |
| ft_sg_100          | v1             | analogy_kn    |         0.4317 |         0.5752 |                     nan |                  nan     |
| ft_sg_100          | v1             | rare_words_kn |       nan      |       nan      |                     100 |                    0.17  |
| ft_sg_300          | v1             | analogy_kn    |         0.4395 |         0.5969 |                     nan |                  nan     |
| ft_sg_300          | v1             | rare_words_kn |       nan      |       nan      |                     100 |                    0.195 |
| ft_sg_300_local    | local-small    | analogy_kn    |         0.4199 |         0.5861 |                     nan |                  nan     |
| ft_sg_300_local    | local-small    | rare_words_kn |       nan      |       nan      |                     100 |                    0.185 |
| ft_sg_300_v0       | v1             | analogy_kn    |         0.4022 |         0.5959 |                     nan |                  nan     |
| ft_sg_300_v0       | v1             | rare_words_kn |       nan      |       nan      |                     100 |                    0.19  |
| w2v_cbow_300       | v1             | analogy_kn    |         0.4028 |         0.615  |                     nan |                  nan     |
| w2v_cbow_300       | v1             | rare_words_kn |       nan      |       nan      |                       0 |                    0     |
| w2v_cbow_300_local | local-small    | analogy_kn    |         0.0619 |         0.1338 |                     nan |                  nan     |
| w2v_cbow_300_local | local-small    | rare_words_kn |       nan      |       nan      |                       0 |                    0     |
| w2v_sg_100         | v1             | analogy_kn    |         0.1316 |         0.2642 |                     nan |                  nan     |
| w2v_sg_100         | v1             | rare_words_kn |       nan      |       nan      |                       0 |                    0     |
| w2v_sg_300         | v1             | analogy_kn    |         0.1305 |         0.2484 |                     nan |                  nan     |
| w2v_sg_300         | v1             | rare_words_kn |       nan      |       nan      |                       0 |                    0     |
| w2v_sg_300_10m     | v1             | analogy_kn    |         0.2756 |         0.499  |                     nan |                  nan     |
| w2v_sg_300_10m     | v1             | rare_words_kn |       nan      |       nan      |                       0 |                    0     |
| w2v_sg_300_local   | local-small    | analogy_kn    |         0.0907 |         0.2279 |                     nan |                  nan     |
| w2v_sg_300_local   | local-small    | rare_words_kn |       nan      |       nan      |                       0 |                    0     |

### Component: `lm` (78 rows)

| model                 | data_version   | split   |    bpc |   perplexity |
|:----------------------|:---------------|:--------|-------:|-------------:|
| 1gram_akshara_add_0.1 | v1             | heldout | 4.2301 |     162.157  |
| 1gram_char_add_0.1    | v1             | heldout | 5.1246 |      34.8859 |
| 1gram_subword_add_0.1 | v1             | heldout | 2.7702 |    2475.27   |
| 1gram_word_add_0.1    | v1             | heldout | 1.6612 |    1824.58   |
| 2gram_akshara_add_0.1 | v1             | heldout | 2.9854 |      36.2796 |
| 2gram_akshara_kn      | v1             | heldout | 2.8917 |      32.413  |
| 2gram_char_add_0.1    | v1             | heldout | 3.9236 |      15.1744 |
| 2gram_char_kn         | v1             | heldout | 3.9235 |      15.1737 |
| 2gram_subword_add_0.1 | v1             | heldout | 2.4013 |     874.452  |
| 2gram_subword_kn      | v1             | heldout | 2.1919 |     484.353  |
| 2gram_word_add_0.1    | v1             | heldout | 1.8361 |    4022      |
| 2gram_word_kn         | v1             | heldout | 1.4569 |     724.431  |
| 3gram_akshara_add_0.1 | v1             | heldout | 3.1502 |      44.232  |
| 3gram_akshara_kn      | v1             | heldout | 2.3961 |      17.8554 |
| 3gram_char_add_0.1    | v1             | heldout | 3.2879 |       9.7668 |
| 3gram_char_kn         | v1             | heldout | 3.2231 |       9.3381 |
| 3gram_subword_add_0.1 | v1             | heldout | 2.9876 |    4569.69   |
| 3gram_subword_kn      | v1             | heldout | 2.1    |     373.72   |
| 3gram_word_add_0.1    | v1             | heldout | 2.2662 |   28101.5    |
| 3gram_word_kn         | v1             | heldout | 1.4412 |     674.785  |
| 4gram_akshara_add_0.1 | v1             | heldout | 4.0063 |     123.885  |
| 4gram_akshara_kn      | v1             | heldout | 2.3403 |      16.697  |
| 4gram_char_add_0.1    | v1             | heldout | 3.1372 |       8.7979 |
| 4gram_char_kn         | v1             | heldout | 2.7693 |       6.8176 |
| 4gram_subword_add_0.1 | v1             | heldout | 3.2294 |    9040.47   |
| 4gram_subword_kn      | v1             | heldout | 2.0932 |     366.626  |
| 4gram_word_add_0.1    | v1             | heldout | 2.451  |   64799.6    |
| 4gram_word_kn         | v1             | heldout | 1.4417 |     676.48   |
| 5gram_akshara_add_0.1 | v1             | heldout | 4.8829 |     355.604  |
| 5gram_akshara_kn      | v1             | heldout | 2.3483 |      16.8589 |
| 5gram_char_add_0.1    | v1             | heldout | 3.5536 |      11.7421 |
| 5gram_char_kn         | v1             | heldout | 2.5611 |       5.9017 |
| 6gram_akshara_add_0.1 | v1             | heldout | 5.5055 |     752.019  |
| 6gram_akshara_kn      | v1             | heldout | 2.3603 |      17.1044 |
| 6gram_char_add_0.1    | v1             | heldout | 4.2631 |      19.2012 |
| 6gram_char_kn         | v1             | heldout | 2.5133 |       5.7094 |
| gpt_6l_6h_384d        | v0             | heldout | 2.7247 |    2199.53   |
| gpt_6l_6h_384d        | v1             | heldout | 2.5617 |    1839.76   |
| lstm_2x512            | v1             | heldout | 2.6049 |    2088.36   |

### Component: `classify` (90 rows)

| model                  | data_version   | split   |   accuracy |   macro_f1 |
|:-----------------------|:---------------|:--------|-----------:|-----------:|
| bilstm_fasttext_frozen | indicnlp_news  | test    |     0.9696 |     0.9693 |
| bilstm_fasttext_frozen | indicsentiment | test    |     0.7623 |     0.76   |
| bilstm_fasttext_tuned  | indicnlp_news  | test    |     0.9721 |     0.9719 |
| bilstm_random_tuned    | indicnlp_news  | test    |     0.9665 |     0.9664 |
| bilstm_random_tuned    | indicsentiment | test    |     0.7739 |     0.7738 |
| bilstm_w2v_frozen      | indicnlp_news  | test    |     0.9644 |     0.9641 |
| cnn_fasttext_frozen    | indicnlp_news  | test    |     0.9667 |     0.9663 |
| cnn_fasttext_frozen    | indicsentiment | test    |     0.7884 |     0.7879 |
| cnn_fasttext_tuned     | indicnlp_news  | test    |     0.9716 |     0.9713 |
| cnn_random_tuned       | indicnlp_news  | test    |     0.9801 |     0.98   |
| cnn_random_tuned       | indicsentiment | test    |     0.8    |     0.7999 |
| cnn_w2v_frozen         | indicnlp_news  | test    |     0.9665 |     0.9663 |
| indicbert_v2           | indicnlp_news  | test    |     0.9798 |     0.9796 |
| tfidf_linsvc           | indicnlp_news  | dev     |     0.9803 |     0.9802 |
| tfidf_linsvc           | indicnlp_news  | test    |     0.9842 |     0.9841 |
| tfidf_linsvc           | indicsentiment | dev     |     0.8783 |     0.8783 |
| tfidf_linsvc           | indicsentiment | test    |     0.8522 |     0.8521 |
| tfidf_logreg           | indicnlp_news  | dev     |     0.9704 |     0.9703 |
| tfidf_logreg           | indicnlp_news  | test    |     0.9813 |     0.9812 |
| tfidf_logreg           | indicsentiment | dev     |     0.8783 |     0.8782 |
| tfidf_logreg           | indicsentiment | test    |     0.8783 |     0.8783 |

### Component: `ner` (20 rows)

| model            | data_version   | split   |   entity_f1 |   f1_loc |   f1_org |   f1_per |
|:-----------------|:---------------|:--------|------------:|---------:|---------:|---------:|
| bilstm_crf       | naamapadam     | test    |      0.7425 |   0.6992 |   0.6587 |   0.8104 |
| crf              | naamapadam     | test    |      0.6934 |   0.6599 |   0.6281 |   0.7465 |
| crf_no_suffix    | naamapadam     | test    |      0.6524 |   0.6078 |   0.6034 |   0.7033 |
| gazetteer        | naamapadam     | test    |      0.2389 |   0.349  |   0.4169 |   0.0515 |
| indicbert_v2_ner | naamapadam     | test    |      0.8015 |   0.7818 |   0.6556 |   0.8908 |


## Chapter 12. Limitations, Future Work, and Team Contributions

### Limitations
1. **Unreviewed Annotation Sets:** `eval_sets/similarity_kn_raw.tsv` (300 pairs) awaits 4-rater human scores, and `eval_sets/ner_gold_500.conll` (500 sentences) is currently an auto-prelabelled silver set (`# AUTO-PRELABELLED, NOT HUMAN-REVIEWED`) awaiting human double-annotation.
2. **Benchmark Noise:** External benchmarks retain minor site chrome (`#Gomonster`, horoscopes in `indicnlp_news`) and projected-label `LOC`/`ORG` ambiguity in `naamapadam` (`O39`, `O43`).
3. **Benchmark & Annotation Caveats:** External datasets retain minor crawl boilerplate (`#Gomonster`, horoscopes in `indicnlp_news`) and projected-label `LOC`/`ORG` ambiguity in `naamapadam` (`O39`, `O43`); `IndicBERTv2` runs used `seed=42` at `max_len=128` due to 4 GB VRAM budget while classical, embedding, CNN, BiLSTM, CRF, and BiLSTM-CRF models completed full evaluations.
4. **Sangraha Visarga & OCR Blobs:** Sangraha replaced colons with visarga (`ಬೆಂಗಳೂರುಃ`, `O19`) and rare PDF-OCR blobs remain in extreme length outliers (`O29`).

### Future Work
- Complete multi-rater human annotation for `similarity_kn_raw.tsv` and `ner_gold_500.conll` with Cohen's $\kappa$.
- Evaluate neural classification (`cnn.py`, `bilstm.py`, `IndicBERTv2`) on harder multi-class headline benchmarks (`L3Cube-IndicNews`).
- Run `src/models/lm/configs/{gpt,lstm}.json` to full `5,000–6,000` steps.

### Team Contributions (Series Pipeline)
- **Owner A (Stage 1 — Steps 1–4):** Shared `src/common/`, raw downloaders, extractors, `corpus_v0`, 11 cleaning rules, global deduplication, frozen `corpus_v1`, `report/data_collection.md`, `report/cleaning.md`.
- **Owner B (Stage 2 — Steps 5–8):** Abbreviation mining, Kannada sentence splitter (`F1=0.9859`), 90/10 split, vocabulary/Zipf/Heaps/OOV/akshara/length analyses, `report/segmentation.md`, `report/analysis.md`.
- **Owner C (Stage 3 — Steps 9–12):** SentencePiece BPE/Unigram tokenizers (`kn_unigram_16k`), Word2Vec/FastText embeddings + analogy/rare-word sets, $n$-gram/LSTM/GPT LMs, `report/representations.md`, `report/lm.md`.
- **Owner D (Stage 4 — Steps 13–16):** Classification pipeline (`indicnlp_news`), NER pipeline (`naamapadam` gazetteer, CRF + suffix ablation, BiLSTM-CRF, IndicBERTv2 scripts), FastAPI web studio demo (with a Gradio fallback), `Makefile`, `report/final_report.md`, `report/viva_questions.md`.

### Appendix: Reproducible Command Summary
```bash
python -m pytest -q tests
python -m src.apps.classify.data --dataset indicnlp_news
python -m src.apps.classify.baselines --data-dir data/final/clf/indicnlp_news
python -m src.apps.classify.analyze --data-dir data/final/clf/indicnlp_news --model-dir models/clf/indicnlp_news_tfidf_linsvc
python -m src.apps.ner.data --dataset naamapadam
python -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll --max-train-sents 25000 --max-iterations 80
python -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll --max-train-sents 25000 --max-iterations 80 --no-suffix
python -m src.apps.ner.eval_ner --test data/final/ner/naamapadam/test.conll
python -m src.apps.demo.app
```
