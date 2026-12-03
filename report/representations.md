# Stage 3: Kannada Subword Tokenizers and Word Embeddings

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

![2D UMAP projection of ft_sg_300 Kannada embeddings](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/emb_umap.png)
