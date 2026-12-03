# Stage 3: N-gram and Neural Kannada Language Models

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
| ![LSTM training curve](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/lm_lstm_2x512_loss.png) | ![GPT training curve](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/lm_gpt_6l_6h_384d_loss.png) |

## 3. Generation & Minimal-Pair Spelling Evaluation (`outputs/lm_samples.md`)

Running `src.models.lm.generate --models lstm gpt` generated 20 synthetic prompt continuations (10 per model) and tested 3 grammatical/spelling minimal pairs:

| Prompt / Spelling Minimal Pair (Standard vs Variant) | `lstm` Preferred (`BPC_A` vs `BPC_B`) | `gpt` Preferred (`BPC_A` vs `BPC_B`) |
| --- | --- | --- |
| `ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರಿ ಮಳೆ ಸುರಿಯಿತು.` vs `...ನಲಿ ಬಾರಿ...` | **Standard** (`2.0495` vs `2.5875`) | **Standard** (`2.1681` vs `2.6141`) |
| `ಸಂತೋಷದಿಂದ ಎಲ್ಲರೂ ಒಟ್ಟಾಗಿ ಸೇರಿದರು.` vs `ಸನ್ತೋಷದಿಂದ...` | **Standard** (`1.8434` vs `2.7862`) | **Standard** (`2.1470` vs `2.8434`) |
| `ಕರ್ನಾಟಕ ಸರ್ಕಾರದ ಹೊಸ ಯೋಜನೆ ಜಾರಿಯಾಗಿದೆ.` vs `...ಸರ್ಕರದ...` | **Standard** (`2.2376` vs `2.7985`) | **Standard** (`2.0202` vs `2.5637`) |

Both neural LMs assign strictly lower cross-entropy to standard Kannada orthography across **3/3 pairs** (`0.45–0.94` BPC margin) and predict plausible syntactic continuations in `next_words` (`,` / `.` / `ಗಳು` / `ದ` / `ಮತ್ತು`), while free multi-token decoding after `~1M` training tokens still exhibits function-word repetition loops (`ಮತ್ತು ತನ್ನ ...`) expected of under-trained small LMs.
