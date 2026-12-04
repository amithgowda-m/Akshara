# Akshara — Viva Questions & Evidence-Backed Answers (Step 16)

1. **Why does Python's `re` `\w+` fail on Kannada text?**
   `re`'s `\w` excludes Unicode combining marks (`Mn`, `Mc`), so vowel signs (`ಾ, ಿ, ೀ...`) and the virama (`್`, U+0CCD) split Kannada words into fragments (`O1`: `\w+` yields 32,310 types vs 574,299 with `src.common.tokenizer` on 100k Wiki paragraphs).
2. **Why did we build both `corpus_v0.txt` and `corpus_v1.txt`?**
   `v0` is raw extracted text (217.8M tokens, 96.27% Kannada word share) and `v1` is cleaned + globally deduplicated text (201.3M tokens, 99.17% Kannada word share, 0 exact duplicates). Comparing them quantifies what each cleaning rule removed (`O2`, `O22`).
3. **What was the single largest invisible-character noise source in `v0`?**
   Zero-width characters (`U+200C` ZWNJ alone ranked #3 overall in `tt_v0_all.json` with 2,536,340 occurrences, ahead of `ಮತ್ತು` at 2,298,510). Removing them in Rule 4 dropped the `other` class by 97.9% (`O2`, `O3`, `O12`).
4. **Why did Unicode NFC normalization matter?**
   About 9.9% of IndicCorp v2 paragraphs (273,593 of 2,762,912) contained decomposed two-part vowel signs like `ೊ` (`U+0CC6 U+0CC2`), which would otherwise create duplicate word types (`O11`).
5. **Why did we keep `ಃ` (visarga) in Sangraha instead of blindly normalizing it?**
   Sangraha replaced `:` with `ಃ` in datelines (`ಬೆಂಗಳೂರುಃ`, 2,018 times/300k lines), but real Kannada adverbs (`ಪುನಃ`, `ಸ್ವತಃ`, `ಬಹುಶಃ`) end in `ಃ`; blind stripping would corrupt genuine words (`O19`).
6. **How did global deduplication work across sources?**
   We hashed normalized paragraphs with 8-byte MD5 prefixes in fixed source priority order (`wiki`, `indiccorp2`, `sangraha_v`, `sangraha_u`), removing 201,614 exact duplicate paragraphs (`O8`, `O23`).
7. **Why can't Kannada sentence segmentation use capitalization cues?**
   Kannada is a unicameral abugida with no upper/lower case. Instead, `src/segment/segment.py` uses punctuation (`. ? ! । ॥`), mined abbreviations (`resources/kn_abbreviations.txt`, 43 entries), 1–2 akshara virama initials (`ಎಸ್.`, `ಎಚ್.ಡಿ.`), and decimal guards (`O7`).
8. **How well did our sentence splitter perform compared to IndicNLP?**
   On the 300-paragraph gold set (`gold/segmentation_gold.txt`), our splitter achieved **0.9859 F1** (14 errors) vs IndicNLP's **0.9489 F1** (52 errors) (`O7`).
9. **How was `train.txt` / `heldout.txt` split, and why?**
   Deterministically via `int(md5(sentence).hexdigest(), 16) % 10 == 0` → `heldout.txt` (1,425,294 sentences = 10.00%; 12,829,824 train), mixing all 4 sources uniformly across splits (`O26`).
10. **What does the 62.62% hapax legomena share in `v1` tell us?**
    3,314,206 of 5,292,215 types appear only once (`75.5%` appear $\le 2$ times). Sampling 100 hapaxes confirmed 98/100 are productive agglutinative inflections/compounds (`O5`).
11. **How many word types are needed for 90% token coverage in Kannada vs English?**
    `139,241` types for 90% (`517,191` for 95%, `3,649,147` for 99%) vs ~`6,000` in Brown Corpus English (~23× larger) (`O6`).
12. **What do our Zipf and Heaps fits show?**
    `zipf_heaps_v1.json` gives Zipf slope `-0.9085` ($R^2 = 0.9922$) and Heaps $\beta = 0.6439$ ($K = 27.14$), reflecting high agglutinative vocabulary growth (`O26`).
13. **Why measure word length in aksharas instead of Unicode code points?**
    A single visible Kannada akshara (e.g. `ಕ್ಷ್ಮೀ`) spans multiple code points. Mean word token length is `3.62` aksharas vs `7.07` code points (`O29`), and just `273` aksharas cover 90% of running script (`O27`).
14. **Why did we select `kn_unigram_16k` over BPE and 32k Unigram?**
    `kn_unigram_16k` beats `kn_bpe_16k` and 250k `IndicBERTv2` on held-out fertility (`1.6517` vs `1.7058` and `1.6801`) with `0.0%` UNK, doubles morpheme F1 over `32k` (`0.3099` vs `0.1587`), and keeps the LM softmax compact for 4 GB GPUs (`O30`).
15. **Why does FastText beat Word2Vec on Kannada analogies and rare words?**
    Character 3–6-grams transfer case/plural/tense suffixes even to 0-count words (`O31`): Stage 3 `ft_sg_300` achieves `0.4395` analogy Top-1 (`0.7527` plural) and `100%` OOV coverage (`0.195` root Top-10 recall vs `0.0` for Word2Vec). Locally rebuilt `ft_sg_300` (`local-small`, 3M tokens) reproduced `0.4199` Top-1 and `0.185` recall.
16. **How did Stage 1 cleaning (`v1` vs `v0`) affect downstream embeddings and LMs?**
    `ft_sg_300` gained `+3.73` pp analogy accuracy (`+15.38` pp on `case-locative`, `O32`), and `gpt_6l_6h_384d` reduced held-out perplexity by `16.4%` (`2,199.53 → 1,839.76`, `O34`).
17. **Why compare language models with Bits Per Character (BPC) instead of perplexity?**
    Perplexity depends on token vocabulary granularity (`char`, `akshara`, `subword`, `word`). BPC normalizes total cross-entropy bits by exact UTF-8 character count (`O33`).
18. **Why did add-$k$ smoothing fail on higher-order Kannada $n$-grams while Kneser–Ney succeeded?**
    Uniform `add-0.1` mass overwhelms sparse contexts at $n \ge 3$ (`4gram_word_add_0.1` PPL=`64,799.6`), whereas interpolated Kneser–Ney backs off cleanly to lower orders (`4gram_subword_kn` achieves `2.0932` BPC, `O33`).
19. **How did small GPT compare to LSTM on the 4 GB GPU?**
    `gpt_6l_6h_384d` (`16.8M` params) beat 2-layer LSTM (`12.4M` params) at `1,839.76` vs `2,088.36` PPL (`2.5617` vs `2.6049` BPC) and preferred standard Kannada spellings `3/3` times (`O34`).
20. **Why did TF-IDF LinearSVC reach 98.42% accuracy on IndicNLP News Kannada?**
    `mteb/IndicNLPNewsClassification` (`kn`) has 3 lexically distinct beats (`entertainment`, `lifestyle`, `sports`), and `FeatureUnion` over canonical word 1–2 grams + `char_wb` 2–5 grams captures both stems and suffixes (`O36`, `O38`).
21. **What does the IndicNLP News learning curve prove?**
    Even with 10% of training data (`182` articles), TF-IDF LinearSVC already reaches `0.9722` macro-F1 (`100%` = `0.9841`), confirming the 3-class task is lexically easy (`O38`).
22. **What caused the 32 classification errors out of 2,030 test articles?**
    26/32 errors (`81.25%`) involve `entertainment` crossing over with celebrity sports/lifestyle stories (e.g., Virat Kohli, Virender Sehwag) plus residual crawl boilerplate (`#Gomonster`, horoscopes, comment notices) (`O37`, `O39`).
23. **Why does Kannada NER require stripping glued case suffixes in the gazetteer?**
    Case markers glue directly onto entity tokens (`ಬೆಂಗಳೂರಿನಲ್ಲಿ`, `ಮೈಸೂರಿಗೆ`). Stripping suffixes + restoring `-ಉ` stems lets our gazetteer reach `0.9186` `ORG` precision and `0.7946` `LOC` precision (`O40`).
24. **Why is a gazetteer alone insufficient for Kannada NER?**
    Closed lists only recall `14.17%` of entities (`0.2389` overall F1, `0.0515` `PER` F1) because open-class person names and transliterated entities lack capitalization cues (`O40`).
25. **What did the CRF `--no-suffix` ablation prove?**
    Removing 1–4 akshara prefix/suffix features dropped Naamapadam CRF test F1 by **−4.10 pp** (`0.6934 → 0.6524`) and recall by **−7.35 pp** (`0.6348 → 0.5613`), hitting inflected locations hardest (`−5.21` pp `LOC` F1) (`O41`).
26. **What are the top CRF NER error types in `outputs/ner_errors.tsv`?**
    `missed_entity` (`574`), `false_positive` (`183`), `type_confusion` (`81`), and `boundary_mismatch` (`62`), driven by OOV transliterated names (`ಲೀಡ್ಸ್ನ`), symbol-prefixed tokens (`►ಆಸ್ಟ್ರೇಲಿಯ`), and `PER`-inside-`ORG` school names (`O42`).
27. **Why is `eval_sets/ner_gold_500.conll` labeled as a silver set?**
    It was sampled (`500` sentences, `4,592` tokens, `seed=42`) and auto-prelabelled by our CRF model (`# AUTO-PRELABELLED, NOT HUMAN-REVIEWED`) prior to human double-annotation, so no human $\kappa$ is reported.
28. **How does the offline web demo (`src/apps/demo/app.py`, FastAPI) avoid crashing when models are missing?**
    Each `predict.py` checks for saved artifacts, prints `"model not trained yet"`, and returns an empty result while the UI displays a graceful status message in every section.
29. **How do we ensure reproducibility across the whole pipeline?**
    Fixed `seed=42`, deterministic MD5 splits, `StageLog` JSON audits in `outputs/logs/`, `runs.csv` metric logging, `Makefile` targets (`step1`–`step16`), and automated `pytest` tests (`tests/`).
30. **What are the key limitations and next steps?**
    Stage 4 neural models (`cnn.py`, `bilstm.py`, `bilstm_crf.py`, `finetune_bert.py`) are ready in code and awaiting `torch` GPU runs; external datasets retain mild boilerplate/projected-label noise (`O39`, `O43`); and `eval_sets/similarity_kn_raw.tsv` & `ner_gold_500.conll` await multi-rater human annotation.
