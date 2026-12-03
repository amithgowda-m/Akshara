# Akshara Stage 4 Autonomous Task Tracker

- [x] **A. PyTorch CUDA Setup:** Installed `torch-2.6.0+cu124` on D: caches (`RTX 3050 Laptop GPU`, `cuda=True`).
- [x] **B. Light Installs & Tests:** Installed `gensim`, `sentencepiece`, `sklearn-crfsuite`, `seqeval`, `umap-learn`, `gradio`; full `pytest -q tests` passes.
- [x] **C. Step 13 Error Analysis:** Built `src/apps/classify/analyze.py`, generated `plots/clf_confusion.png`, `plots/clf_learning_curve.png`, `outputs/clf_errors.tsv`, `outputs/stats/clf_summary.json`, updated `report/classification.md` and `observations.md`.
- [x] **D. Step 14 NER (CPU):** Downloaded `ai4bharat/naamapadam` (`kn`), evaluated `gazetteer`, `crf`, `crf_no_suffix`, built `eval_ner.py`, `predict.py`, `sample_gold.py` (`eval_sets/ner_gold_500.conll` silver set), `NER_GUIDELINES.md`, `report/ner.md`, `tests/test_ner.py`.
- [x] **E1. Local Embeddings & Neural Classifiers / BiLSTM-CRF:** Trained `local-small` `w2v_sg_300`, `w2v_cbow_300`, `ft_sg_300`; trained 3-seed GPU `cnn.py` & `bilstm.py` (`random`, `w2v`, `fasttext`); trained GPU `bilstm_crf.py`.
- [x] **E2. IndicBERTv2 Classification (`src/apps/classify/finetune_bert.py`):** Installed `transformers-5.25.1` and fine-tuned on `indicnlp_news` (`seed=42`, `0.9798` acc / `0.9796` macro-F1).
- [x] **E3. IndicBERTv2 NER (`src/apps/ner/finetune_bert.py`) & Unified Eval:** Fine-tuned `IndicBERTv2` on `4,000` Naamapadam `kn` sents (`0.8015` entity F1; `PER=0.8908`, `LOC=0.7818`, `ORG=0.6556`); unified `eval_ner.py` across all 5 NER models (`outputs/stats/ner_summary.json`).
- [x] **E4. Secondary Classification Dataset (`IndicSentiment`):** Downloaded `ai4bharat/IndicSentiment` (`kn`), ran TF-IDF baselines (`0.8783` macro-F1), 3-seed CNN & BiLSTM, and error analysis (`plots/clf_indicsentiment_*.png`).
- [x] **F1. Demo App Verification (`src/apps/demo/app.py`):** Built & verified all 7 tabs with `gradio-6.33.0`, trained local `ngram_subword` LM for Tab 5, and wired `indicbert_v2` / `bilstm_crf` / `cnn` / `bilstm` selectors.
- [x] **F2. Final Report, Tests, & Final Push:** Refreshed `report/classification.md`, `report/ner.md`, `observations.md`, `report/final_report.md`, `TASKS.md`, verified full `pytest -q tests`, and pushed to `origin stage4-apps-delivery`.
