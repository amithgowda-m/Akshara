PYTHON ?= .venv/Scripts/python.exe
PY ?= $(PYTHON)

.PHONY: all test step1 step2 step3 step4 step5 step6 step7 step8 step9 step10 step11 step12 step13 step14 step15 step16 demo

all: step2 step3 step4 step5 step6 step7 step8 step9 step10 step11 step12 step13 step14 step16

test:
	$(PY) -m pytest -q tests

step1: test

step2:
	$(PY) -m src.download.all --sources wiki indiccorp2 --max-bytes 1.5G
	$(PY) -m src.download.all --sources sangraha --max-files 1
	$(PY) -m src.extract.all --sources wiki indiccorp2 sangraha_v sangraha_u
	$(PY) -m src.build_v0

step3:
	$(PY) -m src.clean.mine_boilerplate
	$(PY) -m src.clean.clean --sources wiki indiccorp2 sangraha_v sangraha_u --jobs 4

step4:
	$(PY) -m src.clean.dedup --near-dup-sample 200000
	$(PY) -m src.clean.profile --in data/final/corpus_v0.txt --tag v0 --max-lines 0
	$(PY) -m src.clean.profile --in data/final/corpus_v1.txt --tag v1 --max-lines 0
	$(PY) -m src.clean.report_cleaning

step5:
	$(PY) -m src.segment.mine_abbrev --in data/final/corpus_v1.txt --out outputs/abbrev_candidates.tsv
	$(PY) -m src.segment.eval_segment --gold gold/segmentation_gold.txt --errors outputs/segment_errors.tsv

step6:
	$(PY) -m src.segment.segment --in data/final/corpus_v1.txt --out data/final/sentences_v1.txt --dedup
	$(PY) -m src.segment.split --in data/final/sentences_v1.txt --train data/final/train.txt --heldout data/final/heldout.txt

step7:
	$(PY) -m src.analysis.type_token --in data/final/corpus_v0.txt --tag v0_all --all-tokens
	$(PY) -m src.analysis.type_token --in data/final/corpus_v0.txt --tag v0
	$(PY) -m src.analysis.type_token --in data/final/corpus_v1.txt --tag v1
	$(PY) -m src.analysis.coverage --freq outputs/freq_v1.tsv --tag v1 --compare v0
	$(PY) -m src.analysis.zipf_heaps --in data/final/corpus_v1.txt --freq outputs/freq_v1.tsv --tag v1
	$(PY) -m src.analysis.heldout_oov --train data/final/train.txt --heldout data/final/heldout.txt --tag v1
	$(PY) -m src.analysis.aksharas --in data/final/corpus_v1.txt --tag v1

step8:
	$(PY) -m src.analysis.length_stats --sentences data/final/sentences_v1.txt --tag v1 --v0 data/final/corpus_v0.txt --by-source data/clean

step9:
	$(PY) -m src.models.tokenizers.train_spm --in data/final/train.txt --out-dir models/spm
	$(PY) -m src.models.tokenizers.fertility --in data/final/heldout.txt --freq outputs/freq_v1.tsv --spm-dir models/spm --out outputs/stats/tokenizers.json
	$(PY) -m src.models.tokenizers.morph_check --gold eval_sets/morph_words_kn.tsv --spm-dir models/spm --out outputs/stats/morph_check.json

step10:
	$(PY) -m src.models.embeddings.train_w2v --in data/final/train.txt --out models/emb/w2v_sg_300.kv --sg 1 --dim 300
	$(PY) -m src.models.embeddings.train_fasttext --in data/final/train.txt --out models/emb/ft_sg_300.bin --sg 1 --dim 300
	$(PY) -m src.models.embeddings.eval_analogy --model models/emb/ft_sg_300.bin
	$(PY) -m src.models.embeddings.eval_rare --model models/emb/ft_sg_300.bin

step11:
	$(PY) -m src.models.lm.ngram --train data/final/train.txt --heldout data/final/heldout.txt

step12:
	$(PY) -m src.models.lm.lstm_lm --config src/models/lm/configs/lstm.json
	$(PY) -m src.models.lm.gpt --config src/models/lm/configs/gpt.json
	$(PY) -m src.models.lm.generate --models lstm gpt

step13:
	$(PY) -m src.apps.classify.data --dataset indicnlp_news
	$(PY) -m src.apps.classify.baselines --data-dir data/final/clf/indicnlp_news
	$(PY) -m src.apps.classify.analyze --data-dir data/final/clf/indicnlp_news --model-dir models/clf/indicnlp_news_tfidf_linsvc

step14:
	$(PY) -m src.apps.ner.data --dataset naamapadam
	$(PY) -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll --max-train-sents 25000
	$(PY) -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll --max-train-sents 25000 --no-suffix
	$(PY) -m src.apps.ner.eval_ner --test data/final/ner/naamapadam/test.conll
	$(PY) -m src.apps.ner.sample_gold --in data/final/ner/naamapadam/test.conll --out eval_sets/ner_gold_500.conll

step15: demo

demo:
	$(PY) -m src.apps.demo.app

step16:
	@echo "Final report assembled in report/final_report.md; run pandoc report/final_report.md -o report/final_report.pdf if pandoc is installed."
