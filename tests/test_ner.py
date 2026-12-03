"""Tests for src/apps/ner (PRD step 14)."""
from pathlib import Path

from src.apps.ner.crf import sent_to_features, train_crf
from src.apps.ner.data import prepare_ner_dataset
from src.apps.ner.eval_ner import evaluate_ner_models
from src.apps.ner.gazetteer import read_conll, strip_case_suffix, tag_tokens_gazetteer
from src.apps.ner.predict import tag
from src.apps.ner.sample_gold import SILVER_HEADER, build_silver_conll


def test_ner_sample_pipeline_gazetteer_crf_and_predict(tmp_path, monkeypatch, capsys):
    import src.common.io_utils as io

    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")

    # Missing model dir must print message and return []
    assert tag("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಸಭೆ ನಡೆಯಿತು.", model="crf", ner_dir=tmp_path / "missing_ner") == []
    assert "model not trained yet" in capsys.readouterr().out

    # Suffix stripping recovers base city/state stems
    assert "ಬೆಂಗಳೂರು" in strip_case_suffix("ಬೆಂಗಳೂರಿನಲ್ಲಿ")
    assert "ಮೈಸೂರು" in strip_case_suffix("ಮೈಸೂರಿಗೆ")

    # Prepare sample CoNLL splits
    data_dir = tmp_path / "ner_sample"
    stats = prepare_ner_dataset("sample", data_dir)
    assert stats["splits"]["train"]["sentences"] == 6
    assert (data_dir / "test.conll").exists()

    # Gazetteer tagging on sample
    gaz_tags = tag_tokens_gazetteer(["ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಇಸ್ರೋ", "ಸಭೆ"])
    assert gaz_tags == ["B-LOC", "B-ORG", "O"]

    # CRF feature ablation flag
    feats_on = sent_to_features(["ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಇಸ್ರೋ"], use_suffix=True)
    feats_off = sent_to_features(["ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಇಸ್ರೋ"], use_suffix=False)
    assert "suf_1" in feats_on[0] and "suf_1" not in feats_off[0]

    # Train CRF (with and without suffix features)
    ner_dir = tmp_path / "models_ner"
    runs_csv = tmp_path / "runs.csv"
    cfg_crf = train_crf(
        data_dir / "train.conll",
        data_dir / "test.conll",
        ner_dir / "crf",
        use_suffix=True,
        max_iterations=20,
        runs_path=runs_csv,
        dataset_name="sample",
    )
    cfg_nosuf = train_crf(
        data_dir / "train.conll",
        data_dir / "test.conll",
        ner_dir / "crf_no_suffix",
        use_suffix=False,
        max_iterations=20,
        runs_path=runs_csv,
        dataset_name="sample",
    )
    assert 0.0 <= cfg_crf["overall_f1"] <= 1.0
    assert 0.0 <= cfg_nosuf["overall_f1"] <= 1.0

    # Unified evaluation + error file
    summary = evaluate_ner_models(
        data_dir / "test.conll",
        ner_dir,
        summary_out=tmp_path / "ner_summary.json",
        errors_out=tmp_path / "ner_errors.tsv",
        dataset_name="sample",
        runs_path=runs_csv,
    )
    assert "gazetteer" in summary["models"]
    assert "crf" in summary["models"]
    assert "crf_no_suffix" in summary["models"]
    assert (tmp_path / "ner_errors.tsv").exists()

    # Predict API
    preds = tag("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಸ್ರೋ ಸಭೆ ನಡೆಯಿತು.", model="crf", ner_dir=ner_dir)
    assert len(preds) >= 4
    assert all(tg == "O" or tg.startswith(("B-", "I-")) for _, tg in preds)

    # Silver sample_gold writer + header check
    silver_out = tmp_path / "ner_silver.conll"
    build_silver_conll(data_dir / "test.conll", silver_out, n=2, seed=42, model="crf", ner_dir=ner_dir)
    first_line = silver_out.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == SILVER_HEADER
    sents, _ = read_conll(silver_out)
    assert len(sents) == 2


def test_bilstm_crf_sample(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("torch")
    import src.common.io_utils as io
    from src.apps.ner.bilstm_crf import train_bilstm_crf

    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    data_dir = tmp_path / "ner_sample"
    prepare_ner_dataset("sample", data_dir)
    ner_dir = tmp_path / "models_ner"
    runs_csv = tmp_path / "runs.csv"

    res = train_bilstm_crf(
        data_dir / "train.conll",
        data_dir / "test.conll",
        data_dir / "test.conll",
        ner_dir / "bilstm_crf",
        dim=32,
        hidden_dim=16,
        batch_size=2,
        epochs=2,
        runs_path=runs_csv,
        dataset_name="sample",
    )
    assert 0.0 <= res["overall_f1"] <= 1.0
    preds = tag("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಸ್ರೋ ಸಭೆ ನಡೆಯಿತು.", model="bilstm_crf", ner_dir=ner_dir)
    assert len(preds) >= 4

