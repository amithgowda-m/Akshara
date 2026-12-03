"""Tests for src/apps/classify (PRD step 13)."""
import csv
from pathlib import Path

from src.apps.classify.analyze import run_analysis
from src.apps.classify.baselines import train_baselines
from src.apps.classify.data import prepare_dataset
from src.apps.classify.predict import classify


def test_classify_sample_pipeline_and_predict(tmp_path, monkeypatch, capsys):
    import src.common.io_utils as io

    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")

    # Empty model dir must gracefully report and return []
    empty_res = classify("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಕ್ರಿಕೆಟ್ ಪಂದ್ಯ ನಡೆಯಿತು.", clf_dir=tmp_path / "missing_clf")
    assert empty_res == []
    assert "model not trained yet" in capsys.readouterr().out

    # Prepare sample dataset
    data_dir = tmp_path / "clf_sample"
    summary = prepare_dataset("sample", data_dir, seed=42)
    assert summary["splits"]["train"] > 0
    assert (data_dir / "train.jsonl").exists()
    assert (data_dir / "dev.jsonl").exists()
    assert (data_dir / "test.jsonl").exists()
    assert (data_dir / "label_map.json").exists()

    # Seed existing runs.csv row to ensure log_run preserves prior rows
    runs_csv = tmp_path / "runs.csv"
    runs_csv.write_text(
        "date,member,component,model,config_file,data_version,split,metric,value,seed,notes\n"
        "2026-12-03,C,tokenizer,kn_unigram_16k,,v1,heldout,fertility,1.6517,42,\n",
        encoding="utf-8",
    )

    clf_dir = tmp_path / "models_clf"
    stats_out = tmp_path / "clf_stats.json"
    res = train_baselines(data_dir, clf_dir, stats_out=stats_out, runs_path=runs_csv, seed=42)
    assert "tfidf_logreg" in res["models"]
    assert "tfidf_linsvc" in res["models"]
    assert (clf_dir / "BEST").exists()
    assert stats_out.exists()

    # Verify runs.csv preserved existing Stage 3 row and appended Stage 4 rows
    with open(runs_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert any(r["member"] == "C" and r["model"] == "kn_unigram_16k" for r in rows)
    assert any(r["member"] == "D" and r["component"] == "classify" and r["model"] == "tfidf_logreg" for r in rows)
    assert any(r["member"] == "D" and r["component"] == "classify" and r["model"] == "tfidf_linsvc" for r in rows)

    # Test predict.classify on both LogisticRegression and LinearSVC
    for model_name in ("best", "sample_tfidf_logreg", "sample_tfidf_linsvc"):
        preds = classify("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಕ್ರಿಕೆಟ್ ಪಂದ್ಯ ನಡೆಯಿತು.", model=model_name, clf_dir=clf_dir)
        assert len(preds) == 3
        probs = [p for _, p in preds]
        assert probs == sorted(probs, reverse=True)
        assert abs(sum(probs) - 1.0) < 0.01

    # Verify analyze.py produces confusion matrix, learning curve, errors TSV, and summary JSON
    an_summary = run_analysis(
        data_dir,
        clf_dir / f"{data_dir.name}_tfidf_linsvc",
        confusion_plot=tmp_path / "cm.png",
        curve_plot=tmp_path / "lc.png",
        errors_out=tmp_path / "errors.tsv",
        summary_out=tmp_path / "summary.json",
    )
    assert (tmp_path / "cm.png").exists()
    assert (tmp_path / "lc.png").exists()
    assert (tmp_path / "errors.tsv").exists()
    assert (tmp_path / "summary.json").exists()
    assert len(an_summary["learning_curve"]) == 8


def test_cnn_and_bilstm_sample(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("torch")
    import src.common.io_utils as io
    from src.apps.classify.bilstm import run_bilstm_experiment
    from src.apps.classify.cnn import run_cnn_experiment

    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    data_dir = tmp_path / "clf_sample"
    prepare_dataset("sample", data_dir, seed=42)
    clf_dir = tmp_path / "models_clf"
    runs_csv = tmp_path / "runs.csv"

    c_res = run_cnn_experiment(
        data_dir, clf_dir, emb_kind="random", seeds=[42], num_filters=16, dim=32,
        max_len=32, batch_size=4, epochs=2, runs_path=runs_csv,
    )
    b_res = run_bilstm_experiment(
        data_dir, clf_dir, emb_kind="random", seeds=[42], hidden_dim=16, dim=32,
        max_len=32, batch_size=4, epochs=2, runs_path=runs_csv,
    )
    assert 0.0 <= c_res["test_macro_f1_mean"] <= 1.0
    assert 0.0 <= b_res["test_macro_f1_mean"] <= 1.0
    preds = classify("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಕ್ರಿಕೆಟ್ ಪಂದ್ಯ ನಡೆಯಿತು.", model="clf_sample_cnn_random_tuned_s42", clf_dir=clf_dir)
    assert len(preds) == 3

