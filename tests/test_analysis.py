"""Tests for src/analysis (PRD steps 7 and 8)."""
from collections import Counter
from pathlib import Path

from src.analysis.aksharas import analyze_aksharas
from src.analysis.coverage import compute_coverage
from src.analysis.heldout_oov import compute_heldout_oov
from src.analysis.length_stats import analyze_lengths, summarize_counter
from src.analysis.type_token import analyze_type_token
from src.analysis.zipf_heaps import run_zipf_heaps
from src.segment.segment import segment_file
from src.segment.split import split_sentences


def test_type_token_and_chunk_merge(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    inp = Path("data/sample/kn_sample.txt")

    s_kn = analyze_type_token(inp, "sample_kn", all_tokens=False, out_dir=tmp_path / "out1")
    s_all = analyze_type_token(inp, "sample_all", all_tokens=True, out_dir=tmp_path / "out2")
    assert s_all["tokens"] > s_kn["tokens"]
    assert s_kn["hapax_count"] > 0
    assert (tmp_path / "out1" / "freq_sample_kn.tsv").exists()

    # Force chunk-merge path
    import src.analysis.type_token as tt
    monkeypatch.setattr(tt, "CHUNK_TYPES_LIMIT", 5)
    s_cm = analyze_type_token(inp, "sample_cm", all_tokens=False, chunk_merge=True, out_dir=tmp_path / "out3")
    assert s_cm["tokens"] == s_kn["tokens"]
    assert s_cm["types"] == s_kn["types"]


def test_coverage_and_zipf_heaps(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    inp = Path("data/sample/kn_sample.txt")
    out = tmp_path / "out"
    plots = tmp_path / "plots"

    analyze_type_token(inp, "samp", all_tokens=False, out_dir=out)
    cov = compute_coverage(out / "freq_samp.tsv", "samp", out_dir=out, plots_dir=plots)
    assert cov["types_for_pct"]["50"] is not None
    assert (out / "coverage_samp.tsv").exists()

    zh = run_zipf_heaps(inp, out / "freq_samp.tsv", "samp", step=20, out_dir=out, plots_dir=plots)
    assert zh["heaps"]["total_tokens"] > 0
    assert zh["zipf"]["fit_ranks"][1] >= zh["zipf"]["fit_ranks"][0]


def test_end_to_end_sample_pipeline(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    sents = tmp_path / "sentences.txt"
    train = tmp_path / "train.txt"
    held = tmp_path / "heldout.txt"
    out = tmp_path / "out"
    plots = tmp_path / "plots"

    segment_file(Path("data/sample/kn_sample.txt"), sents, Path("resources/kn_abbreviations.txt"), dedup=True)
    split_sentences(sents, train, held)
    oov = compute_heldout_oov(train, held, "samp", sizes=[10, 50], out_dir=out, plots_dir=plots)
    assert oov["train_types"] > 0

    ak = analyze_aksharas(sents, "samp", out_dir=out)
    assert ak["distinct_aksharas"] > 0 and ak["total_aksharas"] >= ak["distinct_aksharas"]

    ls = analyze_lengths(sents, "samp", out_dir=out, plots_dir=plots)
    assert ls["sentence_length_words"]["count"] > 0
    assert (out / "length_outliers_samp.txt").exists()


def test_summarize_counter():
    c = Counter({1: 2, 2: 4, 3: 2, 10: 2})
    s = summarize_counter(c)
    assert s["count"] == 10
    assert s["min"] == 1 and s["max"] == 10
    assert s["mode"] == 2
    assert s["median"] == 2.0
