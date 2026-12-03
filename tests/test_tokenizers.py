"""Tests for src/models/tokenizers (PRD step 9)."""
from pathlib import Path

from src.models.tokenizers.fertility import evaluate_all
from src.models.tokenizers.morph_check import load_morph_gold, run_morph_check, spm_internal_boundaries
from src.models.tokenizers.predict import segment
from src.models.tokenizers.train_spm import train_all

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "kn_sample.txt"


def test_train_fertility_morph_and_predict(tmp_path, monkeypatch):
    import src.common.io_utils as io
    import src.models.tokenizers.predict as pred_mod
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")

    spm_dir = tmp_path / "spm"
    trained = train_all(
        SAMPLE,
        spm_dir,
        models=["bpe", "unigram"],
        sizes=[400],
        input_sentence_size=0,
        hard_vocab_limit=False,
        threads=1,
    )
    assert len(trained) == 2
    assert (spm_dir / "kn_bpe_400.model").exists()
    assert (spm_dir / "kn_unigram_400.model").exists()

    # Fake freq_v1.tsv so whitespace baseline paths are also exercised
    freq = tmp_path / "freq_v1.tsv"
    freq.write_text("rank\ttype\tfreq\tcum_freq\tcum_pct\n1\tಕನ್ನಡ\t5\t5\t50.0\n", encoding="utf-8")

    stats_out = tmp_path / "tokenizers.json"
    runs_out = tmp_path / "runs.csv"
    res = evaluate_all(
        SAMPLE,
        freq,
        spm_dir,
        stats_out,
        indicbert_model=None,
        runs_path=runs_out,
    )
    assert res["total_kannada_words"] > 50
    assert "kn_bpe_400" in res["models"]
    assert "kn_unigram_400" in res["models"]
    assert "akshara" in res["models"]
    assert "ws_50k" in res["models"]
    assert res["models"]["kn_unigram_400"]["unk_pct"] == 0.0
    assert runs_out.exists()

    morph_tsv = Path("eval_sets/morph_words_kn.tsv")
    items = load_morph_gold(morph_tsv)
    assert len(items) == 50
    morph_res = run_morph_check(morph_tsv, spm_dir, tmp_path / "morph.json", runs_path=runs_out)
    assert "kn_unigram_400" in morph_res
    assert 0.0 <= morph_res["kn_unigram_400"]["boundary_f1"] <= 1.0

    # Verify CHOSEN + predict.segment
    (spm_dir / "CHOSEN").write_text("kn_unigram_400.model\tunit test\n", encoding="utf-8")
    monkeypatch.setattr(pred_mod, "SPM_DIR", spm_dir)
    pred_mod._CACHE.clear()
    pieces = segment("ಕನ್ನಡ ಭಾಷೆ", model="chosen")
    assert pieces and "".join(pieces).replace("▁", " ").strip() == "ಕನ್ನಡ ಭಾಷೆ"

    # Verify spm_internal_boundaries returns valid internal offsets
    sp = pred_mod.load_processor("chosen", spm_dir)
    _, bounds = spm_internal_boundaries(sp, "ಮನೆಗಳಲ್ಲಿ")
    assert all(0 < b < len("ಮನೆಗಳಲ್ಲಿ") for b in bounds)
