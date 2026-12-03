"""Tests for src/models/lm neural LMs, generate, and predict (PRD step 12)."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.models.lm.gpt import build_gpt
from src.models.lm.lstm_lm import build_lstm
from src.models.lm.predict import bpc, generate, next_words, prefer_spelling
from src.models.lm._neural import train_lm
from src.models.tokenizers.train_spm import train_all

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "kn_sample.txt"


def test_lstm_and_gpt_train_eval_and_predict(tmp_path, monkeypatch):
    import src.common.io_utils as io
    import src.models.lm.predict as lm_pred
    import src.models.tokenizers.predict as tok_pred
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")

    spm_dir = tmp_path / "spm"
    train_all(SAMPLE, spm_dir, models=["unigram"], sizes=[400], input_sentence_size=0, hard_vocab_limit=False, threads=1)
    (spm_dir / "CHOSEN").write_text("kn_unigram_400.model\tsmoke\n", encoding="utf-8")
    monkeypatch.setattr(tok_pred, "SPM_DIR", spm_dir)
    tok_pred._CACHE.clear()

    cache_dir = tmp_path / "cache"
    plots_dir = tmp_path / "plots"
    stats_dir = tmp_path / "stats"
    runs_out = tmp_path / "runs.csv"

    lstm_cfg = {
        "arch": "lstm",
        "name": "lstm_tiny",
        "embed_dim": 32,
        "hidden_dim": 32,
        "num_layers": 1,
        "dropout": 0.0,
        "seq_len": 16,
        "batch_size": 4,
        "grad_accum": 1,
        "lr": 1e-3,
        "max_steps": 4,
        "warmup_steps": 1,
        "eval_interval": 2,
        "eval_batches": 2,
        "save_interval": 2,
        "seed": 42,
    }
    res_l = train_lm(
        build_lstm,
        lstm_cfg,
        train_txt=SAMPLE,
        heldout_txt=SAMPLE,
        out_dir=tmp_path / "lm" / "lstm",
        spm_model=str(spm_dir / "kn_unigram_400.model"),
        cache_dir=cache_dir,
        plots_dir=plots_dir,
        stats_dir=stats_dir,
        runs_path=runs_out,
    )
    assert res_l["bpc"] > 0 and (tmp_path / "lm" / "lstm" / "best.pt").exists()

    gpt_cfg = {
        "arch": "gpt",
        "name": "gpt_tiny",
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 32,
        "block_size": 16,
        "dropout": 0.0,
        "batch_size": 4,
        "grad_accum": 1,
        "lr": 1e-3,
        "max_steps": 4,
        "warmup_steps": 1,
        "eval_interval": 2,
        "eval_batches": 2,
        "save_interval": 2,
        "seed": 42,
    }
    res_g = train_lm(
        build_gpt,
        gpt_cfg,
        train_txt=SAMPLE,
        heldout_txt=SAMPLE,
        out_dir=tmp_path / "lm" / "gpt",
        spm_model=str(spm_dir / "kn_unigram_400.model"),
        cache_dir=cache_dir,
        plots_dir=plots_dir,
        stats_dir=stats_dir,
        runs_path=runs_out,
    )
    assert res_g["bpc"] > 0 and (tmp_path / "lm" / "gpt" / "best.pt").exists()

    # Resume check
    gpt_cfg["max_steps"] = 6
    res_g2 = train_lm(
        build_gpt,
        gpt_cfg,
        train_txt=SAMPLE,
        heldout_txt=SAMPLE,
        out_dir=tmp_path / "lm" / "gpt",
        spm_model=str(spm_dir / "kn_unigram_400.model"),
        cache_dir=cache_dir,
        plots_dir=plots_dir,
        stats_dir=stats_dir,
        runs_path=runs_out,
        resume=True,
    )
    assert res_g2["bpc"] > 0

    monkeypatch.setattr(lm_pred, "LM_DIR", tmp_path / "lm")
    lm_pred._CACHE.clear()
    nws = next_words("ಕನ್ನಡ", k=3, model="gpt")
    assert len(nws) == 3
    gen = generate("ಕನ್ನಡ", max_new_tokens=5, temperature=0.8, model="gpt")
    assert isinstance(gen, str) and len(gen) > 0
    val_bpc = bpc("ಕನ್ನಡ ದ್ರಾವಿಡ ಭಾಷೆ.", model="gpt")
    assert val_bpc > 0
    sp_pref = prefer_spelling("ಕನ್ನಡ ಭಾಷೆ", "xyz qrs", model="gpt")
    assert sp_pref["preferred"] in ("ಕನ್ನಡ ಭಾಷೆ", "xyz qrs")
