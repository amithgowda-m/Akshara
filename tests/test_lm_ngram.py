"""Tests for src/models/lm/ngram and bpc (PRD step 11)."""
from pathlib import Path

from src.models.lm.bpc import bpc_from_bits, bpc_from_nats, count_heldout_chars
from src.models.lm.ngram import BOS, EOS, UNK, NGramModel, run_ngram_ladder
from src.models.tokenizers.train_spm import train_all

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "kn_sample.txt"


def test_ngram_probabilities_sum_to_one_and_ladder(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")

    lm = NGramModel(max_n=3, unit="word", min_count=1)
    fit = lm.fit(SAMPLE, max_tokens=0)
    assert fit["vocab_size"] > 20

    # Verify distribution over non-BOS tokens sums to ~1 for both add-k and Kneser-Ney
    bos_id = lm.vocab[BOS]
    vocab_ids = [i for i in range(len(lm.vocab)) if i != bos_id]
    ctx = (lm.vocab[BOS], lm.vocab.get("ಕನ್ನಡ", lm.vocab[UNK]))
    sum_add = sum(lm.prob_add_k(ctx, wid, n=3, k_smooth=0.1) for wid in vocab_ids)
    assert abs(sum_add - 1.0) < 1e-6

    sum_kn = sum(lm.prob_kn(ctx, wid, n=3) for wid in vocab_ids)
    # Note UNK floor 1e-9 only adds tiny epsilon when UNK had 0 continuation count
    assert 0.99 < sum_kn < 1.01

    runs_out = tmp_path / "runs.csv"
    res = run_ngram_ladder(
        SAMPLE,
        SAMPLE,
        unit="word",
        max_n=3,
        max_tokens=0,
        min_count=1,
        out_path=tmp_path / "lm_word.json",
        runs_path=runs_out,
    )
    assert len(res["results"]) == 5  # 1-gram add_k + 2/3-gram (add_k + kn)
    assert all(r["perplexity"] > 1.0 and r["bpc"] > 0.0 for r in res["results"])
    assert runs_out.exists()

    # Subword ladder via SentencePiece
    spm_dir = tmp_path / "spm"
    train_all(SAMPLE, spm_dir, models=["unigram"], sizes=[400], input_sentence_size=0, hard_vocab_limit=False, threads=1)
    sub_res = run_ngram_ladder(
        SAMPLE,
        SAMPLE,
        unit="subword",
        max_n=3,
        max_tokens=0,
        min_count=1,
        spm_model=str(spm_dir / "kn_unigram_400.model"),
        out_path=tmp_path / "lm_sub.json",
        runs_path=runs_out,
    )
    assert all(r["oov_tokens"] == 0 for r in sub_res["results"])

    lines, chars = count_heldout_chars(SAMPLE)
    assert lines == 26 and chars > 1000
    assert abs(bpc_from_bits(10.0, 100) - 0.1) < 1e-9
    assert bpc_from_nats(6.9314718, 100) > 0.09
