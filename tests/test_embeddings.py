"""Tests for src/models/embeddings (PRD step 10)."""
from pathlib import Path

from src.models.embeddings.eval_analogy import evaluate_analogy
from src.models.embeddings.eval_rare import evaluate_rare
from src.models.embeddings.eval_similarity import evaluate_similarity
from src.models.embeddings.merge_ratings import merge_ratings
from src.models.embeddings.predict import analogy, neighbours
from src.models.embeddings.train_fasttext import train_fasttext
from src.models.embeddings.train_w2v import train_w2v
from src.models.embeddings.viz import build_umap_plot

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "kn_sample.txt"


def test_w2v_fasttext_eval_and_predict(tmp_path, monkeypatch):
    import src.common.io_utils as io
    import src.models.embeddings.predict as pred_mod
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")

    w2v_out = tmp_path / "emb" / "w2v_sg_32.kv"
    ft_out = tmp_path / "emb" / "ft_sg_32.bin"

    train_w2v(SAMPLE, w2v_out, sg=1, dim=32, min_count=1, epochs=3, workers=1, do_normalize=True)
    train_fasttext(SAMPLE, ft_out, sg=1, dim=32, min_count=1, epochs=3, bucket=10_000, workers=1, do_normalize=True)
    assert w2v_out.exists()
    assert ft_out.exists()

    # Verify merge_ratings on sample rater scores
    raw_sim = tmp_path / "sim_raw.tsv"
    raw_sim.write_text(
        "word1\tword2\tband\trater1\trater2\trater3\trater4\n"
        "ಕನ್ನಡ\tಭಾಷೆ\trelated\t8\t9\t8\t9\n"
        "ಮೈಸೂರು\tದಸರಾ\trelated\t9\t8\t9\t8\n"
        "ಬೆಂಗಳೂರು\tಶಾಲೆ\tunrelated\t2\t1\t2\t3\n",
        encoding="utf-8",
    )
    sim_merged = tmp_path / "sim.tsv"
    ag = merge_ratings(raw_sim, sim_merged, tmp_path / "ag.json")
    assert ag["pairs"] == 3 and ag["mean_inter_rater_spearman"] is not None

    runs_out = tmp_path / "runs.csv"
    sim_res = evaluate_similarity(ft_out, sim_merged, tmp_path / "sim_res.json", runs_path=runs_out)
    assert sim_res["covered_pairs"] == 3

    an_file = tmp_path / "analogy.txt"
    an_file.write_text(": sample\nಕನ್ನಡ ಭಾಷೆ ಮೈಸೂರು ದಸರಾ\n", encoding="utf-8")
    an_res = evaluate_analogy(ft_out, an_file, tmp_path / "an_res.json", restrict_vocab=None, runs_path=runs_out)
    assert an_res["total"] == 1

    # Rare inflected form unseen in sample: fastText embeds via n-grams, w2v cannot
    rare_file = tmp_path / "rare.txt"
    rare_file.write_text("ಮೈಸೂರಿನವರೇ\tಮೈಸೂರು\n", encoding="utf-8")
    rare_ft = evaluate_rare(ft_out, rare_file, tmp_path / "rare_ft.json", runs_path=runs_out)
    rare_w2v = evaluate_rare(w2v_out, rare_file, tmp_path / "rare_w2v.json", runs_path=runs_out)
    assert rare_ft["oov_coverage_pct"] == 100.0
    assert rare_w2v["oov_coverage_pct"] == 0.0

    # Predict wrappers
    monkeypatch.setattr(pred_mod, "EMB_DIR", tmp_path / "emb")
    pred_mod._CACHE.clear()
    nns = neighbours("ಕನ್ನಡ", k=3, model="ft_sg_32")
    assert len(nns) == 3
    an_preds = analogy("ಕನ್ನಡ", "ಭಾಷೆ", "ಮೈಸೂರು", k=2, model="ft_sg_32")
    assert len(an_preds) == 2

    # Visualization on tiny vocab (uses PCA fallback when <15 category words match)
    viz_res = build_umap_plot(ft_out, tmp_path / "umap.png")
    assert (tmp_path / "umap.png").exists() and viz_res["total_words"] >= 5
