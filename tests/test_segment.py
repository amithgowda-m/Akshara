"""Tests for src/segment (PRD steps 5 and 6)."""
from pathlib import Path

from src.segment.eval_segment import cohen_kappa, evaluate_splitter, read_gold_paragraphs
from src.segment.mine_abbrev import mine_abbreviations
from src.segment.sample_gold import sample_gold
from src.segment.segment import load_abbreviations, segment_file, split_paragraph
from src.segment.split import is_heldout, split_sentences

ABBR = load_abbreviations(Path("resources/kn_abbreviations.txt"))


def test_multi_sentence_paragraph():
    line = "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ. ಇದು ಒಂದು ದೊಡ್ಡ ನಗರ. ಇಲ್ಲಿ ಅನೇಕ ಐಟಿ ಕಂಪನಿಗಳಿವೆ."
    assert split_paragraph(line, ABBR) == [
        "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ.",
        "ಇದು ಒಂದು ದೊಡ್ಡ ನಗರ.",
        "ಇಲ್ಲಿ ಅನೇಕ ಐಟಿ ಕಂಪನಿಗಳಿವೆ.",
    ]


def test_abbreviations_and_multi_dot():
    assert len(split_paragraph("ಡಾ. ರಾಜ್‌ಕುಮಾರ್ ಕನ್ನಡ ಚಿತ್ರರಂಗದ ಮೇರು ನಟ.", ABBR)) == 1
    assert len(split_paragraph("ಶ್ರೀ. ರಾಮಯ್ಯ ಅವರು ಸಭೆಯ ಅಧ್ಯಕ್ಷತೆ ವಹಿಸಿದ್ದರು.", ABBR)) == 1
    assert len(split_paragraph("ಪ್ರೊ. ಕೃಷ್ಣಮೂರ್ತಿ ಅವರು ವಿಶ್ವವಿದ್ಯಾಲಯದಲ್ಲಿ ಉಪನ್ಯಾಸ ನೀಡಿದರು.", ABBR)) == 1
    assert len(split_paragraph("ಕ್ರಿ.ಶ. ೧೩೩೬ರಲ್ಲಿ ವಿಜಯನಗರ ಸಾಮ್ರಾಜ್ಯ ಸ್ಥಾಪನೆಯಾಯಿತು.", ABBR)) == 1
    assert len(split_paragraph("ಈ ಪುಸ್ತಕದ ಬೆಲೆ ರೂ. ೨೫೦ ಮಾತ್ರ.", ABBR)) == 1
    assert len(split_paragraph("ಬೆಂಗಳೂರಿನಿಂದ ಮೈಸೂರಿಗೆ ಸುಮಾರು ೧೪೫ ಕಿ.ಮೀ. ದೂರವಿದೆ.", ABBR)) == 1
    assert len(split_paragraph("ಟೊಮೆಟೊ 35ರೂ. ನಿಂದ 40ರೂ. ವರೆಗೆ ಮಾರಾಟವಾಗುತ್ತಿದೆ.", ABBR)) == 1
    assert len(split_paragraph("ಶೇ. 50ರಷ್ಟು ಮಂದಿ ಗ್ರಾ.ಪಂ. ಸಭೆಗೆ ಬಂದಿದ್ದರು.", ABBR)) == 1


def test_initials_not_split():
    assert len(split_paragraph("ಎಚ್.ಡಿ. ದೇವೇಗೌಡ ಅವರು ಭಾರತದ ಪ್ರಧಾನಮಂತ್ರಿಯಾಗಿದ್ದರು.", ABBR)) == 1
    assert len(split_paragraph("ಎಸ್.ಎಂ. ಕೃಷ್ಣ ಅವರು ಮುಖ್ಯಮಂತ್ರಿಯಾಗಿದ್ದರು.", ABBR)) == 1
    assert len(split_paragraph("ಎ. ಆರ್. ರೆಹಮಾನ್ ಸಂಗೀತ ನೀಡಿದರು.", ABBR)) == 1
    assert len(split_paragraph("ಎಚ್. ವಿಶ್ವನಾಥ್ ಆಗಮಿಸಿದರು.", ABBR)) == 1
    assert len(split_paragraph("ಆರ್. ಕೆಲ್ಲಿ ಹಾಡಿದರು.", ABBR)) == 1
    assert len(split_paragraph("-ಟಿ.ಪಿ. ಶೇಷಾ, ಮುಖ್ಯಅಧೀಕ್ಷಕ", ABBR)) == 1
    assert split_paragraph("ಏನಂತೀರ!!?? ಹೇಳಿ.", ABBR) == ["ಏನಂತೀರ!!??", "ಹೇಳಿ."]


def test_two_akshara_word_still_splits():
    sents = split_paragraph("ಮಳೆ ಬಂದಿದೆ. ನಾಳೆ ಶಾಲೆ ಇದೆ. ಎಲ್ಲರೂ ಬನ್ನಿ.", ABBR)
    assert len(sents) == 3


def test_decimals_and_versions():
    line = "೨೦೨೪ರಲ್ಲಿ ಮಳೆ ಉತ್ತಮವಾಗಿತ್ತು. ರೇಡಿಯೋ ತರಂಗಾಂತರ 102.5 ಮೆಗಾಹರ್ಟ್ಜ್."
    assert split_paragraph(line, ABBR) == [
        "೨೦೨೪ರಲ್ಲಿ ಮಳೆ ಉತ್ತಮವಾಗಿತ್ತು.",
        "ರೇಡಿಯೋ ತರಂಗಾಂತರ 102.5 ಮೆಗಾಹರ್ಟ್ಜ್.",
    ]
    assert len(split_paragraph("ಬೆಳೆಯ ಇಳುವರಿ ೩.೫ ಪಟ್ಟು ಹೆಚ್ಚಾಗಿದೆ।", ABBR)) == 1
    assert len(split_paragraph("ಆವೃತ್ತಿ 2.0.1 ಬಿಡುಗಡೆಯಾಗಿದೆ.", ABBR)) == 1


def test_danda_quotes_ellipsis_list_and_visarga():
    assert split_paragraph("ಮೊದಲ ವಾಕ್ಯ। ಎರಡನೇ ವಾಕ್ಯ॥", ABBR) == ["ಮೊದಲ ವಾಕ್ಯ।", "ಎರಡನೇ ವಾಕ್ಯ॥"]
    assert split_paragraph('ಅವಳು ಕೇಳಿದಳು, "ನೀನು ಎಲ್ಲಿಗೆ ಹೋಗುತ್ತಿದ್ದೀಯ?" ಅವನು ಉತ್ತರಿಸಲಿಲ್ಲ!', ABBR) == [
        'ಅವಳು ಕೇಳಿದಳು, "ನೀನು ಎಲ್ಲಿಗೆ ಹೋಗುತ್ತಿದ್ದೀಯ?"',
        "ಅವನು ಉತ್ತರಿಸಲಿಲ್ಲ!",
    ]
    assert len(split_paragraph("ಅವನು ಬಂದ... ಆದರೆ ಏನೂ ಮಾತನಾಡಲಿಲ್ಲ.", ABBR)) == 1
    assert len(split_paragraph("1. ಮೊದಲ ಅಂಶ ಇಲ್ಲಿ ಇದೆ.", ABBR)) == 1
    assert len(split_paragraph("ಬೆಂಗಳೂರುಃ ಮಂಗಳವಾರ ಭಾರಿ ಮಳೆ ಸುರಿಯಿತು.", ABBR)) == 1


def test_segment_file_dedup(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    inp = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    inp.write_text("ಒಂದು ವಾಕ್ಯ. ಎರಡು ವಾಕ್ಯ.\n\nಒಂದು ವಾಕ್ಯ.\n", encoding="utf-8")
    counts = segment_file(inp, out, Path("resources/kn_abbreviations.txt"), dedup=True)
    assert counts["sentences_total"] == 3
    assert counts["duplicates_removed"] == 1
    assert counts["sentences_out"] == 2
    assert out.read_text(encoding="utf-8").splitlines() == ["ಒಂದು ವಾಕ್ಯ.", "ಎರಡು ವಾಕ್ಯ."]


def test_mine_abbrev_and_sample_gold(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "wiki.txt").write_text(
        "ಡಾ. ರಾಮು ಬಂದರು.\n\nಶ್ರೀ. ಕೃಷ್ಣ ಹೋದರು.\n\nಕ್ರಿ.ಶ. ೧೦೦ರಲ್ಲಿ.\n", encoding="utf-8")
    rows = mine_abbreviations(clean_dir / "wiki.txt", tmp_path / "abbr.tsv", top=10)
    toks = [r[0] for r in rows]
    assert "ಡಾ." in toks and "ಶ್ರೀ." in toks
    sampled = sample_gold(clean_dir, tmp_path / "to_ann.txt", n=2, seed=42)
    assert len(sampled) == 2


def test_eval_segment_and_kappa(tmp_path):
    gold = tmp_path / "gold.txt"
    gold.write_text(
        "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ.\nಇದು ದೊಡ್ಡ ನಗರ.\n\nಡಾ. ರಾಜ್‌ಕುಮಾರ್ ಮೇರು ನಟ.\n",
        encoding="utf-8",
    )
    paras = read_gold_paragraphs(gold)
    res = evaluate_splitter(paras, lambda t: split_paragraph(t, ABBR), tmp_path / "err.tsv")
    assert res["f1"] == 1.0 and res["errors"] == 0
    assert cohen_kappa(paras, paras) == 1.0


def test_split_reproducible(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    inp = tmp_path / "sents.txt"
    sents = [f"ವಾಕ್ಯ ಸಂಖ್ಯೆ {i}." for i in range(100)]
    inp.write_text("\n".join(sents) + "\n", encoding="utf-8")
    t1, h1 = tmp_path / "t1.txt", tmp_path / "h1.txt"
    t2, h2 = tmp_path / "t2.txt", tmp_path / "h2.txt"
    split_sentences(inp, t1, h1)
    split_sentences(inp, t2, h2)
    assert t1.read_text(encoding="utf-8") == t2.read_text(encoding="utf-8")
    assert h1.read_text(encoding="utf-8") == h2.read_text(encoding="utf-8")
    held = h1.read_text(encoding="utf-8").splitlines()
    assert 3 <= len(held) <= 20
    assert all(is_heldout(s) for s in held)
