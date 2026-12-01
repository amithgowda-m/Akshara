"""Tests for src/common (PRD step 0.6)."""
import json
import re

from src.common.io_utils import StageLog, read_lines
from src.common.kannada import (akshara_len, aksharas, count_zero_width,
                                kannada_letter_ratio, normalize, token_class)
from src.common.tokenizer import classify_tokens, kannada_words, tokenize

ZWNJ = "\u200C"


def test_backslash_w_splits_kannada_but_tokenize_does_not():
    assert len(re.findall(r"\w+", "ಕನ್ನಡ")) > 1      # the trap (PRD 4.1)
    assert tokenize("ಕನ್ನಡ") == ["ಕನ್ನಡ"]


def test_punctuation_split_off_including_danda():
    assert tokenize("ಇದು ಮನೆ.") == ["ಇದು", "ಮನೆ", "."]
    assert tokenize("ಇದು ಮನೆ।") == ["ಇದು", "ಮನೆ", "।"]
    assert tokenize("ಏಕೆ?\"") == ["ಏಕೆ", "?", "\""]


def test_number_glued_to_suffix():
    assert tokenize("೨೦೨೪ರಲ್ಲಿ") == ["೨೦೨೪", "ರಲ್ಲಿ"]


def test_decimals_and_ellipsis():
    assert tokenize("102.5 ೩.೫") == ["102.5", "೩.೫"]
    assert tokenize("ಬಂದ... ಆದರೆ") == ["ಬಂದ", "...", "ಆದರೆ"]


def test_zwnj_removed_and_counted():
    word = "ರಾಜ್" + ZWNJ + "ಕುಮಾರ್"
    assert count_zero_width(word) == 1
    assert ZWNJ not in normalize(word)
    assert tokenize(word) == ["ರಾಜ್ಕುಮಾರ್"]
    assert ZWNJ in normalize(word, strip_zero_width=False)


def test_normalize_whitespace_and_control():
    assert normalize("  ಸುದ್ದಿ\u00A0\u00A0ಪತ್ರಿಕೆ\t ಓದು\x07 ") == "ಸುದ್ದಿ ಪತ್ರಿಕೆ ಓದು"


def test_normalize_nfc():
    # U+0CC0 (ii sign) has canonical decomposition U+0CBF U+0CD5
    assert normalize("\u0C95\u0CBF\u0CD5") == "\u0C95\u0CC0"


def test_kannada_words_drops_english_and_numbers():
    assert kannada_words("ಈ movie ತುಂಬಾ super ಆಗಿದೆ 2024.") == ["ಈ", "ತುಂಬಾ", "ಆಗಿದೆ"]


def test_token_classes():
    assert token_class("ಕನ್ನಡ") == "kn"
    assert token_class("೨೦೨೪") == "num"
    assert token_class("102.5") == "num"
    assert token_class("movie") == "latin"
    assert token_class("don't") == "latin"
    assert token_class(".") == "punct"
    assert token_class("।") == "punct"
    assert token_class("ಕನ್ನಡabc") == "mixed"
    assert token_class("नमस्ते") == "other"
    counts = classify_tokens(tokenize("ಈ movie 2024 ರಲ್ಲಿ ಬಂತು."))
    assert counts == {"kn": 3, "latin": 1, "num": 1, "punct": 1}


def test_aksharas():
    assert aksharas("ಕನ್ನಡ") == ["ಕ", "ನ್ನ", "ಡ"]
    assert akshara_len("ಕರ್ನಾಟಕ") == 4
    assert akshara_len("ಮನೆ") == 2
    assert akshara_len("ಕ್ಷ್ಮೀ") == 1


def test_kannada_letter_ratio():
    assert kannada_letter_ratio("ಕನ್ನಡ ಭಾಷೆ.") == 1.0
    assert kannada_letter_ratio("This is English.") == 0.0
    mixed = kannada_letter_ratio("ಈ movie ತುಂಬಾ super ಆಗಿದೆ")
    assert 0.3 < mixed < 0.8
    assert kannada_letter_ratio("123 !!") == 0.0


def test_read_lines_strips_crlf(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes("ಒಂದು\r\nಎರಡು\n".encode("utf-8"))
    assert list(read_lines(p)) == ["ಒಂದು", "ಎರಡು"]


def test_stagelog_writes_json(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path)
    with StageLog("unit", input="a", output="b") as log:
        log.add(lines=2)
        log.add(lines=3)
    data = json.loads((tmp_path / "unit.json").read_text(encoding="utf-8"))
    assert data["counts"] == {"lines": 5} and data["input"] == "a"


def test_sample_file_tokenizes():
    from pathlib import Path
    sample = Path(__file__).resolve().parents[1] / "data" / "sample" / "kn_sample.txt"
    lines = list(read_lines(sample))
    assert len(lines) >= 25
    assert sum(len(kannada_words(l)) for l in lines) > 100
