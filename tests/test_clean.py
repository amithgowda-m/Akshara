"""One test per cleaning rule (PRD section 5.2), using lines from data/sample/kn_sample.txt."""
import json
import unicodedata
from pathlib import Path

import pytest

from src.clean import clean as C
from src.clean.dedup import dedup
from src.clean.mine_boilerplate import mine
from src.clean.profile import kannada_word_share, profile
from src.common.io_utils import read_lines

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "kn_sample.txt"
LINES = list(read_lines(SAMPLE))
ZWNJ = "‌"


def find(prefix):
    return next(l for l in LINES if l.startswith(prefix))


@pytest.fixture(scope="module")
def rules():
    return C.build_rules(C.load_boilerplate())


def run(line, rules):
    return C.clean_line(line, rules)


def test_r01_markup_and_entities():
    assert C.r01_markup("<p>ಹಂಪಿ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ.</p>")[0].strip() == "ಹಂಪಿ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ."
    line = find("ಕನ್ನಡ &amp;")
    assert C.r01_markup(line)[0] == 'ಕನ್ನಡ & ಸಂಸ್ಕೃತಿ ಇಲಾಖೆಯ "ವಾರ್ಷಿಕ" ವರದಿ ಬಿಡುಗಡೆಯಾಗಿದೆ.'
    assert C.r01_markup("ಕಲೆ&amp;nbsp;ಸಂಸ್ಕೃತಿ")[0] == "ಕಲೆ ಸಂಸ್ಕೃತಿ"      # double-escaped
    assert C.r01_markup("'''ಹಂಪಿ''' [[ಕರ್ನಾಟಕ]]")[0] == "ಹಂಪಿ ಕರ್ನಾಟಕ"
    assert C.r01_markup("ಎರಡು < ಮೂರು")[0] == "ಎರಡು < ಮೂರು"                     # not a tag


def test_r02_bom_crlf():
    assert C.r02_bom_crlf("﻿ಕನ್ನಡ\r") == ("ಕನ್ನಡ", 2)


def test_r03_nfc():
    assert C.r03_nfc("ಕೊ") == ("ಕೊ", 1)          # ಕೊ decomposed -> composed


def test_r04_zero_width_counted_and_removed():
    line = find("ಡಾ.")
    assert ZWNJ in line
    new, n = C.r04_zero_width(line)
    assert n == 1 and "ರಾಜ್ಕುಮಾರ್" in new


def test_r05_control_and_spaces():
    new, _ = C.r05_control_space(find("ಸುದ್ದಿ") + "\x07")
    assert new == "ಸುದ್ದಿ ಪತ್ರಿಕೆ ಓದುವುದು ಒಳ್ಳೆಯ ಅಭ್ಯಾಸ."


def test_r06_urls_emails_hashtags_handles():
    new, n = C.r06_urls(find("#ಕನ್ನಡ"))
    assert n == 3 and new == "ನಲ್ಲಿ ಹೆಚ್ಚಿನ ವಿವರ ನೋಡಿ:"
    assert C.r06_urls(find("ಇದನ್ನೂ ಓದಿ"))[0] == "ಇದನ್ನೂ ಓದಿ:"


def test_r07_numbers_kept_and_counted():
    line = find("೨೦೨೪ರಲ್ಲಿ")
    new, n = C.r07_numbers(line)
    assert new == line and n == 2                                          # ೨೦೨೪ and 102.5


def test_r08_code_mixing():
    assert C.r08_code_mixing(find("ಈ movie"))[0] is None
    assert C.r08_code_mixing(find("ಕನ್ನಡ ದ್ರಾವಿಡ"))[0] is not None


def test_r09_mojibake():
    assert C.r09_mojibake("ಸುದ್ದಿ ¸ÀPÁðgÀ ಓದಿ")[0] is None
    assert C.r09_mojibake("ಕನ್ನಡ café ಸುದ್ದಿ")[0] is not None


def test_r10_boilerplate(rules):
    r10 = C.make_r10(C.load_boilerplate())
    assert r10("ಇದನ್ನೂ ಓದಿ: ಬೆಂಗಳೂರಿನಲ್ಲಿ ಮಳೆ")[0] is None
    assert r10(find("ಮುಖಪುಟ"))[0] is None
    assert r10("© 2024 ಎಲ್ಲಾ ಹಕ್ಕುಗಳನ್ನು ಕಾಯ್ದಿರಿಸಲಾಗಿದೆ.")[0] is None
    assert r10(find("ಮೈಸೂರು ದಸರಾ"))[0] is not None


def test_r11_length():
    assert C.r11_length("ಸರಿ")[0] is None
    assert C.r11_length("ಇದು ಮೂರು ಪದ")[0] is not None


def test_sample_end_to_end(rules):
    out = {l: run(l, rules) for l in LINES}
    assert out[find("<p>")] == "ಹಂಪಿ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ."
    for dropped in ("ಇದನ್ನೂ ಓದಿ", "ಈ movie", "©", "ಮುಖಪುಟ", "ಸರಿ"):
        assert out[find(dropped)] is None, dropped
    assert out[find("ಡಾ.")] == "ಡಾ. ರಾಜ್ಕುಮಾರ್ ಕನ್ನಡ ಚಿತ್ರರಂಗದ ಮೇರು ನಟ."
    kept = [v for v in out.values() if v]
    assert len(kept) >= 18


def test_clean_file_logs_rules(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(C, "OUTPUTS", tmp_path)
    inp = tmp_path / "in.txt"
    inp.write_text("ಇದನ್ನೂ ಓದಿ: ಸುದ್ದಿ\n\nಈ movie super ಆಗಿದೆ everyone watch\n\nಹಂಪಿ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ.\n",
                   encoding="utf-8")
    out = tmp_path / "out.txt"
    C.clean_file(inp, out, "unit")
    assert out.read_text(encoding="utf-8") == "ಹಂಪಿ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ.\n"     # no leading blank lines
    log = json.loads((tmp_path / "logs" / "clean_unit.json").read_text(encoding="utf-8"))
    assert log["rules"]["r10_boilerplate"]["lines_dropped"] == 1
    assert log["rules"]["r08_code_mixing"]["lines_dropped"] == 1
    assert log["counts"]["lines_in"] == 3 and log["counts"]["lines_out"] == 1


def test_dedup_keeps_first_in_source_order(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    inter, clean = tmp_path / "interim", tmp_path / "clean"
    inter.mkdir()
    (inter / "indiccorp2.clean.txt").write_text("ಮೈಸೂರು ದಸರಾ ಹಬ್ಬ ಆಚರಣೆ.\n\nಹೊಸ ವಾಕ್ಯ ಇಲ್ಲಿದೆ.\n\nಹೊಸ  ವಾಕ್ಯ ಇಲ್ಲಿದೆ.\n",
                                                encoding="utf-8")
    (inter / "wiki.clean.txt").write_text("ಮೈಸೂರು ದಸರಾ ಹಬ್ಬ ಆಚರಣೆ.\nಎರಡನೇ ಪ್ಯಾರಾ ಇಲ್ಲಿದೆ.\n", encoding="utf-8")
    stats = dedup(inter, clean, tmp_path / "corpus_v1.txt", tmp_path / "dedup.json")
    assert (clean / "wiki.txt").read_text(encoding="utf-8") == "ಮೈಸೂರು ದಸರಾ ಹಬ್ಬ ಆಚರಣೆ.\nಎರಡನೇ ಪ್ಯಾರಾ ಇಲ್ಲಿದೆ.\n"
    assert (clean / "indiccorp2.txt").read_text(encoding="utf-8") == "ಹೊಸ ವಾಕ್ಯ ಇಲ್ಲಿದೆ.\n"
    assert stats["duplicates_by_pair"] == {"indiccorp2<-wiki": 1, "indiccorp2<-indiccorp2": 1}
    v1 = (tmp_path / "corpus_v1.txt").read_text(encoding="utf-8")
    assert v1 == "ಮೈಸೂರು ದಸರಾ ಹಬ್ಬ ಆಚರಣೆ.\nಎರಡನೇ ಪ್ಯಾರಾ ಇಲ್ಲಿದೆ.\n\nಹೊಸ ವಾಕ್ಯ ಇಲ್ಲಿದೆ.\n"


def test_mine_boilerplate_counts_documents(tmp_path, monkeypatch):
    import src.common.io_utils as io
    monkeypatch.setattr(io, "LOG_DIR", tmp_path / "logs")
    f = tmp_path / "news.txt"
    docs = [f"ಸುದ್ದಿ ಸಂಖ್ಯೆ {i} ಇಲ್ಲಿದೆ.\nಇದನ್ನೂ ಓದಿ: ಇತರ ಸುದ್ದಿ\nಇದನ್ನೂ ಓದಿ: ಇತರ ಸುದ್ದಿ" for i in range(5)]
    f.write_text("\n\n".join(docs) + "\n", encoding="utf-8")
    rows = mine([f], min_docs=3, top=10, max_words=30, out=tmp_path / "cand.tsv")
    assert rows == [(5, "ಇದನ್ನೂ ಓದಿ: ಇತರ ಸುದ್ದಿ", "news")]      # counted once per document


def test_profile_kannada_word_share(tmp_path):
    assert kannada_word_share({"kn": 98, "latin": 2, "punct": 50, "num": 10}) == 0.98
    f = tmp_path / "p.txt"
    f.write_text("ಕನ್ನಡ ಭಾಷೆ ಸುಂದರ.\nಈ movie ಚೆನ್ನಾಗಿದೆ.\n", encoding="utf-8")
    p = profile(f)
    assert p["token_classes"]["kn"] == 5 and p["token_classes"]["latin"] == 1
    assert p["kannada_word_share_pct"] == round(100 * 5 / 6, 3)


def test_r10_menu_pattern_is_fast_on_long_pipe_lists():
    import time
    r10 = C.make_r10(C.load_boilerplate())
    line = " | ".join(f"{i} - ಕ್ಷೇತ್ರ ಸಂಖ್ಯೆ" for i in range(80)) + " ಮತ್ತು ಇನ್ನೂ ಅನೇಕ ಕ್ಷೇತ್ರಗಳ ವಿವರ"
    t0 = time.time()
    r10(line)
    r10(line + "x" * 30)
    assert time.time() - t0 < 0.5


def test_removal_rules_renormalize(rules):
    # ZWNJ between the two halves of ೊ (U+0CC6 U+0CC2) survives NFC, then joins when removed
    line = "ಕನ್ನಡ ಕೆ‌ೂಡು ಎಂಬ ಪದ ಮತ್ತು <​count> ಗುರುತು"
    out = run(line, rules)
    assert unicodedata.is_normalized("NFC", out) and "ೊ" in out
    assert "<count>" not in out
    assert unicodedata.is_normalized("NFC", run("ಮಳೆ ಕೆೂಡು ಬಂತು ಇಂದು", rules))
