"""Tests for all 7 tabs of the offline Gradio demo (PRD step 15)."""
from src.apps.demo.app import (
    classify_tab,
    clean_and_segment_text,
    corpus_overview_md,
    embedding_neighbours_tab,
    lm_predict_tab,
    lookup_word_freq,
    ner_tab,
    tokenize_text_tab,
)


def test_demo_tab_handlers_offline():
    overview = corpus_overview_md()
    assert "Corpus v1" in overview or "missing" in overview

    freq_msg = lookup_word_freq("ಮತ್ತು")
    assert "ಮತ್ತು" in freq_msg

    cleaned, sents = clean_and_segment_text("<p>ಡಾ. ರಾಜ್‌ಕುಮಾರ್ ನಟ. ಬೆಂಗಳೂರು ರಾಜಧಾನಿ!</p>")
    assert "ಡಾ. ರಾಜ್ಕುಮಾರ್" in cleaned and "<p>" not in cleaned
    assert "1." in sents and "2." in sents

    tok_res = tokenize_text_tab("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು")
    assert "Subwords:" in tok_res

    emb_res = embedding_neighbours_tab("ಕರ್ನಾಟಕ")
    assert isinstance(emb_res, str) and len(emb_res) > 0

    lm_res = lm_predict_tab("ಬೆಂಗಳೂರಿನಲ್ಲಿ", mode="next_words", model="missing_lm")
    assert "model not trained yet" in lm_res

    clf_res = classify_tab("ಭಾರತ ತಂಡವು ಕ್ರಿಕೆಟ್ ಪಂದ್ಯ ಗೆದ್ದಿತು.")
    assert isinstance(clf_res, dict) and len(clf_res) > 0

    hi, table = ner_tab("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಸ್ರೋ ಸಭೆ ನಡೆಯಿತು.", model="gazetteer")
    assert any(ent == "LOC" for _, ent in hi)
    assert "B-LOC" in table and "B-ORG" in table


def test_gradio_blocks_build():
    import pytest

    pytest.importorskip("gradio")
    from src.apps.demo.app import build_demo

    demo = build_demo()
    assert demo is not None
