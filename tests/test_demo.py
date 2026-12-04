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


def test_fastapi_web_studio_routes():
    from fastapi.testclient import TestClient
    from src.apps.demo.app import create_web_app

    client = TestClient(create_web_app())
    r_home = client.get("/")
    assert r_home.status_code == 200 and "Akshara" in r_home.text

    r_corp = client.get("/api/corpus")
    assert r_corp.status_code == 200 and "plots" in r_corp.json()

    r_seg = client.post("/api/clean-segment", json={"text": "ಡಾ. ರಾಜ್‌ಕುಮಾರ್ ನಟ. ಬೆಂಗಳೂರು ರಾಜಧಾನಿ!"})
    assert r_seg.status_code == 200 and len(r_seg.json()["sentences"]) == 2

    r_tok = client.post("/api/tokenize", json={"text": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು", "model": "chosen"})
    assert r_tok.status_code == 200 and r_tok.json()["piece_count"] >= 3

    r_ner = client.post("/api/ner", json={"text": "ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಸ್ರೋ ಸಭೆ ನಡೆಯಿತು.", "model": "gazetteer"})
    assert r_ner.status_code == 200 and any(t["entity"] == "LOC" for t in r_ner.json()["tokens"])

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    r_tok_cmp = client.post("/api/tokenize/compare", json={"text": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು"})
    assert r_tok_cmp.status_code == 200 and len(r_tok_cmp.json()["models"]) >= 2

    r_clf_cmp = client.post("/api/classify/compare", json={"text": "ಭಾರತ ಕ್ರಿಕೆಟ್ ತಂಡ ಗೆದ್ದಿತು"})
    assert r_clf_cmp.status_code == 200 and "models" in r_clf_cmp.json()

    r_pipe = client.post("/api/pipeline", json={"text": "ಬೆಂಗಳೂರಿನಲ್ಲಿ ವಿರಾಟ್ ಕೊಹ್ಲಿ ಕ್ರಿಕೆಟ್ ಆಡಿದರು.", "model": "best"})
    assert r_pipe.status_code == 200 and "latency_ms" in r_pipe.json() and len(r_pipe.json()["sentences"]) >= 1
