"""Offline 7-tab Gradio demo for Akshara (PRD step 15).

    python -m src.apps.demo.app [--port 7860]
"""
import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from ...common.kannada import aksharas, normalize
from ...common.tokenizer import classify_tokens, kannada_words, tokenize
from ...segment.segment import load_abbreviations, split_paragraph

ROOT = Path(__file__).resolve().parents[3]
STATS_DIR = ROOT / "outputs" / "stats"
PLOTS_DIR = ROOT / "plots"
_ABBR_CACHE = None


def _get_abbr():
    global _ABBR_CACHE
    if _ABBR_CACHE is None:
        _ABBR_CACHE = load_abbreviations(ROOT / "resources" / "kn_abbreviations.txt")
    return _ABBR_CACHE


def _read_json(name: str) -> dict:
    p = STATS_DIR / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_int(val) -> str:
    return f"{val:,}" if isinstance(val, int) else str(val)


def corpus_overview_md() -> str:
    """Return markdown summary of v0 vs v1 corpus statistics from outputs/stats/."""
    v0 = _read_json("profile_v0.json")
    v1 = _read_json("profile_v1.json")
    tt1 = _read_json("tt_v1.json")
    zh = _read_json("zipf_heaps_v1.json")
    if not v1 and not tt1:
        return "Corpus stats not generated yet (`outputs/stats/` missing)."
    hapax_pct = round(100.0 * float(tt1["hapax_share"]), 2) if "hapax_share" in tt1 else "N/A"
    zipf_slope = zh.get("zipf", {}).get("slope", "N/A")
    heaps_beta = zh.get("heaps", {}).get("beta", "N/A")
    lines = [
        "### Akshara Corpus Summary (`v0` vs `v1`)",
        f"- **Corpus v0 tokens:** `{_fmt_int(v0.get('tokens', 'N/A'))}`",
        f"- **Corpus v1 tokens:** `{_fmt_int(v1.get('tokens', 'N/A'))}` | **Kannada word share:** `{v1.get('kannada_word_share_pct', 'N/A')}%`",
        f"- **v1 Kannada words ($N$):** `{_fmt_int(tt1.get('tokens', 'N/A'))}` | **Types ($V$):** `{_fmt_int(tt1.get('types', 'N/A'))}`",
        f"- **Hapax legomena share:** `{hapax_pct}%` | **Zipf slope:** `{zipf_slope}` | **Heaps $\\beta$:** `{heaps_beta}`",
    ]
    return "\n".join(lines)


def lookup_word_freq(word: str) -> str:
    """Look up frequency/rank of a Kannada word in outputs/freq_v1.tsv or tt_v1.json top_50."""
    w = normalize(word)
    if not w:
        return "Enter a Kannada word."
    freq_tsv = ROOT / "outputs" / "freq_v1.tsv"
    if freq_tsv.exists():
        with open(freq_tsv, encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 5 and parts[1] == w:
                    return f"**{w}** — Rank: `{parts[0]}` | Freq: `{parts[2]}` | Cum%: `{parts[4]}%`"
        return f"**{w}** not found in `{freq_tsv.name}`."
    tt1 = _read_json("tt_v1.json")
    for item in tt1.get("top_50", []):
        if isinstance(item, dict) and item.get("type") == w:
            return f"**{w}** — Rank: `{item.get('rank')}` | Freq: `{item.get('freq')}` (from `tt_v1.json` top-50)"
        if isinstance(item, (list, tuple)) and len(item) >= 2 and item[0] == w:
            return f"**{w}** — Freq: `{item[1]}` (from `tt_v1.json` top-50)"
    return f"`outputs/freq_v1.tsv` is git-ignored and not on disk; `{w}` is not in `tt_v1.json` top-50."


def clean_and_segment_text(text: str) -> tuple[str, str]:
    """Normalize/clean raw text and segment into numbered Kannada sentences."""
    if not text or not text.strip():
        return "", ""
    from ...clean.clean import r01_markup, r04_zero_width, r05_control_space, r06_urls

    s = normalize(text, strip_zero_width=False)
    s, _ = r01_markup(s)
    s, _ = r04_zero_width(s)
    s, _ = r05_control_space(s)
    s, _ = r06_urls(s)
    s = normalize(s)
    sents = split_paragraph(s, _get_abbr())
    toks = tokenize(s, do_normalize=False)
    cls = classify_tokens(toks)
    cleaned_info = f"**Cleaned text:**\n{s}\n\n**Token classes:** `{cls}`"
    sents_out = "\n".join(f"{i}. {sent}" for i, sent in enumerate(sents, 1))
    return cleaned_info, sents_out


def tokenize_text_tab(text: str, spm_model: str = "chosen") -> str:
    """Segment text with SentencePiece + canonical words + akshara breakdown."""
    s = normalize(text)
    if not s:
        return "Enter Kannada text."
    try:
        from ...models.tokenizers.predict import segment

        pieces = segment(s, model=spm_model)
    except Exception as exc:
        return f"model not trained yet ({exc})"
    words = kannada_words(s, do_normalize=False)
    fert = round(len(pieces) / max(1, len(words)), 3) if words else 0.0
    ak_list = [aksharas(w) for w in words[:8]]
    return (
        f"**Model:** `{spm_model}` | **Pieces:** `{len(pieces)}` | **Kannada words:** `{len(words)}` | **Fertility:** `{fert}`\n\n"
        f"**Subwords:** `{' | '.join(pieces)}`\n\n"
        f"**Aksharas (first 8 words):** `{ak_list}`"
    )


def embedding_neighbours_tab(word: str, model: str = "ft_sg_300", k: int = 8) -> str:
    try:
        from ...models.embeddings.predict import neighbours

        res = neighbours(word, k=int(k), model=model)
    except FileNotFoundError:
        return "model not trained yet (missing `models/emb/`)"
    except Exception as exc:
        return f"model not trained yet ({exc})"
    if not res:
        return f"No neighbours found for `{word}` in `{model}` (OOV or empty)."
    return "\n".join(f"{i}. **{w}** (`{sc:.4f}`)" for i, (w, sc) in enumerate(res, 1))


def embedding_analogy_tab(a: str, b: str, c: str, model: str = "ft_sg_300", k: int = 5) -> str:
    try:
        from ...models.embeddings.predict import analogy

        res = analogy(a, b, c, k=int(k), model=model)
    except FileNotFoundError:
        return "model not trained yet (missing `models/emb/`)"
    except Exception as exc:
        return f"model not trained yet ({exc})"
    if not res:
        return "Analogy terms missing from vocabulary or model not trained yet."
    return "\n".join(f"{i}. **{w}** (`{sc:.4f}`)" for i, (w, sc) in enumerate(res, 1))


def lm_predict_tab(prompt: str, mode: str = "next_words", model: str = "gpt_6l_6h_384d_v1") -> str:
    try:
        from ...models.lm.predict import bpc, generate, next_words

        if mode == "next_words":
            preds = next_words(prompt, k=5, model=model)
            return "\n".join(f"{i}. `{tok}` (`{p:.4f}`)" for i, (tok, p) in enumerate(preds, 1)) or "No predictions."
        if model.startswith("ngram"):
            return "Statistical `ngram_subword` supports `next_words`; switch to a neural checkpoint (`gpt_6l_6h_384d_v1` / `lstm_2x512_v1`) for `generate` or neural `bpc`."
        if mode == "generate":
            return generate(prompt, max_new_tokens=40, temperature=0.8, model=model)
        val = bpc(prompt, model=model)
        return f"**BPC ({model}):** `{val:.4f}`"
    except FileNotFoundError:
        return "model not trained yet (missing `models/lm/`)"
    except Exception as exc:
        return f"model not trained yet ({exc})"


def classify_tab(text: str, model: str = "best") -> dict[str, float] | str:
    from ..classify.predict import classify

    buf = io.StringIO()
    with redirect_stdout(buf):
        res = classify(text, model=model)
    if not res:
        msg = buf.getvalue().strip() or "model not trained yet"
        return {msg: 0.0}
    return {lbl: prob for lbl, prob in res}


def ner_tab(text: str, model: str = "crf") -> tuple[list[tuple[str, str]], str]:
    from ..ner.predict import tag

    buf = io.StringIO()
    with redirect_stdout(buf):
        pairs = tag(text, model=model)
    if not pairs:
        msg = buf.getvalue().strip() or "model not trained yet"
        return [], msg

    highlighted = []
    for tok, tg in pairs:
        ent = None if tg == "O" else tg.split("-", 1)[-1]
        highlighted.append((tok + " ", ent))
    table = "\n".join(f"- `{tok}` → `{tg}`" for tok, tg in pairs)
    return highlighted, table


def build_demo():
    """Construct the 7-tab Gradio Blocks interface."""
    import gradio as gr

    with gr.Blocks(title="Akshara — Kannada NLP Suite") as demo:
        gr.Markdown("# Akshara — Kannada NLP Pipeline Demo")

        with gr.Tab("1. Corpus Explorer"):
            gr.Markdown(corpus_overview_md())
            with gr.Row():
                w_in = gr.Textbox(label="Lookup Kannada Word", value="ಮತ್ತು")
                w_btn = gr.Button("Lookup Rank & Freq")
            w_out = gr.Markdown()
            w_btn.click(lookup_word_freq, inputs=w_in, outputs=w_out)
            plot_files = [
                str(PLOTS_DIR / p)
                for p in ("zipf.png", "heaps.png", "coverage_v1.png", "heldout_oov.png")
                if (PLOTS_DIR / p).exists()
            ]
            if plot_files:
                gr.Gallery(value=plot_files, label="Corpus Plots", columns=2)

        with gr.Tab("2. Clean & Segment"):
            cs_in = gr.Textbox(
                label="Raw Kannada Paragraph",
                value="<p>ಡಾ. ರಾಜ್‌ಕುಮಾರ್ ಕನ್ನಡ ಚಿತ್ರರಂಗದ ಮೇರು ನಟ. ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ!</p>",
                lines=3,
            )
            cs_btn = gr.Button("Clean & Segment")
            cs_clean = gr.Markdown(label="Cleaned")
            cs_sents = gr.Textbox(label="Sentences", lines=5)
            cs_btn.click(clean_and_segment_text, inputs=cs_in, outputs=[cs_clean, cs_sents])

        with gr.Tab("3. Tokenizer"):
            tok_in = gr.Textbox(label="Kannada Text", value="ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು ಮನೆಗಳಲ್ಲಿ")
            tok_model = gr.Dropdown(["chosen", "kn_unigram_8k", "kn_unigram_16k", "kn_unigram_32k", "kn_bpe_16k"], value="chosen", label="SentencePiece Model")
            tok_btn = gr.Button("Segment Subwords")
            tok_out = gr.Markdown()
            tok_btn.click(tokenize_text_tab, inputs=[tok_in, tok_model], outputs=tok_out)

        with gr.Tab("4. Embeddings"):
            with gr.Row():
                emb_w = gr.Textbox(label="Word", value="ಕರ್ನಾಟಕ")
                emb_m = gr.Dropdown(["ft_sg_300", "w2v_sg_300", "w2v_cbow_300"], value="ft_sg_300", label="Embedding")
            emb_btn = gr.Button("Nearest Neighbours")
            emb_out = gr.Markdown()
            emb_btn.click(embedding_neighbours_tab, inputs=[emb_w, emb_m], outputs=emb_out)
            with gr.Row():
                a_in = gr.Textbox(label="a", value="ಮನೆ")
                b_in = gr.Textbox(label="b", value="ಮನೆಗಳು")
                c_in = gr.Textbox(label="c", value="ಮರ")
            an_btn = gr.Button("Solve a : b :: c : ?")
            an_out = gr.Markdown()
            an_btn.click(embedding_analogy_tab, inputs=[a_in, b_in, c_in, emb_m], outputs=an_out)

        with gr.Tab("5. Language Model"):
            lm_in = gr.Textbox(label="Kannada Prefix / Sentence", value="ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಂದು")
            lm_mode = gr.Radio(["next_words", "generate", "bpc"], value="next_words", label="Mode")
            lm_default = "gpt_6l_6h_384d_v1" if (ROOT / "models" / "lm" / "gpt_6l_6h_384d_v1").exists() else "ngram_subword"
            lm_m = gr.Dropdown(["ngram_subword", "gpt_6l_6h_384d_v1", "lstm_2x512_v1"], value=lm_default, label="Model")
            lm_btn = gr.Button("Run LM")
            lm_out = gr.Markdown()
            lm_btn.click(lm_predict_tab, inputs=[lm_in, lm_mode, lm_m], outputs=lm_out)

        with gr.Tab("6. Classifier"):
            clf_in = gr.Textbox(label="Kannada News Text", value="ಭಾರತ ತಂಡವು ಕ್ರಿಕೆಟ್ ಪಂದ್ಯದಲ್ಲಿ ಭರ್ಜರಿ ಜಯ ಸಾಧಿಸಿದೆ.", lines=3)
            clf_m = gr.Dropdown(["best", "indicnlp_news_tfidf_linsvc", "indicnlp_news_tfidf_logreg", "indicnlp_news_indicbertv2_s42", "indicnlp_news_cnn_random_tuned_s42", "indicnlp_news_bilstm_fasttext_tuned_s42"], value="best", label="Classifier")
            clf_btn = gr.Button("Classify")
            clf_out = gr.Label(label="Predicted Category")
            clf_btn.click(classify_tab, inputs=[clf_in, clf_m], outputs=clf_out)

        with gr.Tab("7. NER"):
            ner_in = gr.Textbox(label="Kannada Sentence", value="ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಸ್ರೋ ವಿಜ್ಞಾನಿಗಳ ಸಭೆ ನಡೆಯಿತು.")
            ner_m = gr.Dropdown(["bilstm_crf", "crf", "indicbert_v2", "crf_no_suffix", "gazetteer"], value="bilstm_crf" if (ROOT / "models" / "ner" / "bilstm_crf").exists() else "crf", label="NER Model")
            ner_btn = gr.Button("Tag Entities")
            ner_hi = gr.HighlightedText(label="Entities (PER / LOC / ORG)")
            ner_md = gr.Markdown()
            ner_btn.click(ner_tab, inputs=[ner_in, ner_m], outputs=[ner_hi, ner_md])

    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args(argv)
    demo = build_demo()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
