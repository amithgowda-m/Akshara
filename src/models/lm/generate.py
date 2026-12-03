"""Generate continuations from 10 Kannada prompts and score spelling variants (PRD step 12).

    python -m src.models.lm.generate [--models lstm gpt] [--out outputs/lm_samples.md]
"""
import argparse
from pathlib import Path

from ...common.io_utils import StageLog, open_out
from .predict import generate, next_words, prefer_spelling

ROOT = Path(__file__).resolve().parents[3]

PROMPTS = [
    "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು",
    "ಕನ್ನಡ ಸಾಹಿತ್ಯದಲ್ಲಿ ವಚನ ಚಳವಳಿ",
    "ಭಾರತದ ಆರ್ಥಿಕ ಅಭಿವೃದ್ಧಿಯಲ್ಲಿ",
    "ಮೈಸೂರು ದಸರಾ ಮಹೋತ್ಸವವು",
    "ವಿಜ್ಞಾನ ಮತ್ತು ತಂತ್ರಜ್ಞಾನದ ಬೆಳವಣಿಗೆಯಿಂದ",
    "ಕಾವೇರಿ ನದಿಯು ಕೊಡಗಿನ",
    "ಗ್ರಾಮೀಣ ಪ್ರದೇಶಗಳಲ್ಲಿ ಶಿಕ್ಷಣದ ಮಟ್ಟವನ್ನು",
    "ಇಂದಿನ ಪಂದ್ಯದಲ್ಲಿ ಭಾರತೀಯ ಕ್ರಿಕೆಟ್ ತಂಡವು",
    "ಪರಿಸರ ಸಂರಕ್ಷಣೆ ನಮ್ಮೆಲ್ಲರ",
    "ಕನ್ನಡ ಚಿತ್ರರಂಗದ ಇತಿಹಾಸದಲ್ಲಿ",
]

SPELLING_PAIRS = [
    ("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರಿ ಮಳೆ ಸುರಿಯಿತು.", "ಬೆಂಗಳೂರಿನಲಿ ಬಾರಿ ಮಳೆ ಸುರಿಯಿತು."),
    ("ಸಂತೋಷದಿಂದ ಎಲ್ಲರೂ ಒಟ್ಟಾಗಿ ಸೇರಿದರು.", "ಸನ್ತೋಷದಿಂದ ಎಲ್ಲರೂ ಒಟ್ಟಾಗಿ ಸೇರಿದರು."),
    ("ಕರ್ನಾಟಕ ಸರ್ಕಾರದ ಹೊಸ ಯೋಜನೆ ಜಾರಿಯಾಗಿದೆ.", "ಕರ್ನಾಟಕ ಸರ್ಕರದ ಹೊಸ ಯೋಜನೆ ಜಾರಿಯಾಗಿದೆ."),
]


def run_generation(models: list[str], out_path: Path, max_new_tokens: int = 40,
                   temperature: float = 0.8, top_k: int = 50) -> None:
    lines = [
        "# Kannada Language Model Samples (model output)",
        "",
        f"Temperature={temperature}, top-k={top_k}, max_new_tokens={max_new_tokens}.",
        "Note: all continuations below are synthetic model outputs.",
        "",
    ]
    with StageLog("lm_generate", models=models, out=out_path) as log:
        for m in models:
            try:
                lines += [f"## Model: `{m}`", ""]
                for i, p in enumerate(PROMPTS, 1):
                    cont = generate(p, max_new_tokens=max_new_tokens, temperature=temperature, model=m, top_k=top_k)
                    nws = ", ".join(f"{w} ({pr:.3f})" for w, pr in next_words(p, k=5, model=m))
                    lines += [f"{i}. **Prompt:** {p}", f"   - **Output:** {cont}", f"   - **Next tokens:** {nws}", ""]
                    log.add(samples=1)
                lines += ["### Spelling Preference Check", "", "| Preferred | BPC (A) | BPC (B) |", "| --- | ---: | ---: |"]
                for a, b in SPELLING_PAIRS:
                    sp = prefer_spelling(a, b, model=m)
                    lines.append(f"| {sp['preferred']} | {sp['bpc_a']} | {sp['bpc_b']} |")
                lines.append("")
            except FileNotFoundError as e:
                lines += [f"## Model: `{m}` (not available: {e})", ""]

        with open_out(out_path) as f:
            f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["lstm", "gpt"])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "lm_samples.md")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    args = ap.parse_args(argv)
    run_generation(args.models, args.out, args.max_new_tokens, args.temperature, args.top_k)


if __name__ == "__main__":
    main()
