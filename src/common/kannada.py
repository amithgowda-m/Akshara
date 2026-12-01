"""Kannada script facts shared by every stage (PRD section 4.1).

Kannada block: U+0C80-U+0CFF. Digits: U+0CE6-U+0CEF. A word is letters plus
combining marks (vowel signs, virama U+0CCD, anusvara, visarga).
"""
import re
import unicodedata

KN_DIGITS = "\u0CE6-\u0CEF"                      # ೦-೯
KN_LETTERS = "\u0C80-\u0CE5\u0CF0-\u0CFF"        # Kannada block minus digits
VIRAMA = "\u0CCD"
# zero-width space, ZWNJ, ZWJ, word joiner, BOM, soft hyphen
ZERO_WIDTH = "\u200B\u200C\u200D\u2060\uFEFF\u00AD"

_ZW = re.compile(f"[{ZERO_WIDTH}]")
_WS = re.compile(r"[ \t\u00A0\u2000-\u200A\u202F\u205F\u3000]+")
_CTRL = re.compile(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]")
_KN_WORD = re.compile(f"^[{KN_LETTERS}]+$")
_NUM = re.compile(f"^[0-9{KN_DIGITS}]+([.,:][0-9{KN_DIGITS}]+)*$")
_LATIN = re.compile(r"^[A-Za-z]+('[A-Za-z]+)?$")


def _is_kn(c: str) -> bool:
    return "\u0C80" <= c <= "\u0CFF"


def normalize(text: str, strip_zero_width: bool = True) -> str:
    """NFC, drop control chars, optionally drop zero-width chars, collapse spaces."""
    text = unicodedata.normalize("NFC", text)
    text = _CTRL.sub("", text)
    if strip_zero_width:
        text = _ZW.sub("", text)
    return _WS.sub(" ", text).strip()


def count_zero_width(text: str) -> int:
    return len(_ZW.findall(text))


def token_class(tok: str) -> str:
    """One of: kn, num, latin, punct, mixed, other."""
    if _KN_WORD.match(tok):
        return "kn"
    if _NUM.match(tok):
        return "num"
    if _LATIN.match(tok):
        return "latin"
    if tok and all(unicodedata.category(c)[0] in "PS" for c in tok):
        return "punct"
    kn = any(_is_kn(c) for c in tok)
    other = any(c.isalpha() and not _is_kn(c) for c in tok)
    return "mixed" if kn and other else "other"


def kannada_letter_ratio(line: str) -> float:
    """Share of letters/marks in the line that are Kannada (0.0 if no letters)."""
    letters = [c for c in line if unicodedata.category(c)[0] in "LM"]
    return sum(_is_kn(c) for c in letters) / len(letters) if letters else 0.0


def aksharas(word: str) -> list[str]:
    """Grapheme clusters: marks join the current cluster; a virama joins the next consonant."""
    out: list[str] = []
    for c in word:
        mark = unicodedata.category(c) in ("Mn", "Mc", "Me")
        if out and (mark or out[-1].endswith(VIRAMA)):
            out[-1] += c
        else:
            out.append(c)
    return out


def akshara_len(word: str) -> int:
    return len(aksharas(word))
