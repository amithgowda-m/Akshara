"""The ONE tokenizer (PRD section 5.1). Import it everywhere; never re-implement."""
import re

from .kannada import KN_DIGITS, KN_LETTERS, normalize, token_class

_TOKEN = re.compile(
    rf"[0-9{KN_DIGITS}]+(?:[.,:][0-9{KN_DIGITS}]+)*"   # numbers: 3.5, ೨೦೨೪
    rf"|[{KN_LETTERS}]+"                               # Kannada word incl. marks
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"                       # Latin word
    r"|\.\.\.|…|\S")                                   # ellipsis, any other char


def tokenize(line: str, do_normalize: bool = True) -> list[str]:
    return _TOKEN.findall(normalize(line) if do_normalize else line)


def kannada_words(line: str, do_normalize: bool = True) -> list[str]:
    return [t for t in tokenize(line, do_normalize) if token_class(t) == "kn"]


def classify_tokens(tokens: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in tokens:
        cls = token_class(t)
        counts[cls] = counts.get(cls, 0) + 1
    return counts
