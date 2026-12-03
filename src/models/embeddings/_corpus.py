"""Shared streaming corpus iterable and vector-loader helpers for embeddings (PRD step 10)."""
from pathlib import Path

from gensim.models import FastText, KeyedVectors
from gensim.models.fasttext import load_facebook_vectors

from ...common.io_utils import read_lines
from ...common.tokenizer import kannada_words


class KannadaSentenceCorpus:
    """Streaming, re-iterable sentence corpus yielding tokenized Kannada word lists."""

    def __init__(self, path: Path, max_tokens: int = 0, do_normalize: bool = False):
        self.path = Path(path)
        self.max_tokens = max_tokens
        self.do_normalize = do_normalize
        self.last_tokens = 0
        self.last_sentences = 0

    def __iter__(self):
        toks = 0
        sents = 0
        for line in read_lines(self.path):
            if not line.strip():
                continue
            words = kannada_words(line, do_normalize=self.do_normalize)
            if not words:
                continue
            if self.max_tokens and toks + len(words) > self.max_tokens:
                rem = self.max_tokens - toks
                if rem > 0:
                    yield words[:rem]
                    toks += rem
                    sents += 1
                break
            yield words
            toks += len(words)
            sents += 1
        self.last_tokens = toks
        self.last_sentences = sents


def load_vectors(path: Path) -> KeyedVectors:
    """Load gensim .kv, gensim FastText .bin, Facebook cc.kn.300.bin, or .vec/.txt."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".kv":
        return KeyedVectors.load(str(path), mmap="r")
    if suf in (".vec", ".txt"):
        return KeyedVectors.load_word2vec_format(str(path), binary=False)
    if suf == ".bin":
        try:
            model = FastText.load(str(path))
            return model.wv
        except Exception:
            return load_facebook_vectors(str(path))
    return KeyedVectors.load(str(path))
