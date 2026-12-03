"""1- to N-gram language models with add-k and interpolated Kneser-Ney smoothing (PRD step 11).

    python -m src.models.lm.ngram --train data/final/train.txt --heldout data/final/heldout.txt
                                  --unit word --max-n 4 --max-tokens 5000000
"""
import argparse
import gzip
import itertools
import json
import math
import pickle
from collections import Counter
from pathlib import Path

from ...common.io_utils import StageLog, open_out, read_lines
from ...common.kannada import aksharas
from ...common.tokenizer import tokenize
from ..runs import RUNS_PATH, log_run
from ..tokenizers.predict import load_processor
from .bpc import bpc_from_nats, count_heldout_chars, ppl_from_nats

ROOT = Path(__file__).resolve().parents[3]
UNK = "<UNK>"
BOS = "<s>"
EOS = "</s>"


def tokenize_unit(line: str, unit: str, sp=None) -> list[str]:
    line = line.strip()
    if not line:
        return []
    if unit == "word":
        return tokenize(line, do_normalize=False)
    if unit == "subword":
        if sp is None:
            raise ValueError("SentencePiece processor required for unit='subword'")
        return sp.encode_as_pieces(line)
    if unit == "char":
        return list(line)
    if unit == "akshara":
        return aksharas(line)
    raise ValueError(f"Unknown unit: {unit}")


class NGramModel:
    """N-gram LM supporting add-k and interpolated Kneser-Ney smoothing (orders 1..max_n)."""

    def __init__(self, max_n: int = 4, unit: str = "word", min_count: int = 2, spm_model: str = "chosen"):
        self.max_n = max_n
        self.unit = unit
        self.min_count = min_count
        self.spm_model = spm_model
        self.vocab: dict[str, int] = {UNK: 0, BOS: 1, EOS: 2}
        self.id_to_tok: list[str] = [UNK, BOS, EOS]
        self.counts: list[Counter] = [Counter() for _ in range(max_n + 1)]  # index k = k-gram counts
        self.total_unigrams = 0
        self.num_sentences = 0
        # Kneser-Ney auxiliary tables
        self.discounts: dict[int, float] = {}
        self.followers: list[Counter] = [Counter() for _ in range(max_n + 1)]  # N1+(h .) for order k
        self.cont_counts: list[Counter] = [Counter() for _ in range(max_n + 1)]  # N1+(. w_context) for inner orders
        self.cont_followers: list[Counter] = [Counter() for _ in range(max_n + 1)]  # N1+(. h .) for inner orders
        self.total_bigrams_unique = 0

    def _get_or_add(self, tok: str) -> int:
        idx = self.vocab.get(tok)
        if idx is None:
            idx = len(self.id_to_tok)
            self.vocab[tok] = idx
            self.id_to_tok.append(tok)
        return idx

    def fit(self, train_path: Path, max_tokens: int = 5_000_000) -> dict:
        sp = load_processor(self.spm_model) if self.unit == "subword" else None

        # Pass 1: build token frequencies (respecting max_tokens) to map rare tokens to <UNK>
        raw_freq: Counter = Counter()
        toks_seen = 0
        sents_seen = 0
        for line in read_lines(train_path):
            toks = tokenize_unit(line, self.unit, sp)
            if not toks:
                continue
            if max_tokens and toks_seen + len(toks) > max_tokens:
                toks = toks[: max_tokens - toks_seen]
            raw_freq.update(toks)
            toks_seen += len(toks)
            sents_seen += 1
            if max_tokens and toks_seen >= max_tokens:
                break

        for tok, cnt in raw_freq.items():
            if cnt >= self.min_count:
                self._get_or_add(tok)
        del raw_freq

        # Pass 2: collect 1..max_n-gram counts
        bos_id = self.vocab[BOS]
        eos_id = self.vocab[EOS]
        unk_id = self.vocab[UNK]
        toks_seen2 = 0

        for line in read_lines(train_path):
            toks = tokenize_unit(line, self.unit, sp)
            if not toks:
                continue
            if max_tokens and toks_seen2 + len(toks) > max_tokens:
                toks = toks[: max_tokens - toks_seen2]
            toks_seen2 += len(toks)
            ids = [self.vocab.get(t, unk_id) for t in toks] + [eos_id]
            padded = [bos_id] * (self.max_n - 1) + ids

            # Unigrams count predicted tokens (excluding leading BOS padding, including EOS)
            self.counts[1].update((w,) for w in ids)
            self.total_unigrams += len(ids)

            for k in range(2, self.max_n + 1):
                offset = self.max_n - k
                c_k = self.counts[k]
                for i in range(offset, len(padded) - k + 1):
                    c_k[tuple(padded[i : i + k])] += 1

            if max_tokens and toks_seen2 >= max_tokens:
                break

        self.num_sentences = sents_seen
        self._build_kneser_ney_tables()
        return {"vocab_size": len(self.vocab), "tokens_seen": toks_seen2, "sentences": sents_seen}

    def _build_kneser_ney_tables(self) -> None:
        self.followers = [Counter() for _ in range(self.max_n + 1)]
        self.cont_counts = [Counter() for _ in range(self.max_n + 1)]
        self.cont_followers = [Counter() for _ in range(self.max_n + 1)]
        self.discounts = {}

        for k in range(2, self.max_n + 1):
            ck = self.counts[k]
            n1 = sum(1 for v in ck.values() if v == 1)
            n2 = sum(1 for v in ck.values() if v == 2)
            d = (n1 / (n1 + 2 * n2)) if (n1 + 2 * n2) > 0 else 0.75
            self.discounts[k] = min(0.9, max(0.1, d))

            fk = self.followers[k]
            for gram in ck:
                fk[gram[:-1]] += 1

            # Continuation counts for the (k-1)-gram suffix: N1+(. w_2..w_k)
            seen_suffix = self.cont_counts[k - 1]
            for gram in ck:
                seen_suffix[gram[1:]] += 1

        # Unique bigrams for lowest-order continuation denominator
        self.total_bigrams_unique = len(self.counts[2]) if self.max_n >= 2 else len(self.counts[1])
        for m in range(2, self.max_n):
            cf = self.cont_followers[m]
            for gram in self.cont_counts[m]:
                cf[gram[:-1]] += 1

    def _context_count(self, order: int, h: tuple[int, ...]) -> int:
        if h == (self.vocab[BOS],) * (order - 1):
            return self.num_sentences
        return self.counts[order - 1].get(h, 0)

    def prob_add_k(self, ctx: tuple[int, ...], word: int, n: int, k_smooth: float = 0.1) -> float:
        v_size = len(self.vocab) - 1  # BOS is conditioning-only, never predicted
        if n == 1:
            num = self.counts[1].get((word,), 0) + k_smooth
            den = self.total_unigrams + k_smooth * v_size
            return num / den
        h = ctx[-(n - 1) :]
        c_hw = self.counts[n].get(h + (word,), 0)
        c_h = self._context_count(n, h)
        return (c_hw + k_smooth) / (c_h + k_smooth * v_size)

    def prob_kn(self, ctx: tuple[int, ...], word: int, n: int) -> float:
        v_size = len(self.vocab) - 1
        if n == 1:
            # Standalone 1-gram fallback (add-0.1 smoothed unigram)
            return (self.counts[1].get((word,), 0) + 0.1) / (self.total_unigrams + 0.1 * v_size)

        return self._kn_rec(ctx[-(n - 1) :], word, n, top_n=n)

    def _kn_rec(self, h: tuple[int, ...], word: int, order: int, top_n: int) -> float:
        if order == 1:
            if self.total_bigrams_unique <= 0:
                return 1.0 / max(1, len(self.vocab) - 1)
            c_cont = self.cont_counts[1].get((word,), 0)
            # Small floor guarantees positive probability if <UNK> had 0 bigram predecessors
            return max(c_cont / self.total_bigrams_unique, 1e-9)

        d = self.discounts[order]
        if order == top_n:
            c_h = self._context_count(order, h)
            if c_h == 0:
                return self._kn_rec(h[1:], word, order - 1, top_n)
            c_hw = self.counts[order].get(h + (word,), 0)
            n1_plus = self.followers[order].get(h, 0)
        else:
            c_h = self._cont_context_total(order, h)
            if c_h == 0:
                return self._kn_rec(h[1:], word, order - 1, top_n)
            c_hw = self.cont_counts[order].get(h + (word,), 0)
            n1_plus = self.cont_followers[order].get(h, 0)

        first = max(c_hw - d, 0.0) / c_h
        lam = (d * n1_plus) / c_h
        return first + lam * self._kn_rec(h[1:], word, order - 1, top_n)

    def _cont_context_total(self, order: int, h: tuple[int, ...]) -> int:
        # Lazily build sum_w cont_counts[order][h + (w,)] per order
        cache = getattr(self, "_cont_ctx_cache", None)
        if cache is None:
            cache = {}
            for m in range(2, self.max_n):
                tot: Counter = Counter()
                for gram, val in self.cont_counts[m].items():
                    tot[gram[:-1]] += val
                cache[m] = tot
            self._cont_ctx_cache = cache
        return cache.get(order, {}).get(h, 0)

    def evaluate(
        self,
        heldout_path: Path,
        n: int,
        smoothing: str = "kn",
        k_smooth: float = 0.1,
        max_lines: int = 0,
    ) -> dict:
        sp = load_processor(self.spm_model) if self.unit == "subword" else None
        bos_id = self.vocab[BOS]
        eos_id = self.vocab[EOS]
        unk_id = self.vocab[UNK]

        _, total_chars = count_heldout_chars(heldout_path, max_lines=max_lines)
        total_nll = 0.0
        total_toks = 0
        oov_toks = 0

        lines = (l for l in read_lines(heldout_path) if l.strip())
        if max_lines > 0:
            lines = itertools.islice(lines, max_lines)

        for line in lines:
            toks = tokenize_unit(line, self.unit, sp)
            if not toks:
                continue
            ids = []
            for t in toks:
                tid = self.vocab.get(t)
                if tid is None:
                    oov_toks += 1
                    tid = unk_id
                ids.append(tid)
            ids.append(eos_id)
            ctx = [bos_id] * max(0, n - 1)
            for wid in ids:
                ctx_t = tuple(ctx[-(n - 1) :]) if n > 1 else ()
                p = self.prob_kn(ctx_t, wid, n) if smoothing == "kn" else self.prob_add_k(ctx_t, wid, n, k_smooth)
                total_nll -= math.log(max(p, 1e-12))
                total_toks += 1
                ctx.append(wid)

        return {
            "n": n,
            "smoothing": smoothing if smoothing == "kn" else f"add_{k_smooth}",
            "unit": self.unit,
            "heldout_tokens": total_toks,
            "heldout_chars": total_chars,
            "oov_tokens": oov_toks,
            "perplexity": round(ppl_from_nats(total_nll, total_toks), 4),
            "bpc": round(bpc_from_nats(total_nll, total_chars), 4),
        }

    def next_token_probs(self, prefix: str, n: int | None = None, top_k: int = 5) -> list[tuple[str, float]]:
        sp = load_processor(self.spm_model) if self.unit == "subword" else None
        n = n or self.max_n
        toks = tokenize_unit(prefix, self.unit, sp)
        unk_id = self.vocab[UNK]
        bos_id = self.vocab[BOS]
        eos_id = self.vocab[EOS]
        ids = [bos_id] * max(0, n - 1) + [self.vocab.get(t, unk_id) for t in toks]
        ctx = tuple(ids[-(n - 1) :]) if n > 1 else ()
        scored: list[tuple[str, float]] = []
        # Score top candidates from n-gram followers + top unigrams for speed
        cands: set[int] = set()
        if n > 1:
            for gram in self.counts[n]:
                if gram[:-1] == ctx:
                    cands.add(gram[-1])
        for (wid,), _ in self.counts[1].most_common(50):
            cands.add(wid)
        cands.discard(unk_id)
        cands.discard(bos_id)
        cands.discard(eos_id)
        for wid in cands:
            p = self.prob_kn(ctx, wid, n)
            scored.append((self.id_to_tok[wid], round(p, 6)))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


def run_ngram_ladder(
    train_path: Path,
    heldout_path: Path,
    *,
    unit: str = "word",
    max_n: int = 4,
    max_tokens: int = 5_000_000,
    min_count: int = 2,
    k_smooth: float = 0.1,
    spm_model: str = "chosen",
    max_heldout_lines: int = 0,
    out_path: Path | None = None,
    save_model: Path | None = None,
    runs_path: Path | None = RUNS_PATH,
) -> dict:
    out_path = out_path or (ROOT / "outputs" / "stats" / f"lm_ngram_{unit}.json")
    with StageLog(f"lm_ngram_{unit}", train=train_path, heldout=heldout_path, unit=unit, max_n=max_n) as log:
        lm = NGramModel(max_n=max_n, unit=unit, min_count=min_count, spm_model=spm_model)
        fit_stats = lm.fit(train_path, max_tokens=max_tokens)
        rows = []
        for n in range(1, max_n + 1):
            for sm in ("add_k", "kn"):
                if n == 1 and sm == "kn":
                    continue  # 1-gram has no KN history; add_k unigram is the baseline
                ev = lm.evaluate(heldout_path, n=n, smoothing=sm, k_smooth=k_smooth, max_lines=max_heldout_lines)
                rows.append(ev)
                mname = f"{n}gram_{unit}_{ev['smoothing']}"
                if runs_path is not None:
                    log_run("lm", mname, "perplexity", ev["perplexity"], runs_path=runs_path)
                    log_run("lm", mname, "bpc", ev["bpc"], runs_path=runs_path)
                print(f"  {mname}: ppl={ev['perplexity']} bpc={ev['bpc']}")

        if save_model is not None:
            save_model.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(save_model, "wb") as f:
                pickle.dump(lm, f)

        payload = {"unit": unit, "fit": fit_stats, "results": rows}
        with open_out(out_path) as f:
            json.dump(payload, f, indent=2)
        log.set(fit=fit_stats, runs=len(rows))
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "train.txt")
    ap.add_argument("--heldout", type=Path, default=ROOT / "data" / "final" / "heldout.txt")
    ap.add_argument("--unit", choices=["word", "subword", "char", "akshara"], default="word")
    ap.add_argument("--max-n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=5_000_000, help="0 = full train.txt")
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--k", type=float, default=0.1, help="add-k smoothing constant")
    ap.add_argument("--spm-model", default="chosen")
    ap.add_argument("--max-heldout-lines", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--no-runs-log", action="store_true")
    args = ap.parse_args(argv)
    run_ngram_ladder(
        args.train,
        args.heldout,
        unit=args.unit,
        max_n=args.max_n,
        max_tokens=args.max_tokens,
        min_count=args.min_count,
        k_smooth=args.k,
        spm_model=args.spm_model,
        max_heldout_lines=args.max_heldout_lines,
        out_path=args.out,
        save_model=args.save,
        runs_path=None if args.no_runs_log else RUNS_PATH,
    )


if __name__ == "__main__":
    main()
