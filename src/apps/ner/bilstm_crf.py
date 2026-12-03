"""PyTorch BiLSTM-CRF with FastText vectors + akshara char CNN for Kannada NER (PRD step 14).

    python -m src.apps.ner.bilstm_crf --train data/final/ner/naamapadam/train.conll \
        --dev data/final/ner/naamapadam/dev.conll --test data/final/ner/naamapadam/test.conll
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ...common.io_utils import StageLog
from ...common.kannada import aksharas, normalize
from ...models.runs import RUNS_PATH, log_run
from .gazetteer import read_conll

ROOT = Path(__file__).resolve().parents[3]
NER_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
TAG2ID = {t: i for i, t in enumerate(NER_TAGS)}
ID2TAG = {i: t for i, t in enumerate(NER_TAGS)}


def _build_ner_vocabs(train_sents: list[list[str]], min_freq: int = 2, max_word_len: int = 16):
    w_counts = Counter()
    c_counts = Counter()
    for sent in train_sents:
        for raw in sent:
            w = normalize(raw)
            w_counts[w] += 1
            for ak in aksharas(w)[:max_word_len]:
                c_counts[ak] += 1

    eff_min = 1 if len(train_sents) < 200 else min_freq
    word_vocab = {"<pad>": 0, "<unk>": 1}
    for w, cnt in w_counts.most_common():
        if cnt >= eff_min:
            word_vocab[w] = len(word_vocab)

    char_vocab = {"<pad>": 0, "<unk>": 1}
    for ak, cnt in c_counts.most_common():
        if cnt >= 1:
            char_vocab[ak] = len(char_vocab)
    return word_vocab, char_vocab


def build_bilstm_crf(cfg: dict, emb_matrix=None):
    import torch
    import torch.nn as nn

    class LinearChainCRF(nn.Module):
        def __init__(self, num_tags: int):
            super().__init__()
            self.num_tags = num_tags
            self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.1)
            self.start_trans = nn.Parameter(torch.randn(num_tags) * 0.1)
            self.end_trans = nn.Parameter(torch.randn(num_tags) * 0.1)

        def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # emissions: (B, L, C), tags: (B, L), mask: (B, L) bool
            B, L, C = emissions.shape
            score = self.start_trans[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)
            for t in range(1, L):
                m = mask[:, t].float()
                emit_t = emissions[:, t].gather(1, tags[:, t].unsqueeze(1)).squeeze(1)
                trans_t = self.transitions[tags[:, t - 1], tags[:, t]]
                score = score + (emit_t + trans_t) * m
            last_idx = mask.long().sum(dim=1) - 1
            last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
            score = score + self.end_trans[last_tags]

            # Forward partition (log-sum-exp)
            alpha = self.start_trans.unsqueeze(0) + emissions[:, 0]  # (B, C)
            for t in range(1, L):
                m = mask[:, t].unsqueeze(1)
                emit_t = emissions[:, t].unsqueeze(1)  # (B, 1, C)
                next_alpha = torch.logsumexp(alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emit_t, dim=1)
                alpha = torch.where(m, next_alpha, alpha)
            log_z = torch.logsumexp(alpha + self.end_trans.unsqueeze(0), dim=1)
            return (log_z - score).mean()

        def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
            B, L, C = emissions.shape
            viterbi = self.start_trans.unsqueeze(0) + emissions[:, 0]
            backpointers = []
            for t in range(1, L):
                m = mask[:, t].unsqueeze(1)
                scores = viterbi.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, C_prev, C_curr)
                best_scores, best_prev = scores.max(dim=1)
                next_vit = best_scores + emissions[:, t]
                viterbi = torch.where(m, next_vit, viterbi)
                backpointers.append(best_prev)

            viterbi = viterbi + self.end_trans.unsqueeze(0)
            best_last = viterbi.argmax(dim=1).tolist()
            lengths = mask.long().sum(dim=1).tolist()
            paths: list[list[int]] = []
            for b in range(B):
                seq_len = lengths[b]
                cur = best_last[b]
                path = [cur]
                for t in range(seq_len - 2, -1, -1):
                    cur = int(backpointers[t][b, cur].item())
                    path.append(cur)
                path.reverse()
                paths.append(path)
            return paths

    class BiLSTMCRF(nn.Module):
        def __init__(self):
            super().__init__()
            vocab_size = int(cfg["vocab_size"])
            char_vocab_size = int(cfg["char_vocab_size"])
            embed_dim = int(cfg["embed_dim"])
            char_dim = int(cfg.get("char_dim", 32))
            char_filters = int(cfg.get("char_filters", 50))
            hidden_dim = int(cfg.get("hidden_dim", 128))
            num_tags = int(cfg["num_tags"])
            dropout = float(cfg.get("dropout", 0.3))

            self.word_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            if emb_matrix is not None:
                self.word_emb.weight.data.copy_(torch.from_numpy(emb_matrix))
            self.char_emb = nn.Embedding(char_vocab_size, char_dim, padding_idx=0)
            self.char_conv = nn.Conv1d(char_dim, char_filters, kernel_size=3, padding=1)
            self.drop = nn.Dropout(dropout)
            self.lstm = nn.LSTM(
                embed_dim + char_filters,
                hidden_dim,
                num_layers=1,
                bidirectional=True,
                batch_first=True,
            )
            self.fc = nn.Linear(hidden_dim * 2, num_tags)
            self.crf = LinearChainCRF(num_tags)

        def _emissions(self, word_ids, char_ids):
            B, L, W = char_ids.shape
            ce = self.char_emb(char_ids.view(B * L, W)).transpose(1, 2)
            cf = torch.relu(self.char_conv(ce)).max(dim=2).values.view(B, L, -1)
            we = self.word_emb(word_ids)
            x = self.drop(torch.cat([we, cf], dim=-1))
            h, _ = self.lstm(x)
            return self.fc(self.drop(h))

        def forward(self, word_ids, char_ids, tags, mask):
            em = self._emissions(word_ids, char_ids)
            return self.crf.neg_log_likelihood(em, tags, mask)

        def predict(self, word_ids, char_ids, mask):
            em = self._emissions(word_ids, char_ids)
            return self.crf.decode(em, mask)

    return BiLSTMCRF()


def train_bilstm_crf(
    train_path: Path,
    dev_path: Path,
    test_path: Path,
    out_dir: Path,
    *,
    emb_path: Path | None = None,
    max_train_sents: int = 25_000,
    max_word_len: int = 16,
    dim: int = 300,
    hidden_dim: int = 128,
    batch_size: int = 32,
    epochs: int = 8,
    patience: int = 3,
    lr: float = 1.5e-3,
    dataset_name: str = "naamapadam",
    runs_path: Path = RUNS_PATH,
    seed: int = 42,
) -> dict:
    import torch
    from seqeval.metrics import classification_report, f1_score
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_toks, train_tags = read_conll(train_path)
    dev_toks, dev_tags = read_conll(dev_path)
    test_toks, test_tags = read_conll(test_path)
    if max_train_sents and len(train_toks) > max_train_sents:
        train_toks = train_toks[:max_train_sents]
        train_tags = train_tags[:max_train_sents]

    word_vocab, char_vocab = _build_ner_vocabs(train_toks, max_word_len=max_word_len)

    # Load Stage 3 FastText vectors if available, else random init
    rng = np.random.default_rng(seed)
    emb_used = "random"
    emb_dim = dim
    if emb_path is None:
        cand = ROOT / "models" / "emb" / "ft_sg_300.bin"
        if cand.exists():
            emb_path = cand
    if emb_path is not None and Path(emb_path).exists():
        from ...models.embeddings._corpus import load_vectors

        wv = load_vectors(Path(emb_path))
        emb_dim = int(wv.vector_size)
        emb_mat = rng.normal(0.0, 0.05, size=(len(word_vocab), emb_dim)).astype(np.float32)
        emb_mat[0] = 0.0
        for w, idx in word_vocab.items():
            if idx >= 2 and w in wv:
                emb_mat[idx] = wv[w]
        emb_used = str(Path(emb_path).name)
    else:
        emb_mat = rng.normal(0.0, 0.05, size=(len(word_vocab), emb_dim)).astype(np.float32)
        emb_mat[0] = 0.0

    def _encode_sent(toks, tags):
        w_ids = [word_vocab.get(normalize(t), 1) for t in toks]
        c_ids = []
        for t in toks:
            aks = aksharas(normalize(t))[:max_word_len]
            row = [char_vocab.get(a, 1) for a in aks] or [1]
            c_ids.append(row)
        t_ids = [TAG2ID.get(tg, 0) for tg in tags]
        return w_ids, c_ids, t_ids

    class _NerDs(Dataset):
        def __init__(self, sents, tag_seqs):
            self.items = [_encode_sent(s, t) for s, t in zip(sents, tag_seqs)]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    def _collate(batch):
        max_l = max(len(w) for w, _, _ in batch)
        B = len(batch)
        ws = torch.zeros((B, max_l), dtype=torch.long)
        cs = torch.zeros((B, max_l, max_word_len), dtype=torch.long)
        ts = torch.zeros((B, max_l), dtype=torch.long)
        ms = torch.zeros((B, max_l), dtype=torch.bool)
        for i, (w_ids, c_ids, t_ids) in enumerate(batch):
            L = len(w_ids)
            ws[i, :L] = torch.tensor(w_ids, dtype=torch.long)
            ts[i, :L] = torch.tensor(t_ids, dtype=torch.long)
            ms[i, :L] = True
            for j, c_row in enumerate(c_ids):
                cs[i, j, : len(c_row)] = torch.tensor(c_row, dtype=torch.long)
        return ws, cs, ts, ms

    train_loader = DataLoader(_NerDs(train_toks, train_tags), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    dev_loader = DataLoader(_NerDs(dev_toks, dev_tags), batch_size=batch_size, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(_NerDs(test_toks, test_tags), batch_size=batch_size, shuffle=False, collate_fn=_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {
        "arch": "bilstm_crf",
        "vocab_size": len(word_vocab),
        "char_vocab_size": len(char_vocab),
        "embed_dim": emb_dim,
        "char_dim": 32,
        "char_filters": 50,
        "hidden_dim": hidden_dim,
        "num_tags": len(NER_TAGS),
        "max_word_len": max_word_len,
        "dropout": 0.3,
        "emb_used": emb_used,
        "seed": seed,
    }
    model = build_bilstm_crf(cfg, emb_matrix=emb_mat).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def _eval(loader, gold_seqs):
        model.eval()
        pred_seqs = []
        with torch.no_grad():
            for ws, cs, _, ms in loader:
                ws, cs, ms = ws.to(device), cs.to(device), ms.to(device)
                paths = model.predict(ws, cs, ms)
                for p in paths:
                    pred_seqs.append([ID2TAG[idx] for idx in p])
        f1 = round(float(f1_score(gold_seqs, pred_seqs, zero_division=0)), 4)
        rep = classification_report(gold_seqs, pred_seqs, output_dict=True, zero_division=0)
        return f1, rep

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dev_f1 = -1.0
    no_imp = 0

    with StageLog("ner_bilstm_crf", train=train_path, out_dir=out_dir, emb=emb_used) as log:
        for ep in range(1, epochs + 1):
            model.train()
            for ws, cs, ts, ms in train_loader:
                ws, cs, ts, ms = ws.to(device), cs.to(device), ts.to(device), ms.to(device)
                opt.zero_grad(set_to_none=True)
                loss = model(ws, cs, ts, ms)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            dev_f1, _ = _eval(dev_loader, dev_tags)
            if dev_f1 > best_dev_f1:
                best_dev_f1 = dev_f1
                no_imp = 0
                torch.save({"model": model.state_dict(), "config": cfg}, out_dir / "best.pt")
            else:
                no_imp += 1
                if patience > 0 and no_imp >= patience:
                    break

        ck = torch.load(out_dir / "best.pt", map_location=device)
        model.load_state_dict(ck["model"])
        test_f1, rep = _eval(test_loader, test_tags)
        per_type = {
            k: {
                "precision": round(float(rep[k]["precision"]), 4),
                "recall": round(float(rep[k]["recall"]), 4),
                "f1": round(float(rep[k]["f1-score"]), 4),
                "support": int(rep[k]["support"]),
            }
            for k in ("PER", "LOC", "ORG")
            if k in rep
        }
        summary = {
            "model": "bilstm_crf",
            "dataset": dataset_name,
            "emb_used": emb_used,
            "train_sents": len(train_toks),
            "dev_f1": best_dev_f1,
            "overall_f1": test_f1,
            "per_type": per_type,
            "seed": seed,
        }
        (out_dir / "config.json").write_text(json.dumps({**cfg, **summary}, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "vocab.json").write_text(
            json.dumps({"word_vocab": word_vocab, "char_vocab": char_vocab}, ensure_ascii=False), encoding="utf-8"
        )
        log_run(
            component="ner",
            model="bilstm_crf",
            metric="entity_f1",
            value=test_f1,
            member="D",
            config_file="",
            data_version=dataset_name,
            split="test",
            seed=seed,
            notes=f"emb={emb_used}",
            runs_path=runs_path,
        )
        for ent, ed in per_type.items():
            log_run(
                component="ner",
                model="bilstm_crf",
                metric=f"f1_{ent.lower()}",
                value=ed["f1"],
                member="D",
                config_file="",
                data_version=dataset_name,
                split="test",
                seed=seed,
                notes=f"emb={emb_used}",
                runs_path=runs_path,
            )
        log.set(dev_f1=best_dev_f1, test_f1=test_f1)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "train.conll")
    ap.add_argument("--dev", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "dev.conll")
    ap.add_argument("--test", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "test.conll")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "ner" / "bilstm_crf")
    ap.add_argument("--emb-path", type=Path, default=None)
    ap.add_argument("--max-train-sents", type=int, default=25_000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dataset", default="naamapadam")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    res = train_bilstm_crf(
        args.train,
        args.dev,
        args.test,
        args.out_dir,
        emb_path=args.emb_path,
        max_train_sents=args.max_train_sents,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dataset_name=args.dataset,
        seed=args.seed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
