"""Shared dataset, vocabulary, embedding-matrix, and metrics helpers for Step 13 classifiers."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from ...common.io_utils import read_lines
from ...common.kannada import normalize
from ...common.tokenizer import tokenize

ROOT = Path(__file__).resolve().parents[3]
PAD_IDX = 0
UNK_IDX = 1


def load_clf_splits(data_dir: Path) -> tuple[dict[str, list[dict]], dict[str, int], dict[str, str]]:
    """Load train/dev/test JSONL files and label_map.json from `data_dir`."""
    data_dir = Path(data_dir)
    lmap = json.loads((data_dir / "label_map.json").read_text(encoding="utf-8"))
    label2id = {k: int(v) for k, v in lmap["label2id"].items()}
    id2label = {str(k): str(v) for k, v in lmap["id2label"].items()}
    splits: dict[str, list[dict]] = {}
    for split in ("train", "dev", "test"):
        p = data_dir / f"{split}.jsonl"
        if not p.exists():
            continue
        rows = []
        for line in read_lines(p):
            if not line.strip():
                continue
            obj = json.loads(line)
            if "label_id" not in obj:
                obj["label_id"] = label2id[obj["label"]]
            rows.append(obj)
        splits[split] = rows
    return splits, label2id, id2label


def tokenize_for_clf(text: str) -> list[str]:
    """Canonical tokenization via src.common.tokenizer with ASCII lowercasing."""
    return [t.lower() if t.isascii() else t for t in tokenize(normalize(text), do_normalize=False)]


def build_vocab(texts: list[str], min_freq: int = 2, max_vocab: int = 50_000) -> dict[str, int]:
    counts = Counter()
    for t in texts:
        counts.update(tokenize_for_clf(t))
    vocab = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}
    for tok, freq in counts.most_common():
        if freq < min_freq:
            continue
        if len(vocab) >= max_vocab:
            break
        vocab[tok] = len(vocab)
    return vocab


def encode_tokens(tokens: list[str], vocab: dict[str, int], max_len: int = 256) -> list[int]:
    ids = [vocab.get(tok, UNK_IDX) for tok in tokens[:max_len]]
    return ids or [UNK_IDX]


def load_embedding_matrix(
    vocab: dict[str, int],
    emb_kind: str = "random",
    emb_path: Path | None = None,
    dim: int = 300,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Build (|V|, dim) embedding matrix for random | w2v | fasttext."""
    rng = np.random.default_rng(seed)
    if emb_kind == "random":
        mat = rng.normal(0.0, 0.05, size=(len(vocab), dim)).astype(np.float32)
        mat[PAD_IDX] = 0.0
        return mat, {"emb_kind": "random", "dim": dim, "vocab_covered": 0, "vocab_size": len(vocab)}

    from ...models.embeddings._corpus import load_vectors
    from ...models.embeddings.predict import resolve_emb_path

    if emb_path is None:
        default_name = "ft_sg_300" if emb_kind == "fasttext" else "w2v_sg_300"
        emb_path = resolve_emb_path(default_name)

    wv = load_vectors(Path(emb_path))
    vec_dim = wv.vector_size
    mat = rng.normal(0.0, 0.05, size=(len(vocab), vec_dim)).astype(np.float32)
    mat[PAD_IDX] = 0.0

    covered = 0
    for tok, idx in vocab.items():
        if idx in (PAD_IDX, UNK_IDX):
            continue
        if tok in wv:
            mat[idx] = wv[tok]
            covered += 1
    return mat, {
        "emb_kind": emb_kind,
        "emb_path": str(emb_path),
        "dim": int(vec_dim),
        "vocab_covered": covered,
        "vocab_size": len(vocab),
        "coverage_pct": round(100.0 * covered / max(1, len(vocab) - 2), 2),
    }


def compute_clf_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def train_torch_classifier(
    build_model_fn,
    model_cfg: dict,
    splits: dict[str, list[dict]],
    label2id: dict[str, int],
    id2label: dict[str, str],
    out_dir: Path,
    *,
    emb_kind: str = "random",
    emb_path: Path | None = None,
    freeze_emb: bool = False,
    dim: int = 300,
    max_len: int = 256,
    min_freq: int = 2,
    batch_size: int = 32,
    epochs: int = 10,
    patience: int = 3,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    """Train a PyTorch sequence classifier (Kim CNN or BiLSTM+Attn) and save best checkpoint."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_rows = splits["train"]
    dev_rows = splits.get("dev") or splits["test"]
    test_rows = splits["test"]

    eff_min_freq = 1 if len(train_rows) < 200 else min_freq
    vocab = build_vocab([r["text"] for r in train_rows], min_freq=eff_min_freq)
    emb_matrix, emb_info = load_embedding_matrix(vocab, emb_kind=emb_kind, emb_path=emb_path, dim=dim, seed=seed)

    class _Ds(Dataset):
        def __init__(self, rows):
            self.x = [encode_tokens(tokenize_for_clf(r["text"]), vocab, max_len=max_len) for r in rows]
            self.y = [int(r["label_id"]) for r in rows]

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i], self.y[i]

    def _collate(batch):
        max_b = max(len(x) for x, _ in batch)
        xs = torch.full((len(batch), max_b), PAD_IDX, dtype=torch.long)
        ys = torch.tensor([y for _, y in batch], dtype=torch.long)
        for i, (x, _) in enumerate(batch):
            xs[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        return xs, ys

    train_loader = DataLoader(_Ds(train_rows), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    dev_loader = DataLoader(_Ds(dev_rows), batch_size=batch_size, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(_Ds(test_rows), batch_size=batch_size, shuffle=False, collate_fn=_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(model_cfg)
    cfg.update(
        vocab_size=len(vocab),
        embed_dim=int(emb_info["dim"]),
        num_classes=len(label2id),
        freeze_emb=freeze_emb,
        max_len=max_len,
        emb_kind=emb_kind,
        seed=seed,
    )
    model = build_model_fn(cfg, emb_matrix=emb_matrix).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    def _eval(loader):
        model.eval()
        ys_true, ys_pred = [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                logits = model(xb)
                preds = logits.argmax(dim=-1).cpu().tolist()
                ys_pred.extend(preds)
                ys_true.extend(yb.tolist())
        return compute_clf_metrics(ys_true, ys_pred), ys_true, ys_pred

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_dev = {}
    history = []
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * yb.size(0)
        dev_metrics, _, _ = _eval(dev_loader)
        history.append({"epoch": ep, "loss": round(total_loss / max(1, len(train_rows)), 4), **dev_metrics})
        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = dev_metrics["macro_f1"]
            best_dev = dev_metrics
            no_improve = 0
            torch.save({"model": model.state_dict(), "config": cfg}, out_dir / "best.pt")
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    ck = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    test_metrics, y_true, y_pred = _eval(test_loader)

    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(
        json.dumps({"label2id": label2id, "id2label": id2label}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    return {
        "dev": best_dev,
        "test": test_metrics,
        "emb_info": emb_info,
        "history": history,
        "y_true": y_true,
        "y_pred": y_pred,
        "checkpoint": str(out_dir / "best.pt"),
    }
