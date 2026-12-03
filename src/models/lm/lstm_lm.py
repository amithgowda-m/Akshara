"""2-layer LSTM subword language model for 4 GB GPU (PRD step 12).

    python -m src.models.lm.lstm_lm [--train data/final/train.txt] [--heldout data/final/heldout.txt]
                                    [--config src/models/lm/configs/lstm.json]
                                    [--out-dir models/lm/lstm] [--resume]
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._neural import train_lm

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CFG = Path(__file__).resolve().parent / "configs" / "lstm.json"


class LSTMLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        vocab_size = int(cfg["vocab_size"])
        emb_dim = int(cfg.get("embed_dim", 512))
        hid_dim = int(cfg.get("hidden_dim", 512))
        layers = int(cfg.get("num_layers", 2))
        drop = float(cfg.get("dropout", 0.2))
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.drop = nn.Dropout(drop)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            num_layers=layers,
            dropout=drop if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hid_dim, vocab_size, bias=False)
        if emb_dim == hid_dim:
            self.head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.drop(self.tok_emb(idx))
        out, _ = self.lstm(x)
        logits = self.head(self.drop(out))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 50, temperature: float = 0.8,
                 top_k: int | None = 50, eos_id: int | None = None) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and int(nxt.item()) == eos_id:
                break
        return idx


def build_lstm(cfg: dict) -> LSTMLM:
    return LSTMLM(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "train.txt")
    ap.add_argument("--heldout", type=Path, default=ROOT / "data" / "final" / "heldout.txt")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "lm" / "lstm")
    ap.add_argument("--spm-model", default="chosen")
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--max-steps", type=int, default=0, help="override config max_steps")
    ap.add_argument("--max-lines", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-runs-log", action="store_true")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.max_steps > 0:
        cfg["max_steps"] = args.max_steps
    train_lm(
        build_lstm,
        cfg,
        train_txt=args.train,
        heldout_txt=args.heldout,
        out_dir=args.out_dir,
        spm_model=args.spm_model,
        resume=args.resume,
        data_version=args.data_version,
        max_lines=args.max_lines,
        runs_path=None if args.no_runs_log else ROOT / "runs.csv",
    )


if __name__ == "__main__":
    main()
