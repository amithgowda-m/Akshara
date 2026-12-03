"""nanoGPT-style decoder-only Transformer LM for 4 GB GPU (PRD step 12).

    python -m src.models.lm.gpt [--train data/final/train.txt] [--heldout data/final/heldout.txt]
                                [--config src/models/lm/configs/gpt.json]
                                [--out-dir models/lm/gpt] [--resume]
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._neural import train_lm

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CFG = Path(__file__).resolve().parent / "configs" / "gpt.json"


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.size()
        qkv = self.qkv(x).view(b, t, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPTLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        vocab_size = int(cfg["vocab_size"])
        self.block_size = int(cfg.get("block_size", 256))
        n_layer = int(cfg.get("n_layer", 6))
        n_head = int(cfg.get("n_head", 6))
        n_embd = int(cfg.get("n_embd", 384))
        drop = float(cfg.get("dropout", 0.1))

        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(self.block_size, n_embd)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, drop) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(lambda m: self._init_weights(m, n_layer))

    @staticmethod
    def _init_weights(m: nn.Module, n_layer: int) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, t = idx.size()
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 50, temperature: float = 0.8,
                 top_k: int | None = 50, eos_id: int | None = None) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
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


def build_gpt(cfg: dict) -> GPTLM:
    return GPTLM(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "train.txt")
    ap.add_argument("--heldout", type=Path, default=ROOT / "data" / "final" / "heldout.txt")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "lm" / "gpt")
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
        build_gpt,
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
