"""Shared token-bin caching, 4GB-GPU AMP training loop, checkpointing, and heldout BPC evaluation (PRD step 12)."""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ...common.io_utils import StageLog, open_out, read_lines
from ..runs import RUNS_PATH, log_run
from ..tokenizers.predict import load_processor, resolve_model_path
from .bpc import bpc_from_nats, count_heldout_chars, ppl_from_nats

ROOT = Path(__file__).resolve().parents[3]


def encode_corpus_to_bin(txt_path: Path, bin_path: Path, spm_model: str = "chosen", max_lines: int = 0) -> int:
    """Stream text file -> flat uint16/int32 token binary file with EOS between sentences."""
    if bin_path.exists() and bin_path.with_suffix(".meta.json").exists():
        meta = json.loads(bin_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta.get("source") == str(txt_path) and meta.get("max_lines", 0) == max_lines:
            return int(meta["tokens"])

    sp = load_processor(spm_model)
    eos_id = sp.eos_id()
    dtype = np.uint16 if sp.get_piece_size() < 65535 else np.int32
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bin_path.with_name(bin_path.name + ".tmp")

    total = 0
    buf: list[int] = []
    flush_every = 500_000
    with open(tmp, "wb") as f:
        for idx, line in enumerate(read_lines(txt_path)):
            s = line.strip()
            if not s:
                continue
            if max_lines and idx >= max_lines:
                break
            ids = sp.encode(s, out_type=int)
            buf.extend(ids)
            buf.append(eos_id)
            if len(buf) >= flush_every:
                arr = np.asarray(buf, dtype=dtype)
                f.write(arr.tobytes())
                total += len(buf)
                buf.clear()
        if buf:
            arr = np.asarray(buf, dtype=dtype)
            f.write(arr.tobytes())
            total += len(buf)
    tmp.replace(bin_path)
    meta = {
        "source": str(txt_path),
        "spm_model": str(resolve_model_path(spm_model)),
        "vocab_size": sp.get_piece_size(),
        "dtype": str(dtype.__name__),
        "tokens": total,
        "max_lines": max_lines,
    }
    bin_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return total


def load_memmap(bin_path: Path) -> np.memmap:
    meta = json.loads(bin_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    dtype = np.dtype(meta["dtype"])
    return np.memmap(bin_path, dtype=dtype, mode="r")


def sample_batch(data: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token stream too short ({len(data)}) for seq_len={seq_len}")
    starts = rng.integers(0, max_start, size=batch_size)
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in starts])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def evaluate_loss(model: nn.Module, data: np.memmap, batch_size: int, seq_len: int,
                  device: torch.device, max_batches: int = 0) -> tuple[float, int]:
    """Evaluate exact cross-entropy over sequential non-overlapping chunks (or up to max_batches)."""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    n_chunks = (len(data) - 1) // seq_len
    if n_chunks <= 0:
        return 0.0, 0
    if max_batches and max_batches * batch_size < n_chunks:
        # Evenly strided evaluation chunks so quick evals span the full file
        stride = max(1, n_chunks // (max_batches * batch_size))
        chunk_indices = list(range(0, n_chunks, stride))[: max_batches * batch_size]
    else:
        chunk_indices = list(range(n_chunks))

    use_amp = device.type == "cuda"
    for b_start in range(0, len(chunk_indices), batch_size):
        batch_ids = chunk_indices[b_start : b_start + batch_size]
        xs = [torch.from_numpy(data[c * seq_len : (c + 1) * seq_len].astype(np.int64)) for c in batch_ids]
        ys = [torch.from_numpy(data[c * seq_len + 1 : (c + 1) * seq_len + 1].astype(np.int64)) for c in batch_ids]
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        ntok = y.numel()
        total_nll += float(loss.item()) * ntok
        total_toks += ntok
    model.train()
    return total_nll, total_toks


def _plot_loss_curve(log_csv: Path, out_png: Path, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    steps, tr_loss, va_steps, va_loss = [], [], [], []
    with open(log_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            st = int(row["step"])
            if row.get("train_loss"):
                steps.append(st)
                tr_loss.append(float(row["train_loss"]))
            if row.get("val_loss"):
                va_steps.append(st)
                va_loss.append(float(row["val_loss"]))
    if not steps and not va_steps:
        return
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    if steps:
        ax.plot(steps, tr_loss, label="Train loss", alpha=0.8)
    if va_steps:
        ax.plot(va_steps, va_loss, "o-", label="Held-out loss", linewidth=2)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Cross-entropy loss (nats/token)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def lr_schedule(step: int, max_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * ratio))


def train_lm(
    model_builder,
    cfg: dict,
    *,
    train_txt: Path,
    heldout_txt: Path,
    out_dir: Path,
    spm_model: str = "chosen",
    cache_dir: Path | None = None,
    plots_dir: Path | None = None,
    stats_dir: Path | None = None,
    runs_path: Path | None = RUNS_PATH,
    resume: bool = False,
    data_version: str = "v1",
    max_lines: int = 0,
) -> dict:
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    sp_path = resolve_model_path(spm_model)
    sp = load_processor(str(sp_path))
    vocab_size = sp.get_piece_size()
    cfg = {**cfg, "vocab_size": vocab_size, "spm_model": str(sp_path), "data_version": data_version}

    cache_dir = cache_dir or (ROOT / "data" / "interim")
    plots_dir = plots_dir or (ROOT / "plots")
    stats_dir = stats_dir or (ROOT / "outputs" / "stats")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tag = sp_path.stem
    train_bin = cache_dir / f"lm_{tag}_{data_version}_train.bin"
    held_bin = cache_dir / f"lm_{tag}_{data_version}_heldout.bin"
    encode_corpus_to_bin(train_txt, train_bin, str(sp_path), max_lines=max_lines)
    encode_corpus_to_bin(heldout_txt, held_bin, str(sp_path), max_lines=max_lines)
    train_data = load_memmap(train_bin)
    held_data = load_memmap(held_bin)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = model_builder(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    seq_len = int(cfg.get("seq_len", cfg.get("block_size", 256)))
    batch_size = int(cfg.get("batch_size", 16))
    grad_accum = int(cfg.get("grad_accum", 1))
    max_steps = int(cfg.get("max_steps", 1000))
    warmup_steps = int(cfg.get("warmup_steps", 100))
    eval_interval = int(cfg.get("eval_interval", 250))
    eval_batches = int(cfg.get("eval_batches", 100))
    save_interval = int(cfg.get("save_interval", 500))
    lr = float(cfg.get("lr", 6e-4))
    min_lr = float(cfg.get("min_lr", lr * 0.1))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    grad_clip = float(cfg.get("grad_clip", 1.0))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    ckpt_path = out_dir / "checkpoint.pt"
    best_path = out_dir / "best.pt"
    log_csv = out_dir / "loss_log.csv"
    start_step = 0
    best_val = float("inf")
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"])
        best_val = float(ck.get("best_val", float("inf")))
        print(f"  resumed {cfg['name']} from step {start_step}")

    if not resume or not log_csv.exists():
        with open_out(log_csv) as f:
            f.write("step,tokens_seen,train_loss,val_loss,lr,seconds\n")

    t0 = time.time()
    tokens_per_step = batch_size * seq_len * grad_accum
    with StageLog(f"train_lm_{cfg['name']}", train=train_txt, heldout=heldout_txt, device=str(device), params=n_params) as slog:
        model.train()
        for step in range(start_step + 1, max_steps + 1):
            cur_lr = lr_schedule(step - 1, max_steps, warmup_steps, lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                x, y = sample_batch(train_data, batch_size, seq_len, np_rng, device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    _, loss = model(x, y)
                    scaled_loss = loss / grad_accum
                scaler.scale(scaled_loss).backward()
                accum_loss += float(loss.item()) / grad_accum
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()

            val_str = ""
            if step % eval_interval == 0 or step == max_steps:
                vnll, vtoks = evaluate_loss(model, held_data, batch_size, seq_len, device, max_batches=eval_batches)
                vloss = vnll / max(1, vtoks)
                val_str = f"{vloss:.4f}"
                if vloss < best_val:
                    best_val = vloss
                    torch.save({"model": model.state_dict(), "config": cfg, "step": step, "val_loss": vloss}, best_path)
                print(f"  [{cfg['name']}] step {step}/{max_steps} train_loss={accum_loss:.4f} val_loss={vloss:.4f}")

            if step % max(10, eval_interval // 5) == 0 or val_str:
                with open(log_csv, "a", encoding="utf-8", newline="\n") as f:
                    f.write(f"{step},{step * tokens_per_step},{accum_loss:.5f},{val_str},{cur_lr:.6g},{time.time() - t0:.1f}\n")

            if step % save_interval == 0 or step == max_steps:
                torch.save({
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "best_val": best_val,
                    "config": cfg,
                }, ckpt_path)

        # Full held-out evaluation on best checkpoint
        if best_path.exists():
            ck = torch.load(best_path, map_location=device)
            model.load_state_dict(ck["model"])
        full_nll, full_toks = evaluate_loss(model, held_data, batch_size, seq_len, device, max_batches=0)
        _, held_chars = count_heldout_chars(heldout_txt, max_lines=max_lines)
        final_ppl = round(ppl_from_nats(full_nll, full_toks), 4)
        # Scale full_nll to full heldout token stream if chunk rounding dropped trailing < seq_len tokens
        scale = len(held_data) / max(1, full_toks)
        final_bpc = round(bpc_from_nats(full_nll * scale, held_chars), 4)

        summary = {
            "name": cfg["name"],
            "arch": cfg["arch"],
            "params": n_params,
            "data_version": data_version,
            "vocab_size": vocab_size,
            "heldout_tokens_eval": full_toks,
            "heldout_chars": held_chars,
            "perplexity": final_ppl,
            "bpc": final_bpc,
            "best_val_loss": round(best_val, 4),
            "device": str(device),
        }
        with open_out(stats_dir / f"lm_{cfg['name']}_{data_version}.json") as f:
            json.dump(summary, f, indent=2)
        _plot_loss_curve(log_csv, plots_dir / f"lm_{cfg['name']}_loss.png", f"LM Training Loss ({cfg['name']})")
        if runs_path is not None:
            log_run("lm", cfg["name"], "perplexity", final_ppl, config_file=f"configs/{cfg['arch']}.json",
                    data_version=data_version, runs_path=runs_path)
            log_run("lm", cfg["name"], "bpc", final_bpc, config_file=f"configs/{cfg['arch']}.json",
                    data_version=data_version, runs_path=runs_path)
        slog.set(**summary)
    return summary
