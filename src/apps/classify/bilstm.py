"""BiLSTM + additive self-attention Kannada text classifier (PRD step 13).

    python -m src.apps.classify.bilstm --data-dir data/final/clf/indicnlp_news --emb fasttext --seeds 42 43 44
"""
import argparse
import json
import statistics
from pathlib import Path

from ...common.io_utils import StageLog
from ...models.runs import RUNS_PATH, log_run
from ._datasets import PAD_IDX, load_clf_splits, train_torch_classifier

ROOT = Path(__file__).resolve().parents[3]


def build_bilstm(cfg: dict, emb_matrix=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BiLSTMAttn(nn.Module):
        def __init__(self):
            super().__init__()
            vocab_size = int(cfg["vocab_size"])
            embed_dim = int(cfg["embed_dim"])
            hidden_dim = int(cfg.get("hidden_dim", 128))
            dropout = float(cfg.get("dropout", 0.3))
            num_classes = int(cfg["num_classes"])

            self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
            if emb_matrix is not None:
                self.emb.weight.data.copy_(torch.from_numpy(emb_matrix))
            if cfg.get("freeze_emb", False):
                self.emb.weight.requires_grad = False

            self.drop = nn.Dropout(dropout)
            self.lstm = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers=1,
                bidirectional=True,
                batch_first=True,
            )
            self.attn = nn.Linear(hidden_dim * 2, 1)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            mask = x.ne(PAD_IDX)
            emb = self.drop(self.emb(x))
            h, _ = self.lstm(emb)
            scores = self.attn(torch.tanh(h)).squeeze(-1)
            scores = scores.masked_fill(~mask, -1e4)
            weights = F.softmax(scores, dim=1).unsqueeze(-1)
            ctx = (h * weights).sum(dim=1)
            return self.fc(self.drop(ctx))

    return BiLSTMAttn()


def run_bilstm_experiment(
    data_dir: Path,
    out_root: Path,
    *,
    emb_kind: str = "random",
    emb_path: Path | None = None,
    freeze_emb: bool = False,
    seeds: list[int] = (42, 43, 44),
    hidden_dim: int = 128,
    dim: int = 300,
    max_len: int = 256,
    batch_size: int = 32,
    epochs: int = 10,
    patience: int = 3,
    lr: float = 1e-3,
    runs_path: Path = RUNS_PATH,
) -> dict:
    data_dir = Path(data_dir)
    dataset_name = data_dir.name
    splits, label2id, id2label = load_clf_splits(data_dir)
    freeze_tag = "frozen" if freeze_emb else "tuned"
    model_name = f"bilstm_{emb_kind}_{freeze_tag}"

    seed_results = []
    with StageLog("classify_bilstm", dataset=dataset_name, emb=emb_kind, freeze=freeze_emb, seeds=list(seeds)) as log:
        for seed in seeds:
            run_dir = Path(out_root) / f"{dataset_name}_{model_name}_s{seed}"
            res = train_torch_classifier(
                build_bilstm,
                {"arch": "bilstm", "hidden_dim": hidden_dim, "dropout": 0.3},
                splits,
                label2id,
                id2label,
                run_dir,
                emb_kind=emb_kind,
                emb_path=emb_path,
                freeze_emb=freeze_emb,
                dim=dim,
                max_len=max_len,
                batch_size=batch_size,
                epochs=epochs,
                patience=patience,
                lr=lr,
                seed=seed,
            )
            seed_results.append({"seed": seed, "dev": res["dev"], "test": res["test"], "dir": str(run_dir)})
            for metric_k, metric_v in res["test"].items():
                log_run(
                    component="classify",
                    model=model_name,
                    metric=metric_k,
                    value=metric_v,
                    member="D",
                    config_file="",
                    data_version=dataset_name,
                    split="test",
                    seed=seed,
                    notes=f"emb={emb_kind},freeze={freeze_emb}",
                    runs_path=runs_path,
                )

        accs = [r["test"]["accuracy"] for r in seed_results]
        f1s = [r["test"]["macro_f1"] for r in seed_results]
        summary = {
            "model": model_name,
            "dataset": dataset_name,
            "emb_kind": emb_kind,
            "freeze_emb": freeze_emb,
            "seeds": list(seeds),
            "test_accuracy_mean": round(statistics.mean(accs), 4),
            "test_accuracy_std": round(statistics.pstdev(accs) if len(accs) == 1 else statistics.stdev(accs), 4),
            "test_macro_f1_mean": round(statistics.mean(f1s), 4),
            "test_macro_f1_std": round(statistics.pstdev(f1s) if len(f1s) == 1 else statistics.stdev(f1s), 4),
            "runs": seed_results,
        }
        log.set(acc_mean=summary["test_accuracy_mean"], f1_mean=summary["test_macro_f1_mean"])
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "final" / "clf" / "indicnlp_news")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "clf")
    ap.add_argument("--emb", choices=["random", "w2v", "fasttext"], default="random")
    ap.add_argument("--emb-path", type=Path, default=None)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args(argv)

    summary = run_bilstm_experiment(
        args.data_dir,
        args.out_dir,
        emb_kind=args.emb,
        emb_path=args.emb_path,
        freeze_emb=args.freeze,
        seeds=args.seeds,
        hidden_dim=args.hidden_dim,
        dim=args.dim,
        max_len=args.max_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
    )
    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
