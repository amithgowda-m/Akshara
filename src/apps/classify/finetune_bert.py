"""Fine-tune IndicBERTv2 (or compatible encoder) for Kannada text classification (PRD step 13).

    python -m src.apps.classify.finetune_bert --data-dir data/final/clf/indicnlp_news --seeds 42
"""
import argparse
import json
import statistics
from pathlib import Path

from ...common.io_utils import StageLog
from ...models.runs import RUNS_PATH, log_run
from ._datasets import compute_clf_metrics, load_clf_splits

ROOT = Path(__file__).resolve().parents[3]


def train_bert_classifier(
    data_dir: Path,
    out_root: Path,
    *,
    model_name: str = "ai4bharat/IndicBERTv2-MLM-only",
    max_len: int = 128,
    batch_size: int = 16,
    epochs: int = 3,
    lr: float = 3e-5,
    seeds: list[int] = (42,),
    runs_path: Path = RUNS_PATH,
) -> dict:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    data_dir = Path(data_dir)
    dataset_name = data_dir.name
    splits, label2id, id2label = load_clf_splits(data_dir)
    train_rows = splits["train"]
    dev_rows = splits.get("dev") or splits["test"]
    test_rows = splits["test"]

    tok = AutoTokenizer.from_pretrained(model_name)

    class _BertDs(Dataset):
        def __init__(self, rows):
            self.enc = tok(
                [r["text"] for r in rows],
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
            self.labels = torch.tensor([int(r["label_id"]) for r in rows], dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()}, self.labels[i]

    train_ds = _BertDs(train_rows)
    dev_ds = _BertDs(dev_rows)
    test_ds = _BertDs(test_rows)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    seed_results = []

    with StageLog("classify_bert", model=model_name, dataset=dataset_name, seeds=list(seeds)) as log:
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            dv_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False)
            te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

            net = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=len(label2id)
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
            scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

            def _eval(loader):
                net.eval()
                yt, yp = [], []
                with torch.no_grad():
                    for batch, yb in loader:
                        batch = {k: v.to(device) for k, v in batch.items()}
                        with torch.amp.autocast("cuda", enabled=use_fp16):
                            logits = net(**batch).logits
                        yp.extend(logits.argmax(dim=-1).cpu().tolist())
                        yt.extend(yb.tolist())
                return compute_clf_metrics(yt, yp)

            run_dir = Path(out_root) / f"{dataset_name}_indicbertv2_s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            best_f1 = -1.0
            best_dev = {}

            for ep in range(1, epochs + 1):
                net.train()
                for batch, yb in tr_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    yb = yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_fp16):
                        loss = net(**batch, labels=yb).loss
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                dv_m = _eval(dv_loader)
                if dv_m["macro_f1"] > best_f1:
                    best_f1 = dv_m["macro_f1"]
                    best_dev = dv_m
                    net.save_pretrained(run_dir)
                    tok.save_pretrained(run_dir)

            best_net = AutoModelForSequenceClassification.from_pretrained(run_dir).to(device)
            net = best_net
            test_m = _eval(te_loader)
            cfg = {
                "model": "indicbert_v2",
                "base_model": model_name,
                "dataset": dataset_name,
                "max_len": max_len,
                "batch_size": batch_size,
                "epochs": epochs,
                "fp16": use_fp16,
                "seed": seed,
                "dev": best_dev,
                "test": test_m,
            }
            (run_dir / "eval_summary.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            (run_dir / "label_map.json").write_text(
                json.dumps({"label2id": label2id, "id2label": id2label}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            for mk, mv in test_m.items():
                log_run(
                    component="classify",
                    model="indicbert_v2",
                    metric=mk,
                    value=mv,
                    member="D",
                    config_file="",
                    data_version=dataset_name,
                    split="test",
                    seed=seed,
                    notes=f"len={max_len},fp16={use_fp16}",
                    runs_path=runs_path,
                )
            seed_results.append({"seed": seed, "dev": best_dev, "test": test_m, "dir": str(run_dir)})

        accs = [r["test"]["accuracy"] for r in seed_results]
        f1s = [r["test"]["macro_f1"] for r in seed_results]
        summary = {
            "model": "indicbert_v2",
            "dataset": dataset_name,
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
    ap.add_argument("--model-name", default="ai4bharat/IndicBERTv2-MLM-only")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = ap.parse_args(argv)
    res = train_bert_classifier(
        args.data_dir,
        args.out_dir,
        model_name=args.model_name,
        max_len=args.max_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seeds=args.seeds,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
