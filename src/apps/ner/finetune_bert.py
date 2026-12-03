"""Fine-tune IndicBERTv2 for Kannada NER with first-subword BIO labelling (PRD step 14).

    python -m src.apps.ner.finetune_bert --train data/final/ner/naamapadam/train.conll \
        --dev data/final/ner/naamapadam/dev.conll --test data/final/ner/naamapadam/test.conll
"""
import argparse
import json
from pathlib import Path

from ...common.io_utils import StageLog
from ...models.runs import RUNS_PATH, log_run
from .bilstm_crf import ID2TAG, NER_TAGS, TAG2ID
from .gazetteer import read_conll

ROOT = Path(__file__).resolve().parents[3]


def _align_subword_labels(tok, words_list: list[list[str]], tags_list: list[list[str]], max_len: int = 128):
    enc = tok(
        words_list,
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    aligned = []
    for idx, tags in enumerate(tags_list):
        word_ids = enc.word_ids(batch_index=idx)
        prev_wid = None
        lbl_ids = []
        for wid in word_ids:
            if wid is None:
                lbl_ids.append(-100)
            elif wid != prev_wid:
                lbl_ids.append(TAG2ID.get(tags[wid], 0))
            else:
                # Continuation subword ignored in CrossEntropyLoss
                lbl_ids.append(-100)
            prev_wid = wid
        aligned.append(lbl_ids)
    return enc, aligned


def train_bert_ner(
    train_path: Path,
    dev_path: Path,
    test_path: Path,
    out_dir: Path,
    *,
    model_name: str = "ai4bharat/IndicBERTv2-MLM-only",
    max_train_sents: int = 25_000,
    max_len: int = 128,
    batch_size: int = 16,
    epochs: int = 3,
    lr: float = 3e-5,
    dataset_name: str = "naamapadam",
    runs_path: Path = RUNS_PATH,
    seed: int = 42,
) -> dict:
    import numpy as np
    import torch
    from seqeval.metrics import classification_report, f1_score
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForTokenClassification, AutoTokenizer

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

    tok = AutoTokenizer.from_pretrained(model_name)

    class _NerBertDs(Dataset):
        def __init__(self, sents, tags):
            self.enc, lbls = _align_subword_labels(tok, sents, tags, max_len=max_len)
            self.labels = torch.tensor(lbls, dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()}, self.labels[i]

    tr_loader = DataLoader(_NerBertDs(train_toks, train_tags), batch_size=batch_size, shuffle=True)
    dv_loader = DataLoader(_NerBertDs(dev_toks, dev_tags), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(_NerBertDs(test_toks, test_tags), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    net = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(NER_TAGS), id2label=ID2TAG, label2id=TAG2ID
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    def _eval(loader):
        net.eval()
        g_seqs, p_seqs = [], []
        with torch.no_grad():
            for batch, yb in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    logits = net(**batch).logits
                preds = logits.argmax(dim=-1).cpu().tolist()
                golds = yb.tolist()
                for g_row, p_row in zip(golds, preds):
                    gs, ps = [], []
                    for g, p in zip(g_row, p_row):
                        if g != -100:
                            gs.append(ID2TAG[g])
                            ps.append(ID2TAG[p])
                    g_seqs.append(gs)
                    p_seqs.append(ps)
        f1 = round(float(f1_score(g_seqs, p_seqs, zero_division=0)), 4)
        rep = classification_report(g_seqs, p_seqs, output_dict=True, zero_division=0)
        return f1, rep

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dev_f1 = -1.0

    with StageLog("ner_bert", model=model_name, train=train_path, out_dir=out_dir) as log:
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
            dv_f1, _ = _eval(dv_loader)
            if dv_f1 > best_dev_f1:
                best_dev_f1 = dv_f1
                net.save_pretrained(out_dir)
                tok.save_pretrained(out_dir)

        net = AutoModelForTokenClassification.from_pretrained(out_dir).to(device)
        test_f1, rep = _eval(te_loader)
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
            "model": "indicbert_v2_ner",
            "base_model": model_name,
            "dataset": dataset_name,
            "dev_f1": best_dev_f1,
            "overall_f1": test_f1,
            "per_type": per_type,
            "seed": seed,
        }
        (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        log_run(
            component="ner",
            model="indicbert_v2_ner",
            metric="entity_f1",
            value=test_f1,
            member="D",
            config_file="",
            data_version=dataset_name,
            split="test",
            seed=seed,
            notes=f"len={max_len},fp16={use_fp16}",
            runs_path=runs_path,
        )
        for ent, ed in per_type.items():
            log_run(
                component="ner",
                model="indicbert_v2_ner",
                metric=f"f1_{ent.lower()}",
                value=ed["f1"],
                member="D",
                config_file="",
                data_version=dataset_name,
                split="test",
                seed=seed,
                notes=f"len={max_len},fp16={use_fp16}",
                runs_path=runs_path,
            )
        log.set(dev_f1=best_dev_f1, test_f1=test_f1)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "train.conll")
    ap.add_argument("--dev", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "dev.conll")
    ap.add_argument("--test", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "test.conll")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "ner" / "indicbert_v2")
    ap.add_argument("--model-name", default="ai4bharat/IndicBERTv2-MLM-only")
    ap.add_argument("--max-train-sents", type=int, default=25_000)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--dataset", default="naamapadam")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    res = train_bert_ner(
        args.train,
        args.dev,
        args.test,
        args.out_dir,
        model_name=args.model_name,
        max_train_sents=args.max_train_sents,
        max_len=args.max_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        dataset_name=args.dataset,
        seed=args.seed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
