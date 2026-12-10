"""Fine-tune the DeBERTa-v3 NLI checkpoint as a three-way evidential reranker.

  python train_reranker.py TRAIN_PAIRS.jsonl VAL_PAIRS.jsonl OUT_DIR [--epochs 1] [--batch 32] [--lr 2e-5]

Labels stay entailment / neutral / contradiction (= Supported / Not evidential / Refuted), so the
saved model keeps the original id2label and score_nli.py can use OUT_DIR/final directly:
score = 1 - P(neutral). Inputs use the same format as score_nli.py: (premise(title, text), claim).

Before and after training, it ranks each validation claim's 8 sentences by 1 - P(neutral) and
writes OUT_DIR/val_metrics.json (gold sentence Hit@1 and MRR, plus Supported/Refuted accuracy on
gold sentences). That is a sanity check on held-out FEVER train claims, not the dev result.
"""
import argparse, json, os, random, sys
from collections import defaultdict

import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fever_text import premise  # noqa: E402

BASE = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MAX_LEN = 256


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Pairs(torch.utils.data.Dataset):
    def __init__(self, rows, tok, label2id):
        enc = tok([premise(r["title"], r["text"]) for r in rows], [r["claim"] for r in rows],
                  truncation=True, max_length=MAX_LEN)
        self.items = [{"input_ids": i, "attention_mask": m, "labels": label2id[r["label"]]}
                      for i, m, r in zip(enc["input_ids"], enc["attention_mask"], rows)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


@torch.no_grad()
def probs(model, tok, rows, device, batch=64):
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        b = rows[i:i + batch]
        enc = tok([premise(r["title"], r["text"]) for r in b], [r["claim"] for r in b], truncation=True,
                  max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
        out += model(**enc).logits.float().softmax(-1).cpu().tolist()
    return out


def val_metrics(model, tok, rows, label2id, device):
    p = probs(model, tok, rows, device)
    neutral = label2id["neutral"]
    by_claim = defaultdict(list)
    for r, pr in zip(rows, p):
        by_claim[r["claim_id"]].append((1 - pr[neutral], r, pr))
    hit = rr = verdict = n = 0
    for items in by_claim.values():
        if not any(r["label"] != "neutral" for _, r, _ in items):
            continue  # NEI claim: no gold sentence to rank
        n += 1
        items.sort(key=lambda x: -x[0])
        rank = next(i for i, (_, r, _) in enumerate(items, 1) if r["label"] != "neutral")
        hit += rank == 1
        rr += 1 / rank
        _, g, pr = items[rank - 1]
        verdict += max(("entailment", "contradiction"), key=lambda l: pr[label2id[l]]) == g["label"]
    return {"claims_with_gold": n, "hit@1": hit / n, "mrr": rr / n, "verdict_acc_on_gold": verdict / n}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("train")
    a.add_argument("val")
    a.add_argument("out")
    a.add_argument("--base", default=BASE)
    a.add_argument("--epochs", type=float, default=1.0)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--grad-accum", type=int, default=1)
    a.add_argument("--lr", type=float, default=2e-5)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--max-steps", type=int, default=-1, help="for smoke tests only")
    a.add_argument("--fp16", action="store_true", help="use on T4; A100/H100 use bf16 automatically")
    args = a.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base)
    label2id = {l.lower(): i for i, l in model.config.id2label.items()}
    label2id = {k: label2id[k] for k in ("entailment", "neutral", "contradiction")}
    print("device:", device, "labels:", label2id, flush=True)

    train_rows, val_rows = read(args.train), read(args.val)
    random.shuffle(train_rows)
    os.makedirs(args.out, exist_ok=True)
    model.to(device)
    metrics = {"base_model": args.base, "train_pairs": len(train_rows), "val_pairs": len(val_rows),
               "before": val_metrics(model, tok, val_rows, label2id, device)}
    print("val before:", metrics["before"], flush=True)

    bf16 = device == "cuda" and torch.cuda.is_bf16_supported() and not args.fp16
    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "checkpoints"), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_ratio=0.1, weight_decay=0.01, lr_scheduler_type="linear",
        bf16=bf16, fp16=args.fp16 and device == "cuda", logging_steps=50, save_steps=1000,
        save_total_limit=2, report_to=[], seed=args.seed, dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=Pairs(train_rows, tok, label2id),
                      data_collator=DataCollatorWithPadding(tok))
    ckpts = [d for d in os.listdir(targs.output_dir) if d.startswith("checkpoint-")] \
        if os.path.isdir(targs.output_dir) else []
    trainer.train(resume_from_checkpoint=bool(ckpts) or None)

    final = os.path.join(args.out, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    metrics["after"] = val_metrics(model, tok, val_rows, label2id, device)
    metrics["train_args"] = {k: getattr(args, k) for k in ("epochs", "batch", "grad_accum", "lr", "seed")}
    metrics["train_args"]["precision"] = "bf16" if bf16 else ("fp16" if args.fp16 else "fp32")
    print("val after:", metrics["after"], flush=True)
    with open(os.path.join(args.out, "val_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("saved", final)


if __name__ == "__main__":
    main()
