"""Evaluate the report's controls on the same evidence as the saved reranker head."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from fever_text import premise
from label_sufficiency import is_sufficient, write_jsonl
from train_sufficiency_head import HEAD_IDS, VERIFIABLE, build_examples, json_rows, metrics


PROJECT = Path(__file__).resolve().parent
POOL = HEAD_IDS.parent / "head_pool"
OUT = PROJECT / "results/rq2"
MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"


def dev_examples(candidates, head_eval_dir):
    reference = {r["claim_id"]: r for r in json_rows(head_eval_dir / "predictions.jsonl")}
    rows = []
    for c in json_rows(candidates):
        cid = str(c["claim_id"])
        head = reference.pop(cid)
        ids = head["ranked_doc_ids"]
        docs = {d["doc_id"]: d for d in c["candidates"]}
        target = int(is_sufficient(ids, c["gold_sets"], 10))
        if (len(ids) != 10 or len(set(ids)) != 10 or target != head["sufficiency_label"]
                or c["label"] != head["fever_label"]):
            raise ValueError(f"{cid}: evidence or target mismatch with reranker head")
        evidence = " ".join(premise(docs[i]["title"], docs[i]["text"]) for i in ids)
        rows.append(dict(claim_id=cid, claim=c["claim"], evidence=evidence,
                         ranked_doc_ids=ids, fever_label=c["label"], sufficiency_label=target))
    if reference or len(rows) != 1000 or sum(r["fever_label"] in VERIFIABLE for r in rows) != 673:
        raise ValueError("Expected the complete shared dev subset")
    return rows


def claim_only(dev, output, candidates, scores):
    train = build_examples(candidates, scores, 10)
    texts = {str(c["claim_id"]): c["claim"] for c in json_rows(candidates)}
    ids = {r.claim_id for r in train}
    if ids != set(HEAD_IDS.read_text().split()) or ids.intersection(r["claim_id"] for r in dev):
        raise ValueError("Unexpected training split or overlap with dev")
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(C=1, max_iter=1000))
    model.fit([texts[r.claim_id] for r in train], [r.target for r in train])
    joblib.dump(model, output / "claim_only.joblib")
    return model.predict_proba([r["claim"] for r in dev])[:, 1], {"training_claims": len(train)}


def verifier(dev, checkpoint, batch_size):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = str(checkpoint) if checkpoint else MODEL
    opts = {"local_files_only": True} if checkpoint else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **opts)
    model = AutoModelForSequenceClassification.from_pretrained(source, **opts)
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model.to(device).eval()
    neutral = next(i for i, label in model.config.id2label.items() if label.lower() == "neutral")
    limit = model.config.max_position_embeddings
    # Tokenize without padding first, then batch similar lengths for inference.
    evidence = [r["evidence"] for r in dev]
    claims = [r["claim"] for r in dev]
    lengths = tokenizer(evidence, claims, return_length=True, verbose=False)["length"]
    order = sorted(range(len(dev)), key=lengths.__getitem__)
    prob = np.empty(len(dev))
    with torch.inference_mode():
        for start in range(0, len(dev), batch_size):
            idx = order[start:start + batch_size]
            batch = tokenizer([evidence[i] for i in idx], [claims[i] for i in idx],
                              padding=True, truncation="only_first", max_length=limit,
                              return_tensors="pt").to(device)
            neutral_prob = model(**batch).logits.softmax(dim=-1)[:, neutral].cpu().numpy()
            prob[idx] = 1.0 - neutral_prob.astype(np.float64)
            if (start // batch_size) % 10 == 0 or start + len(idx) == len(dev):
                print(f"{device}: {start + len(idx)}/{len(dev)} claims scored", flush=True)
    return prob, {"checkpoint": source, "device": device, "max_tokens": limit,
                  "evidence_lists_truncated": sum(length > limit for length in lengths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["claim_only", "verifier"])
    parser.add_argument("--dev-candidates", type=Path, default=OUT / "dev_1k/candidates.jsonl",
                        help="Dev candidates with claim text and sentence titles and text")
    parser.add_argument("--head-eval-dir", type=Path, default=OUT / "reranker/dev_1k",
                        help="Evaluation output directory from the fine-tuned reranker's sufficiency head")
    parser.add_argument("--train-candidates", type=Path, default=POOL / "candidates.jsonl",
                        help="Fixed head-pool candidates with claim text (claim_only)")
    parser.add_argument("--train-scores", type=Path, default=POOL / "reranker_scores.jsonl",
                        help="Fine-tuned reranker scores for the training candidates (claim_only)")
    parser.add_argument("--checkpoint", type=Path, help="Local pretrained verifier checkpoint")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    dev = dev_examples(args.dev_candidates, args.head_eval_dir)
    output = OUT / args.method / "dev_1k"
    output.mkdir(parents=True, exist_ok=True)
    if args.method == "claim_only":
        prob, details = claim_only(dev, output.parent, args.train_candidates, args.train_scores)
    else:
        prob, details = verifier(dev, args.checkpoint, args.batch_size)
    if not np.all(np.isfinite(prob) & (prob >= 0) & (prob <= 1)):
        raise ValueError("Invalid baseline probabilities")
    pred = (prob > 0.5).astype(int)
    gold = np.array([r["sufficiency_label"] for r in dev])
    mask = np.array([r["fever_label"] in VERIFIABLE for r in dev])
    summary = dict(method=args.method, ranking="reranker", k=10, threshold=0.5,
                   all=metrics(gold, pred), verifiable=metrics(gold[mask], pred[mask]), **details)
    write_jsonl(output / "predictions.jsonl", [
        dict(claim_id=r["claim_id"], ranked_doc_ids=r["ranked_doc_ids"], fever_label=r["fever_label"],
             sufficiency_label=r["sufficiency_label"], probability_sufficient=float(p), predicted_label=int(y))
        for r, p, y in zip(dev, prob, pred)
    ])
    report = json.dumps(summary, indent=2)
    (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
