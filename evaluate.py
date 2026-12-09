"""Retrieval metrics for FEVER verifiable claims.

Usage: python evaluate.py candidates.jsonl scores.jsonl
candidates: {"claim_id", "claim", "label", "gold_sets": [[doc_id, ...]],
             "candidates": [{"doc_id", "title", "text"}]}
scores:     {"claim_id", "doc_id", "score"}   (higher is better)
"""
import json
import sys
from collections import defaultdict


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(claims, rows):
    scores = defaultdict(dict)
    for r in rows:
        scores[str(r["claim_id"])][r["doc_id"]] = float(r["score"])
    totals, n = defaultdict(float), 0
    for c in claims:
        gold = [set(g) for g in c["gold_sets"] if g]
        if c["label"] == "NOT ENOUGH INFO" or not gold:
            continue
        n += 1
        s = scores.get(str(c["claim_id"]), {})
        allowed = {d["doc_id"] for d in c["candidates"]}
        missing = allowed - s.keys()
        if missing:
            print(f"warning: claim {c['claim_id']} lacks {len(missing)} scores", file=sys.stderr)
        # Only shared candidates count; ties are broken by doc_id.
        ranked = sorted(allowed & s.keys(), key=lambda d: (-s[d], d))
        for k in (1, 5, 10, 100):
            top = set(ranked[:k])
            totals[f"R@{k}"] += max(len(g & top) / len(g) for g in gold)
            totals[f"Hit@{k}"] += any(g <= top for g in gold)
        any_gold = set().union(*gold)
        totals["MRR@100"] += next(
            (1 / i for i, d in enumerate(ranked[:100], 1) if d in any_gold), 0)
    if not n:
        raise ValueError("no verifiable claims found")
    return {"claims": n, **{m: v / n for m, v in totals.items()}}


if __name__ == "__main__":
    result = evaluate(read_jsonl(sys.argv[1]), read_jsonl(sys.argv[2]))
    for name, value in result.items():
        print(f"{name}\t{value:.3f}" if name != "claims" else f"{name}\t{value}")
