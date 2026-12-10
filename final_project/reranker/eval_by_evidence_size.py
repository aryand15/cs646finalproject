"""Retrieval metrics split by how much gold evidence a claim needs, using evaluate.py's evaluate().

  python eval_by_evidence_size.py CANDIDATES.jsonl NAME=SCORES.jsonl [NAME=SCORES.jsonl ...]

single: Supported/Refuted claims with at least one gold evidence set of exactly one sentence
        (one sentence is enough to verify the claim).
multi:  Supported/Refuted claims whose every gold evidence set has two or more sentences.
Prints one TSV table: method, subset, claims, then the metrics.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import evaluate, read_jsonl  # noqa: E402

METRICS = ["R@1", "R@5", "R@10", "MRR@100", "Hit@5", "Hit@10", "Hit@100"]


def main(cand_path, *runs):
    claims = read_jsonl(cand_path)
    verifiable = [c for c in claims if c["label"] != "NOT ENOUGH INFO" and any(c["gold_sets"])]
    subsets = {
        "all": verifiable,
        "single": [c for c in verifiable if any(len(g) == 1 for g in c["gold_sets"] if g)],
        "multi": [c for c in verifiable if all(len(g) >= 2 for g in c["gold_sets"] if g)],
    }
    print("method\tsubset\tclaims\t" + "\t".join(METRICS))
    for run in runs:
        name, path = run.split("=", 1)
        rows = read_jsonl(path)
        for subset, cs in subsets.items():
            r = evaluate(cs, rows)
            print(f"{name}\t{subset}\t{r['claims']}\t" + "\t".join(f"{r[m]:.3f}" for m in METRICS))


if __name__ == "__main__":
    main(*sys.argv[1:])
