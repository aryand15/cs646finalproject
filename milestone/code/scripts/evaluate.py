#!/usr/bin/env python3
"""Evaluate ranked evidence against FEVER's alternative gold evidence sets."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


RETRIEVAL_LABELS = {"SUPPORTS", "REFUTES"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_num}: {exc}") from exc
    return rows


def evaluate_one(pool_rows: list[dict[str, Any]], ranking_rows: list[dict[str, Any]], cutoffs: list[int]) -> dict[str, Any]:
    rankings = {str(row["id"]): row.get("ranked_doc_ids", []) for row in ranking_rows}
    totals: dict[str, float] = {f"Recall@{k}": 0.0 for k in cutoffs}
    totals.update({f"EvidenceSetHit@{k}": 0.0 for k in cutoffs})
    totals[f"MRR@{max(cutoffs)}"] = 0.0
    n_evaluable = 0
    n_supported_refuted = 0

    for pool in pool_rows:
        label = str(pool.get("label", ""))
        if label not in RETRIEVAL_LABELS:
            continue
        n_supported_refuted += 1
        gold_sets = [set(group) for group in pool.get("gold_evidence_sets", []) if group]
        if not gold_sets:
            continue
        claim_id = str(pool["id"])
        ranked = rankings.get(claim_id, [])
        if not ranked:
            ranked = []
        n_evaluable += 1
        gold_union = set().union(*gold_sets)
        rank_by_doc = {doc_id: rank for rank, doc_id in enumerate(ranked, start=1)}
        first_gold_rank = min((rank_by_doc[d] for d in gold_union if d in rank_by_doc), default=None)
        mrr_cutoff = max(cutoffs)
        if first_gold_rank is not None and first_gold_rank <= mrr_cutoff:
            totals[f"MRR@{mrr_cutoff}"] += 1.0 / first_gold_rank

        for k in cutoffs:
            topk = set(ranked[:k])
            # Multiple gold sets are alternative valid evidence paths. Use the best-matching set.
            recall = max((len(topk & gold_set) / len(gold_set) for gold_set in gold_sets), default=0.0)
            set_hit = any(gold_set.issubset(topk) for gold_set in gold_sets)
            totals[f"Recall@{k}"] += recall
            totals[f"EvidenceSetHit@{k}"] += float(set_hit)

    metrics: dict[str, Any] = {
        "n_supported_refuted": n_supported_refuted,
        "n_evaluable": n_evaluable,
        "n_excluded_missing_complete_gold_set": n_supported_refuted - n_evaluable,
    }
    if n_evaluable:
        for key, value in totals.items():
            metrics[key] = value / n_evaluable
    else:
        for key in totals:
            metrics[key] = None
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, default=Path("data/experiments/fever_pilot/candidate_pool.jsonl"))
    parser.add_argument("--bm25", type=Path, default=Path("data/experiments/fever_pilot/bm25_rankings.jsonl"))
    parser.add_argument("--dpr", type=Path, default=Path("data/experiments/fever_pilot/dpr/rankings.jsonl"))
    parser.add_argument("--reasonir", type=Path, default=Path("data/experiments/fever_pilot/reasonir/rankings.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments/fever_pilot/evaluation"))
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[1, 5, 10, 100])
    args = parser.parse_args()

    pool_rows = read_jsonl(args.pool)
    runs = {"BM25": args.bm25, "DPR": args.dpr, "ReasonIR": args.reasonir}
    summary: dict[str, Any] = {}
    for name, path in runs.items():
        if not path.exists():
            print(f"[skip] {name}: ranking file not found at {path}")
            continue
        summary[name] = evaluate_one(pool_rows, read_jsonl(path), args.cutoffs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "retrieval_metrics.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fieldnames = ["model"]
    if summary:
        fieldnames += list(next(iter(summary.values())).keys())
    csv_path = args.output_dir / "retrieval_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, metrics in summary.items():
            writer.writerow({"model": model_name, **metrics})

    print("\nRetrieval results (macro-averaged over evaluable SUPPORTS/REFUTES claims):")
    if summary:
        metric_names = [f"Recall@{k}" for k in args.cutoffs if k != 100]
        metric_names += [f"MRR@{max(args.cutoffs)}", f"EvidenceSetHit@5", f"EvidenceSetHit@10"]
        metric_names = [m for m in metric_names if m in next(iter(summary.values()))]
        print("Model\t" + "\t".join(metric_names))
        for model_name, metrics in summary.items():
            values = ["NA" if metrics.get(m) is None else f"{metrics[m]:.4f}" for m in metric_names]
            print(model_name + "\t" + "\t".join(values))
    print(f"\nSaved: {json_path}\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
