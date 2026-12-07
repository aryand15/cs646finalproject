#!/usr/bin/env python3
"""Create binary sufficiency labels for ranked evidence lists.

A ranking is sufficient when its first k document IDs contain every document
in at least one complete gold evidence set. Claims without gold evidence are
labeled insufficient.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence


def is_sufficient(
    ranked_doc_ids: Sequence[str],
    gold_evidence_sets: Iterable[Sequence[str]],
    k: int,
) -> bool:
    """Return whether the top-k ranking contains one complete gold set."""
    if k < 1:
        raise ValueError("k must be a positive integer")

    top_k = {str(doc_id) for doc_id in ranked_doc_ids[:k]}
    for evidence_set in gold_evidence_sets:
        gold_ids = {str(doc_id) for doc_id in evidence_set}
        if gold_ids and gold_ids.issubset(top_k):
            return True
    return False


def labels_for_rankings(
    pool_rows: Sequence[dict[str, Any]],
    ranking_rows: Sequence[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Join candidate-pool and ranking rows by ID and return binary labels."""
    if k < 1:
        raise ValueError("k must be a positive integer")

    pool_by_id = _index_by_id(pool_rows, "candidate pool")
    rankings_by_id = _index_by_id(ranking_rows, "rankings")
    missing_rankings = pool_by_id.keys() - rankings_by_id.keys()
    extra_rankings = rankings_by_id.keys() - pool_by_id.keys()
    if missing_rankings or extra_rankings:
        details = []
        if missing_rankings:
            details.append(f"missing rankings for claim IDs: {sorted(missing_rankings)[:10]}")
        if extra_rankings:
            details.append(f"ranking IDs absent from pool: {sorted(extra_rankings)[:10]}")
        raise ValueError("Claim ID mismatch: " + "; ".join(details))

    labels = []
    for claim_id, pool in pool_by_id.items():
        ranked_doc_ids = rankings_by_id[claim_id].get("ranked_doc_ids")
        gold_sets = pool.get("gold_evidence_sets")
        if not isinstance(ranked_doc_ids, list):
            raise ValueError(f"Ranking for claim {claim_id} must contain a ranked_doc_ids list")
        if not isinstance(gold_sets, list):
            raise ValueError(f"Candidate pool row for claim {claim_id} must contain gold_evidence_sets")
        label = is_sufficient(ranked_doc_ids, gold_sets, k)
        labels.append({"id": claim_id, "sufficiency_label": int(label)})
    return labels


def _index_by_id(rows: Sequence[dict[str, Any]], source_name: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row_num, row in enumerate(rows, start=1):
        if "id" not in row:
            raise ValueError(f"{source_name} row {row_num} is missing id")
        claim_id = str(row["id"])
        if claim_id in indexed:
            raise ValueError(f"Duplicate claim ID {claim_id!r} in {source_name}")
        indexed[claim_id] = row
    return indexed


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_num, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_num}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_num}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True, help="Candidate pool JSONL with gold_evidence_sets")
    parser.add_argument("--rankings", type=Path, required=True, help="Ranking JSONL with ordered ranked_doc_ids")
    parser.add_argument("--k", type=int, required=True, help="Number of top-ranked documents used for the label")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    args = parser.parse_args()

    try:
        labels = labels_for_rankings(read_jsonl(args.pool), read_jsonl(args.rankings), args.k)
        write_jsonl(args.output, labels)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    n_sufficient = sum(row["sufficiency_label"] for row in labels)
    print(f"Wrote {len(labels)} labels to {args.output} ({n_sufficient} sufficient, {len(labels) - n_sufficient} insufficient; k={args.k}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
