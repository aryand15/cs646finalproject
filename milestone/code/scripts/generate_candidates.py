#!/usr/bin/env python3
"""Generate one shared BM25 candidate pool per FEVER claim.

For each claim, the pool contains the top-N BM25 results plus all recoverable
annotated gold evidence sentences. DPR and ReasonIR then rerank this same pool.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from tqdm import tqdm
from pyserini.search.lucene import LuceneSearcher

from FinalProjectMilestoneBaselineExperiments.fever_baselines.scripts.prepare_corpus import make_doc_id


VERIFIABLE_LABELS = {"SUPPORTS", "REFUTES"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_num}: {exc}") from exc
    return rows


def stratified_sample(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("label", "UNKNOWN")), []).append(row)
    for group in groups.values():
        rng.shuffle(group)

    # Allocate approximately proportional samples while keeping the same seed reproducible.
    allocation = {label: int(limit * len(group) / len(rows)) for label, group in groups.items()}
    remainder = limit - sum(allocation.values())
    labels_by_size = sorted(groups, key=lambda label: len(groups[label]) - allocation[label], reverse=True)
    for label in labels_by_size[:remainder]:
        allocation[label] += 1

    sampled: list[dict[str, Any]] = []
    for label, group in groups.items():
        sampled.extend(group[:allocation[label]])
    rng.shuffle(sampled)
    return sampled


def parse_raw_document(searcher: LuceneSearcher, doc_id: str) -> dict[str, Any] | None:
    doc = searcher.doc(doc_id)
    if doc is None:
        return None
    raw = doc.raw()
    if not raw:
        return None
    try:
        row = json.loads(raw)
    except json.JSONDecodeError:
        return None
    title = str(row.get("title", ""))
    text = str(row.get("text", ""))
    contents = str(row.get("contents", "")).strip()
    if not text:
        text = contents
    if not contents:
        contents = f"{title}. {text}".strip()
    return {"id": doc_id, "title": title, "text": text, "contents": contents}


def extract_gold_sets(row: dict[str, Any]) -> list[list[str]]:
    result: list[list[str]] = []
    evidence = row.get("evidence") or []
    for evidence_set in evidence:
        ids: list[str] = []
        valid = True
        if not evidence_set:
            continue
        for item in evidence_set:
            if not isinstance(item, (list, tuple)) or len(item) < 4:
                valid = False
                break
            page, sentence_id = item[2], item[3]
            if page is None or sentence_id is None:
                valid = False
                break
            try:
                ids.append(make_doc_id(str(page), int(sentence_id)))
            except (TypeError, ValueError):
                valid = False
                break
        if valid and ids:
            # Remove repeated sentence IDs without changing the evidence-set order.
            result.append(list(dict.fromkeys(ids)))
    return result


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", type=Path, default=Path("data/raw/shared_task_dev.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=Path("indexes/fever_sentences"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments/fever_pilot"))
    parser.add_argument("--max-claims", type=int, default=100,
                        help="Use 100 for the initial pilot; 0 processes all labelled dev claims.")
    parser.add_argument("--bm25-hits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k1", type=float, default=0.9)
    parser.add_argument("--b", type=float, default=0.4)
    args = parser.parse_args()

    if not args.index_dir.exists():
        raise FileNotFoundError(f"Missing index {args.index_dir}; run build_index.py first.")

    claims = read_jsonl(args.claims)
    claims = stratified_sample(claims, args.max_claims, args.seed)

    searcher = LuceneSearcher(str(args.index_dir))
    searcher.set_bm25(args.k1, args.b)

    candidate_rows: list[dict[str, Any]] = []
    bm25_rows: list[dict[str, Any]] = []
    unique_docs: dict[str, dict[str, Any]] = {}
    counters = {
        "claims": len(claims),
        "claims_with_gold": 0,
        "gold_sets_total": 0,
        "gold_sets_fully_found": 0,
        "gold_doc_ids_missing_from_index": 0,
    }

    for row in tqdm(claims, desc="Retrieving BM25 candidates"):
        claim_id = str(row["id"])
        claim = str(row["claim"])
        label = str(row.get("label", ""))

        hits = searcher.search(claim, k=args.bm25_hits)
        bm25_ids = [hit.docid for hit in hits]
        bm25_scores = {hit.docid: float(hit.score) for hit in hits}

        raw_gold_sets = extract_gold_sets(row) if label in VERIFIABLE_LABELS else []
        counters["gold_sets_total"] += len(raw_gold_sets)
        complete_gold_sets: list[list[str]] = []
        for gold_set in raw_gold_sets:
            present = True
            for doc_id in gold_set:
                if doc_id not in unique_docs:
                    metadata = parse_raw_document(searcher, doc_id)
                    if metadata is None:
                        present = False
                        counters["gold_doc_ids_missing_from_index"] += 1
                    else:
                        unique_docs[doc_id] = metadata
            if present:
                complete_gold_sets.append(gold_set)
                counters["gold_sets_fully_found"] += 1

        for doc_id in bm25_ids:
            if doc_id not in unique_docs:
                metadata = parse_raw_document(searcher, doc_id)
                if metadata is None:
                    continue
                unique_docs[doc_id] = metadata

        candidate_ids = list(dict.fromkeys(bm25_ids + [doc_id for gs in complete_gold_sets for doc_id in gs]))
        candidate_ids = [doc_id for doc_id in candidate_ids if doc_id in unique_docs]
        counters["claims_with_gold"] += bool(complete_gold_sets)

        candidate_rows.append({
            "id": claim_id,
            "claim": claim,
            "label": label,
            "candidate_doc_ids": candidate_ids,
            "gold_evidence_sets": complete_gold_sets,
            "n_original_gold_sets": len(raw_gold_sets),
            "n_complete_gold_sets": len(complete_gold_sets),
        })
        bm25_rows.append({
            "id": claim_id,
            "claim": claim,
            "label": label,
            "ranked_doc_ids": [doc_id for doc_id in bm25_ids if doc_id in unique_docs],
            "scores": [bm25_scores[doc_id] for doc_id in bm25_ids if doc_id in unique_docs],
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "candidate_pool.jsonl", candidate_rows)
    write_jsonl(args.output_dir / "bm25_rankings.jsonl", bm25_rows)
    write_jsonl(args.output_dir / "candidate_docs.jsonl", list(unique_docs.values()))
    write_jsonl(args.output_dir / "claims.jsonl", claims)

    counters["unique_candidate_documents"] = len(unique_docs)
    counters["candidate_pool_strategy"] = f"top_{args.bm25_hits}_BM25_plus_all_recoverable_gold_evidence"
    counters["bm25_k1"] = args.k1
    counters["bm25_b"] = args.b
    counters["seed"] = args.seed
    counters["max_claims_argument"] = args.max_claims
    (args.output_dir / "candidate_stats.json").write_text(json.dumps(counters, indent=2), encoding="utf-8")

    print(json.dumps(counters, indent=2))
    print(f"\nWrote candidate pool to {args.output_dir}")
    print("Check candidate_stats.json. A large number of missing gold IDs indicates a title/sentence-ID mapping or corpus-preparation problem.")


if __name__ == "__main__":
    main()
