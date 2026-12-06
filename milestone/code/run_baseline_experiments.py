#!/usr/bin/env python3
"""Run the FEVER baseline retrieval experiment outside Google Colab.

The project directory must contain ``requirements.txt`` and the scripts
``download_fever.py``, ``prepare_corpus.py``, ``build_index.py``,
``generate_candidates.py``, ``run_dense.py``, and ``evaluate.py`` under
``scripts/``. Install the project's requirements before running this script.

Example:
    python milestone/code/run_baseline_experiments.py --project-dir milestone/code
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the FEVER BM25 and DPR baseline experiments locally."
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="FEVER baseline project directory (default: this script's directory).",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path("data/experiments/fever_pilot"),
        help="Experiment output directory, relative to project-dir unless absolute.",
    )
    parser.add_argument("--max-claims", type=int, default=100)
    parser.add_argument("--bm25-hits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument(
        "--device",
        default="auto",
        help="Dense model device (auto, cpu, cuda, or another supported device).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse existing raw data instead of running download_fever.py.",
    )
    parser.add_argument(
        "--skip-dense",
        action="store_true",
        help="Skip the DPR run and evaluate BM25 only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild the processed corpus and Lucene index if they already exist.",
    )
    return parser.parse_args()


def resolve(project: Path, path: Path) -> Path:
    return path if path.is_absolute() else project / path


def run(project: Path, *args: str) -> None:
    command = [sys.executable, *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=project, check=True)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    project = args.project_dir.expanduser().resolve()
    exp = resolve(project, args.experiment_dir.expanduser())

    required = [
        project / "requirements.txt",
        *(project / "scripts" / name for name in (
            "download_fever.py",
            "prepare_corpus.py",
            "build_index.py",
            "generate_candidates.py",
            "run_dense.py",
            "evaluate.py",
        )),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print(
            "This runner needs the FEVER baseline project files. Missing:\n  "
            + "\n  ".join(missing)
            + "\nPass --project-dir pointing to the milestone/code folder.",
            file=sys.stderr,
        )
        return 2
    if args.max_claims < 0 or min(args.bm25_hits, args.threads, args.batch_size, args.max_seq_length) < 1:
        print("Numeric limits must be positive (max-claims may be 0 for all claims).", file=sys.stderr)
        return 2

    raw = project / "data" / "raw"
    processed = project / "data" / "processed"
    index = project / "indexes" / "fever_sentences"
    claims = raw / "shared_task_dev.jsonl"
    wiki = raw / "wiki-pages-extracted"
    collection = processed / "lucene_collection"

    if not args.skip_download:
        run(project, "scripts/download_fever.py", "--data-dir", "data/raw")
    if not claims.is_file():
        raise FileNotFoundError(f"Claims file not found: {claims}")
    if not wiki.is_dir():
        raise FileNotFoundError(f"Extracted wiki directory not found: {wiki}")

    prepare_args = ["scripts/prepare_corpus.py", "--wiki-dir", str(wiki), "--output-dir", str(processed)]
    if args.overwrite:
        prepare_args.append("--overwrite")
    run(project, *prepare_args)
    stats_path = processed / "corpus_stats.json"
    if stats_path.exists():
        print("Corpus statistics:")
        print(json.dumps(json.loads(stats_path.read_text(encoding="utf-8")), indent=2))

    index_args = [
        "scripts/build_index.py",
        "--collection-dir", str(collection),
        "--index-dir", str(index),
        "--threads", str(args.threads),
    ]
    if args.overwrite:
        index_args.append("--overwrite")
    run(project, *index_args)
    run(
        project,
        "scripts/generate_candidates.py",
        "--claims", str(claims),
        "--index-dir", str(index),
        "--output-dir", str(exp),
        "--max-claims", str(args.max_claims),
        "--bm25-hits", str(args.bm25_hits),
        "--seed", str(args.seed),
    )
    candidate_stats = exp / "candidate_stats.json"
    if candidate_stats.exists():
        print("Candidate statistics:")
        print(json.dumps(json.loads(candidate_stats.read_text(encoding="utf-8")), indent=2))

    pool = exp / "candidate_pool.jsonl"
    bm25 = exp / "bm25_rankings.jsonl"
    dpr = exp / "dpr" / "rankings.jsonl"
    if not args.skip_dense:
        device = args.device
        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        run(
            project,
            "scripts/run_dense.py",
            "--model", "dpr",
            "--pool", str(pool),
            "--candidate-docs", str(exp / "candidate_docs.jsonl"),
            "--output-dir", str(exp),
            "--batch-size", str(args.batch_size),
            "--max-seq-length", str(args.max_seq_length),
            "--device", device,
        )

    evaluation = exp / "evaluation"
    eval_args = ["scripts/evaluate.py", "--pool", str(pool), "--bm25", str(bm25), "--output-dir", str(evaluation)]
    if not args.skip_dense:
        eval_args.extend(["--dpr", str(dpr)])
    run(project, *eval_args)

    if not args.skip_dense:
        bm25_rows = read_jsonl(bm25)
        bm25_by_id = {str(row["id"]): row for row in bm25_rows}
        filtered = []
        for row in read_jsonl(dpr):
            allowed = set(bm25_by_id[str(row["id"])]["ranked_doc_ids"])
            pairs = [
                (doc_id, score)
                for doc_id, score in zip(row["ranked_doc_ids"], row["scores"])
                if doc_id in allowed
            ]
            filtered.append({
                **row,
                "ranked_doc_ids": [doc_id for doc_id, _ in pairs],
                "scores": [score for _, score in pairs],
            })
        fair_dpr = exp / "dpr" / "rankings_bm25_top100.jsonl"
        write_jsonl(fair_dpr, filtered)
        fair_eval = exp / "evaluation_fair"
        run(
            project,
            "scripts/evaluate.py",
            "--pool", str(pool),
            "--bm25", str(bm25),
            "--dpr", str(fair_dpr),
            "--output-dir", str(fair_eval),
        )

    print(f"Experiment outputs: {exp}")
    print(f"Evaluation outputs: {evaluation}")
    if not args.skip_dense:
        print(f"Fair DPR evaluation outputs: {exp / 'evaluation_fair'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
