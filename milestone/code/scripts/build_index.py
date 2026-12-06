#!/usr/bin/env python3
"""Build a Pyserini/Lucene BM25 index over the sentence-level FEVER corpus."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection-dir", type=Path, default=Path("data/processed/lucene_collection"))
    parser.add_argument("--index-dir", type=Path, default=Path("indexes/fever_sentences"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    corpus = args.collection_dir / "corpus.jsonl"
    if not corpus.exists():
        raise FileNotFoundError(f"Missing {corpus}. Run prepare_corpus.py first.")
    if args.index_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.index_dir} already exists. Pass --overwrite to rebuild.")
        shutil.rmtree(args.index_dir)

    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", str(args.collection_dir),
        "--index", str(args.index_dir),
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", str(args.threads),
        "--storeRaw",
    ]
    print("Running:\n  " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"\n[done] Lucene index created at {args.index_dir}")


if __name__ == "__main__":
    main()
