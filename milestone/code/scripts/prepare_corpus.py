#!/usr/bin/env python3
"""Convert FEVER's Wikipedia JSONL pages into sentence-level Lucene documents."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterator

from tqdm import tqdm


def canonical_page_id(value: str) -> str:
    """Normalize FEVER page identifiers (which conventionally use underscores)."""
    return str(value).strip().replace(" ", "_")


def make_doc_id(page_id: str, sentence_id: int) -> str:
    return f"{canonical_page_id(page_id)}__SENT__{int(sentence_id)}"


def iter_jsonl_files(root: Path) -> Iterator[Path]:
    files = sorted(root.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl files found under {root}")
    yield from files


def parse_sentence_lines(lines_value: object) -> Iterator[tuple[int, str]]:
    """Parse FEVER's `lines` string: one `sentence_id<TAB>sentence` per line."""
    if not isinstance(lines_value, str):
        return
    for raw_line in lines_value.splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t", 1)
        if len(parts) != 2:
            continue
        try:
            sentence_id = int(parts[0].strip())
        except ValueError:
            continue
        sentence = parts[1].strip()
        if sentence:
            yield sentence_id, sentence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki-dir", type=Path, required=True,
                        help="Directory containing extracted FEVER wiki-pages *.jsonl files.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-pages", type=int, default=0,
                        help="Optional smoke-test limit; 0 processes every page.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    collection_dir = args.output_dir / "lucene_collection"
    collection_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = collection_dir / "corpus.jsonl"
    stats_path = args.output_dir / "corpus_stats.json"

    if corpus_path.exists() and not args.overwrite:
        raise FileExistsError(f"{corpus_path} already exists. Pass --overwrite to rebuild it.")

    files = list(iter_jsonl_files(args.wiki_dir))
    pages_seen = 0
    docs_written = 0
    malformed = 0

    with corpus_path.open("w", encoding="utf-8") as out:
        for file_path in tqdm(files, desc="Reading Wikipedia shards"):
            with file_path.open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    try:
                        page = json.loads(line)
                    except json.JSONDecodeError:
                        malformed += 1
                        continue

                    page_id = page.get("id")
                    if not page_id:
                        continue
                    pages_seen += 1
                    title = str(page_id).replace("_", " ")

                    for sentence_id, sentence in parse_sentence_lines(page.get("lines")):
                        doc_id = make_doc_id(str(page_id), sentence_id)
                        contents = f"{title}. {sentence}"
                        row = {
                            "id": doc_id,
                            "contents": contents,
                            "title": title,
                            "text": sentence,
                            "page_id": canonical_page_id(str(page_id)),
                            "sentence_id": sentence_id,
                        }
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        docs_written += 1

                    if args.max_pages and pages_seen >= args.max_pages:
                        break
            if args.max_pages and pages_seen >= args.max_pages:
                break

    stats = {
        "wiki_dir": str(args.wiki_dir),
        "files_read": len(files),
        "pages_seen": pages_seen,
        "sentence_documents_written": docs_written,
        "malformed_json_lines": malformed,
        "corpus_jsonl": str(corpus_path),
        "smoke_test_max_pages": args.max_pages,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    if docs_written == 0:
        raise RuntimeError("No sentence documents were written. Check the extracted FEVER wiki dump format.")


if __name__ == "__main__":
    main()
