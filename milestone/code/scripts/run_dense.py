#!/usr/bin/env python3
"""Run DPR or ReasonIR over the shared per-claim candidate pools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


DPR_QUERY_MODEL = "sentence-transformers/facebook-dpr-question_encoder-single-nq-base"
DPR_DOC_MODEL = "sentence-transformers/facebook-dpr-ctx_encoder-single-nq-base"
REASONIR_MODEL = "reasonir/ReasonIR-8B"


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_models(model_name: str, device: str):
    if model_name == "dpr":
        query_model = SentenceTransformer(DPR_QUERY_MODEL, device=device)
        doc_model = SentenceTransformer(DPR_DOC_MODEL, device=device)
    elif model_name == "reasonir":
        model_kwargs = {"torch_dtype": "auto"}
        shared = SentenceTransformer(
            REASONIR_MODEL,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
            device=device,
        )
        query_model = shared
        doc_model = shared
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return query_model, doc_model


def encode_to_memmap(
    model: SentenceTransformer,
    texts: list[str],
    output_path: Path,
    batch_size: int,
    max_seq_length: int,
    overwrite: bool,
    description: str,
) -> np.ndarray:
    ids_path = output_path.with_suffix(".meta.json")
    if output_path.exists() and ids_path.exists() and not overwrite:
        metadata = json.loads(ids_path.read_text(encoding="utf-8"))
        if metadata.get("n_texts") == len(texts) and metadata.get("max_seq_length") == max_seq_length:
            print(f"[reuse] Existing embeddings: {output_path}")
            return np.load(output_path, mmap_mode="r")
        raise RuntimeError(
            f"Embedding cache {output_path} exists but metadata does not match. "
            "Delete it or rerun with --overwrite-embeddings."
        )

    if not texts:
        raise ValueError("No texts to encode.")

    if hasattr(model, "max_seq_length"):
        model.max_seq_length = max_seq_length

    first_end = min(batch_size, len(texts))
    first = model.encode(
        texts[:first_end],
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    first = np.asarray(first, dtype=np.float32)
    if first.ndim != 2:
        raise RuntimeError(f"Expected 2D embeddings, got shape {first.shape}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    mmap = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float16,
        shape=(len(texts), first.shape[1]),
    )
    mmap[:first_end] = first.astype(np.float16)

    for start in tqdm(range(first_end, len(texts), batch_size), desc=description):
        end = min(start + batch_size, len(texts))
        batch = model.encode(
            texts[start:end],
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        mmap[start:end] = np.asarray(batch, dtype=np.float32).astype(np.float16)

    mmap.flush()
    del mmap
    ids_path.write_text(json.dumps({
        "n_texts": len(texts),
        "embedding_dim": int(first.shape[1]),
        "dtype": "float16",
        "max_seq_length": max_seq_length,
    }, indent=2), encoding="utf-8")
    return np.load(output_path, mmap_mode="r")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["dpr", "reasonir"], required=True)
    parser.add_argument("--pool", type=Path, default=Path("data/experiments/fever_pilot/candidate_pool.jsonl"))
    parser.add_argument("--candidate-docs", type=Path, default=Path("data/experiments/fever_pilot/candidate_docs.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments/fever_pilot"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    parser.add_argument("--overwrite-embeddings", action="store_true")
    args = parser.parse_args()

    pools = read_jsonl(args.pool)
    documents = read_jsonl(args.candidate_docs)
    if not pools or not documents:
        raise ValueError("Candidate pool or candidate document file is empty. Run generate_candidates.py first.")

    doc_ids = [str(row["id"]) for row in documents]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("candidate_docs.jsonl contains duplicate document IDs.")
    doc_to_index = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    doc_texts = [f"{row.get('title', '')} [SEP] {row.get('text', row.get('contents', ''))}".strip() for row in documents]
    query_texts = [str(row["claim"]) for row in pools]

    device = choose_device(args.device)
    print(f"Model: {args.model}\nDevice: {device}\nCandidate documents: {len(documents):,}\nClaims: {len(pools):,}")
    if args.model == "reasonir" and device == "cpu":
        print("WARNING: ReasonIR-8B on CPU will be very slow and may exceed system RAM. A GPU with substantial memory is strongly recommended.")

    query_model, doc_model = load_models(args.model, device)
    if hasattr(query_model, "max_seq_length"):
        query_model.max_seq_length = args.max_seq_length
    if hasattr(doc_model, "max_seq_length"):
        doc_model.max_seq_length = args.max_seq_length

    model_out = args.output_dir / args.model
    model_out.mkdir(parents=True, exist_ok=True)
    embeddings_path = model_out / "document_embeddings.npy"
    doc_embeddings = encode_to_memmap(
        doc_model,
        doc_texts,
        embeddings_path,
        args.batch_size,
        args.max_seq_length,
        args.overwrite_embeddings,
        f"Encoding {args.model} documents",
    )

    query_embeddings = query_model.encode(
        query_texts,
        batch_size=max(1, min(args.batch_size, 32)),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    query_embeddings = np.asarray(query_embeddings, dtype=np.float32)

    ranking_rows: list[dict[str, Any]] = []
    for pool, query_embedding in tqdm(zip(pools, query_embeddings), total=len(pools), desc=f"Ranking with {args.model}"):
        candidate_ids = [doc_id for doc_id in pool["candidate_doc_ids"] if doc_id in doc_to_index]
        if not candidate_ids:
            ranked_ids: list[str] = []
            ranked_scores: list[float] = []
        else:
            indices = np.asarray([doc_to_index[doc_id] for doc_id in candidate_ids], dtype=np.int64)
            candidate_embeddings = np.asarray(doc_embeddings[indices], dtype=np.float32)
            scores = candidate_embeddings @ query_embedding
            order = np.argsort(-scores, kind="stable")
            ranked_ids = [candidate_ids[int(i)] for i in order]
            ranked_scores = [float(scores[int(i)]) for i in order]

        ranking_rows.append({
            "id": str(pool["id"]),
            "claim": pool["claim"],
            "label": pool.get("label", ""),
            "ranked_doc_ids": ranked_ids,
            "scores": ranked_scores,
        })

    output_path = model_out / "rankings.jsonl"
    write_jsonl(output_path, ranking_rows)
    run_metadata = {
        "model": args.model,
        "device": device,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "n_claims": len(pools),
        "n_unique_candidate_docs": len(documents),
        "document_embedding_dtype": "float16 on disk; cast to float32 for dot products",
        "similarity": "dot product",
        "query_model": DPR_QUERY_MODEL if args.model == "dpr" else REASONIR_MODEL,
        "document_model": DPR_DOC_MODEL if args.model == "dpr" else REASONIR_MODEL,
    }
    (model_out / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print(f"\n[done] Wrote {output_path}")


if __name__ == "__main__":
    main()
