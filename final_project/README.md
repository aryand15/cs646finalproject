# Final Project: Sufficiency Labeling

This folder contains the shared sufficiency-labeling component for RQ2. The historical `milestone/` folder is separate and is not part of this component.

## Label definition

A ranked evidence list is **sufficient** when its first `k` documents contain every document in at least one complete gold evidence set. Otherwise it is **insufficient**. In particular, claims with no gold evidence are labeled insufficient. This makes the target depend on retrieved evidence coverage, not just whether the FEVER claim label is NEI.

## Run the labeler

The labeler uses only the Python standard library. It expects two JSONL files:

- Candidate pool rows with `id` and `gold_evidence_sets` (a list of alternative complete evidence sets, each a list of document IDs).
- Ranking rows with `id` and ordered `ranked_doc_ids` (best ranked document first).

Run from the repository root, substituting the shared input file paths and the desired cutoff:

```bash
python final_project/label_sufficiency.py \
  --pool path/to/candidate_pool.jsonl \
  --rankings path/to/rankings.jsonl \
  --k 10 \
  --output path/to/sufficiency_labels_k10.jsonl
```

The cutoff is required so each label file is tied to an explicit retrieval depth. Output rows contain `id` and `sufficiency_label`, where `1` means sufficient and `0` means insufficient. Candidate-pool and ranking rows are aligned by ID, so file order can differ. The CLI reports duplicate IDs, missing/extra claim IDs, invalid JSON, and invalid cutoffs as errors.

The reusable `is_sufficient(ranked_doc_ids, gold_evidence_sets, k)` function is defined in [`label_sufficiency.py`](label_sufficiency.py).

# Final Project: ReasonIR and AVeriTeC

This folder section covers the ReasonIR reranking and AVeriTeC components for RQ1. The historical `milestone/` folder is separate and is not part of this component.

## Method

ReasonIR-8B (4-bit quantized, T4 GPU) reranks the shared BM25 top-100 sentences for a 1,000-claim random sample of the FEVER dev set (seed 42). Each candidate is encoded as its page title plus the sentence (tab-separated hyperlink labels stripped), and claims use the instruction "Given a claim, retrieve evidence that supports or refutes it: ". Metrics are Recall@k, EvidenceSetHit@k and MRR@100 over Supported and Refuted claims.

AVeriTeC gold evidence is annotated as question-answer pairs with source URLs, so AVeriTeC metrics are **URL-level** (archive.org prefixes stripped before matching). They are not directly comparable to the FEVER sentence-level numbers.

## Build the FEVER subset

Expects the shared `claims.jsonl`, `candidate_pool_natural.jsonl`, `candidate_docs.jsonl` and `bm25_rankings.jsonl` in one folder.

```bash
python final_project/prepare_subset.py path/to/data path/to/subset 1000
```

Outputs `candidates.jsonl` (claim, label, `gold_sets`, and candidates with `doc_id`, `title`, `text`) and `bm25_scores.jsonl`.

## Run ReasonIR

```bash
python final_project/run_reasonir.py path/to/subset/candidates.jsonl path/to/reasonir_scores.jsonl
```

Output rows contain `claim_id`, `doc_id` and `score` (higher is better). Rerunning resumes from the last completed claim.

## Evaluate

```bash
python final_project/evaluate.py path/to/subset/candidates.jsonl path/to/reasonir_scores.jsonl
```

Any method that writes `claim_id`, `doc_id`, `score` rows can be evaluated the same way.

## AVeriTeC

Expects `data/dev.json` and `data_store/dev_top_k_sentences.json` from the AVeriTeC release.

```bash
python final_project/prepare_averitec.py prepare data/dev.json data_store/dev_top_k_sentences.json out
python final_project/score_nli.py out/sentence_candidates.jsonl out/nli_sentence_scores.jsonl
python final_project/prepare_averitec.py aggregate out out/nli_sentence_scores.jsonl out/nli_url_scores.jsonl
python final_project/evaluate.py out/url_candidates.jsonl out/nli_url_scores.jsonl
```

`score_nli.py` takes an optional third argument, a model name or local checkpoint path (default: the pretrained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`). Sentence scores are aggregated to URL scores by taking the maximum.

## Note on formats

These files use `claim_id`, `gold_sets` and per-document scores. The sufficiency labeler uses `id`, `gold_evidence_sets` and `ranked_doc_ids`, so a small conversion is needed to use these scores with it.

## Data

The candidate and score files are too large for this repository: https://drive.google.com/drive/folders/1-fjuiOOMDIrp2a8vtdcPkshHqapC6v7l?usp=drive_link.

# Final Project: Evidential reranker

See [`reranker/README.md`](reranker/README.md). The fixed FEVER train claim splits are in
`reranker/splits/`: the sufficiency head must train on `head_pool_ids.txt` (or other claims not
used by the reranker). `score_nli.py` now builds its premise with `fever_text.premise`, which adds
the page title for FEVER sentences and leaves AVeriTeC sentences (empty title) exactly as before.
