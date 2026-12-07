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
