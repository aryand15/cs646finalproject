# Evidential reranker

Fine-tunes `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` as a three-way classifier over
(claim, evidence sentence): Supported (entailment), Refuted (contradiction) or not evidential
(neutral). Sentences are ranked by `1 - P(neutral)`, so a sentence ranks high only if it takes a
side on the claim. The labels and `id2label` stay the same as the base checkpoint, so the trained
model works directly with `final_project/score_nli.py`.

## Claim splits (fixed, already in `splits/`)

`select_train_claims.py` splits FEVER `train.jsonl` with seed 646 into three disjoint, label-balanced sets:

| File | Claims | Use |
|---|---:|---|
| `reranker_train_ids.txt` | 20,000 (6,667 / 6,667 / 6,666) | reranker training |
| `reranker_val_ids.txt` | 1,500 (500 each) | sanity check during training only |
| `head_pool_ids.txt` | 6,000 (2,000 each) | sufficiency head; never seen by the reranker |

No claim text appears in more than one set, and the 3 train claims whose text also appears in the
dev set are excluded. **Anything trained on reranker scores (the sufficiency head) must use claims
from `head_pool_ids.txt`**, or any train claims not in the two reranker files, so its inputs are
not inflated by claims the reranker memorized.

## Training data

`mine_training_data.py pairs` builds 8 pairs per claim (about 160k in total):

- Supported/Refuted claims: one gold sentence, preferring single-sentence evidence sets so the
  verdict label applies to that sentence alone, plus 7 neutral negatives. Up to 3 come from the gold
  Wikipedia pages (on topic by construction) and the rest from the claim's BM25 top 100.
- NEI claims: 8 neutral negatives from the claim's BM25 top 100.

BM25 uses the same index and settings as the dev candidates (k1 = 0.9, b = 0.4, depth 100).
Inputs are `(premise, claim)` with premise `"Title: sentence"` (`final_project/fever_text.py`), the
same format `score_nli.py` uses at test time. Known label noise: FEVER evidence annotation is not
exhaustive, so a few BM25 negatives are real evidence; a gold sentence taken from a multi-sentence
set may only partly support its verdict label.

## Run

`run_reranker.sh` runs everything: mining, training, dev scoring with and without fine-tuning, and
candidate files plus reranker scores for the head pool. Set `WORK`, `INDEX` and `DEV_SUBSET` at the top.

Individual steps:

```bash
python final_project/reranker/mine_training_data.py pairs TRAIN.jsonl final_project/reranker/splits/reranker_train_ids.txt INDEX train_pairs.jsonl
python final_project/reranker/mine_training_data.py pairs TRAIN.jsonl final_project/reranker/splits/reranker_val_ids.txt INDEX val_pairs.jsonl
python final_project/reranker/train_reranker.py train_pairs.jsonl val_pairs.jsonl model   # add --fp16 on a T4
python final_project/score_nli.py subset/candidates.jsonl reranker_scores.jsonl model/final
python final_project/evaluate.py subset/candidates.jsonl reranker_scores.jsonl
```

`mine_training_data.py candidates TRAIN.jsonl IDS INDEX OUT_DIR` writes `candidates.jsonl` and
`bm25_scores.jsonl` for any set of train claims, in the same format as `prepare_subset.py`.

Training defaults: 1 epoch, batch 32, learning rate 2e-5, linear schedule with 10% warmup, weight
decay 0.01, max length 256, seed 42, bf16 when the GPU supports it. `model/val_metrics.json`
records gold-sentence Hit@1, MRR and verdict accuracy on the validation claims, before and after training.
