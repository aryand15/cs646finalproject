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

## Results (FEVER dev, shared 1,000-claim subset)

The same 1,000 dev claims ReasonIR was run on (`prepare_subset.py`, seed 42; 673 Supported/Refuted
claims are scored). Every method reranks the same BM25 top-100 sentences per claim, so R@100 and
Hit@100 are identical for all methods (0.821 / 0.789) and are the ceiling for any reranker.
Metrics are from `final_project/evaluate.py`. Nothing was tuned on this subset. Raw outputs: `results/`.

| Method | R@1 | R@5 | R@10 | MRR@100 | Hit@5 | Hit@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (k1 = 0.9, b = 0.4) | 0.319 | 0.548 | 0.630 | 0.453 | 0.525 | 0.602 |
| DPR (single-nq-base, no fine-tuning) | 0.498 | 0.728 | 0.775 | 0.633 | 0.688 | 0.738 |
| ReasonIR-8B (4-bit, Roland's run) | 0.404 | 0.636 | 0.716 | 0.536 | 0.605 | 0.682 |
| NLI checkpoint, no fine-tuning | 0.311 | 0.532 | 0.604 | 0.430 | 0.516 | 0.579 |
| **Evidential reranker (ours)** | **0.751** | **0.813** | **0.819** | **0.819** | **0.779** | **0.786** |
| Reranker, BM25 negatives only (ablation) | 0.753 | 0.813 | 0.818 | 0.821 | 0.777 | 0.783 |

Fine-tuning beats the base NLI checkpoint on every metric; the base checkpoint alone is slightly
below BM25. The fine-tuned reranker's Hit@10 (0.786) is close to the BM25 ceiling (0.789).

### Single- vs multi-sentence gold evidence

*Single*: at least one gold evidence set is one sentence (606 claims). *Multi*: every gold set
needs two or more sentences (67 claims). Hit@100 ceiling: 0.847 single, 0.269 multi.
Script: `eval_by_evidence_size.py`; output: `results/dev_by_evidence_size.tsv`.

| Method | Subset | R@1 | R@5 | R@10 | MRR@100 | Hit@5 | Hit@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | single | 0.340 | 0.579 | 0.660 | 0.460 | 0.576 | 0.657 |
| BM25 | multi | 0.132 | 0.271 | 0.356 | 0.389 | 0.060 | 0.104 |
| DPR | single | 0.525 | 0.761 | 0.808 | 0.633 | 0.756 | 0.804 |
| DPR | multi | 0.255 | 0.427 | 0.474 | 0.631 | 0.075 | 0.149 |
| ReasonIR | single | 0.425 | 0.669 | 0.746 | 0.536 | 0.667 | 0.743 |
| ReasonIR | multi | 0.211 | 0.341 | 0.443 | 0.536 | 0.045 | 0.134 |
| NLI base | single | 0.337 | 0.572 | 0.645 | 0.450 | 0.571 | 0.642 |
| NLI base | multi | 0.075 | 0.172 | 0.234 | 0.247 | 0.015 | 0.015 |
| Evidential reranker | single | 0.797 | 0.848 | 0.850 | 0.827 | 0.843 | 0.847 |
| Evidential reranker | multi | 0.332 | 0.502 | 0.539 | 0.752 | 0.194 | 0.239 |
| Reranker, BM25 negatives only | single | 0.799 | 0.848 | 0.850 | 0.828 | 0.843 | 0.845 |
| Reranker, BM25 negatives only | multi | 0.340 | 0.498 | 0.534 | 0.760 | 0.179 | 0.224 |

Multi-sentence claims are few (67) and their BM25 ceiling is low (Hit@100 0.269), so those numbers
are noisy. Sentences are scored one at a time, which is the limitation noted in the milestone.

### Ablation: BM25 negatives only

Same split, seed and training settings, but `mine_training_data.py pairs --neg-source bm25`: all 7
negatives of a verifiable claim are drawn at random from its BM25 top 100 (no same-page negatives);
NEI claims still give 8 BM25 negatives. 160,000 pairs (6,667 / 6,667 / 146,666), 0 claims skipped,
0 claims short of 7 negatives (`results/*_bm25neg.stats.json`). The default (`--neg-source mixed`)
re-mined byte-identical to the main model's training pairs, so the flag does not change the main run.

On the dev subset the ablation is within 0.003 of the main reranker on every metric (MRR@100 0.821
vs 0.819, Hit@10 0.783 vs 0.786): **the same-page negatives make no measurable difference here.**
These are single runs with no significance test, so a difference this small should be read as no
difference. For context, 1,522 of the 66,555 non-gold dev candidates (2.3%) come from a gold page,
and 425 of the 673 verifiable claims have at least one such candidate.
Its validation numbers (`results/val_metrics_bm25neg.json`: Hit@1 0.678 -> 0.985) are on val pairs
mined the same BM25-only way, so they are not comparable to the main model's val numbers.

### Validation check (held-out FEVER train claims, `results/val_metrics.json`)

On the 1,000 val claims with gold evidence (8 sentences each): gold-sentence Hit@1 0.633 -> 0.944,
MRR 0.753 -> 0.968, verdict accuracy on gold sentences 0.972 -> 0.977.

### Sufficiency-head pool (6,000 FEVER train claims, never seen by the reranker)

BM25 candidates and reranker scores exist for all 6,000 claims (600,000 rows each). On its 4,000
Supported/Refuted claims: BM25 MRR@100 0.411, reranker 0.793; Hit@10 0.547 vs 0.763
(`results/head_pool_*_metrics.tsv`). The files are too large for git (see "Where things are").

## Run log

- Cluster: UMass Unity. GPU jobs on `gpu-highvram`, `--qos=short`, one NVIDIA A100-SXM4-80GB
  (driver 595.91.07). CPU jobs on `cpu`, 8 cores, 32 GB. Job scripts: `slurm/` (they source `slurm/env.sh`).
- Software: Python 3.12.3, OpenJDK 21.0.13, torch 2.11.0+cu128, transformers 4.57.6, pyserini 2.0.0,
  sentence-transformers 5.7.0 (full list: `results/pip_freeze.txt`).
- Index: FEVER 2017 wiki dump, 109 shards, 5,416,536 pages, 25,247,890 sentences (same counts as the
  milestone). BM25 top-100 on this index is identical to Seungmin's dev rankings on 10/10 spot-checked
  claims, and all 457 gold IDs of 300 random train claims resolve. Note: `wiki-pages.zip` contains macOS
  `__MACOSX/._wiki-*.jsonl` files, so `prepare_corpus.py` must be pointed at `wiki-pages-extracted/wiki-pages`.
- Dev subset: Roland's `candidates.jsonl` (byte-identical to `prepare_subset.py` run on Seungmin's
  full-dev files); `bm25_scores.jsonl` built the same way from Seungmin's `bm25_rankings.jsonl`
  (`slurm/build_dev_bm25.py`). No claim ID or claim text overlaps the three train splits (`slurm/check_dev_subset.py`).
- Mining: 160,000 train pairs (6,667 entailment / 6,667 contradiction / 146,666 neutral), 12,000 val
  pairs; 0 claims skipped for missing gold (`results/*_pairs.stats.json`).
- Training: defaults (1 epoch = 5,000 steps, batch 32, lr 2e-5, bf16, seed 42), one job, 9.1 min
  training time; training loss 0.089 averaged over the epoch.
- DPR: `final_project/run_dpr.py`, same checkpoints and settings as `milestone/code/scripts/run_dense.py`
  (passage `title [SEP] sentence`, max length 256, batch 16, fp16 embeddings, dot product). Unlike the
  milestone run, sentence text has the tab-separated hyperlink labels stripped, as in `candidates.jsonl`.

| Step | Job | Wall time |
|---|---|---:|
| Index build (rerun; first attempt failed on the `__MACOSX` files) | CPU | 12:42 |
| Smoke test (200 claims, 20 steps, 20 dev claims) | A100 | 1:46 |
| Mine train + val pairs | CPU | 2:56 |
| Head-pool BM25 candidates | CPU | 1:19 |
| Train reranker | A100 | 10:26 |
| Score dev: NLI base + reranker | A100 | 6:14 |
| DPR on dev | A100 | 1:51 |
| Score head pool with reranker | A100 | 17:07 |
| Zip checkpoint + head pool, unzip and verify | CPU | 10:47 |
| Ablation: mine BM25-only pairs (+ default re-mine check) | CPU | 3:34 |
| Ablation: train (9.0 min) + score dev | A100 | 13:00 |

## Where things are (not in git)

For the team Drive, packed as two zips, both verified after unzipping (every checkpoint file has
the same md5, and scores on 5 dev claims are identical to the original's; the head-pool files have
6,000 claims each): `reranker_checkpoint.zip` (661,749,293 bytes) and `head_pool.zip` (63,230,322 bytes).

- Checkpoint: `model/final` (DeBERTa-v3-base, 738 MB, keeps `id2label` with `neutral`), usable as
  `python final_project/score_nli.py CANDS OUT path/to/final`.
- Head-pool files for the sufficiency head: `head_pool/candidates.jsonl`, `bm25_scores.jsonl`,
  `reranker_scores.jsonl` (same formats as `prepare_subset.py` and `score_nli.py`).
- Dev score files: `dev_nli_base_scores.jsonl`, `dev_reranker_scores.jsonl`, `dev_dpr_scores.jsonl`.
