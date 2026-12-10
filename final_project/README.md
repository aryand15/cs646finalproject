# Final Project: Sufficiency Labeling

This folder contains the shared sufficiency-labeling component for RQ2. The historical `milestone/` folder is separate and is not part of this component.

## Label definition

A ranked evidence list is **sufficient** when its first `k` documents contain every document in at least one complete gold evidence set. Otherwise it is **insufficient**. In particular, claims with no gold evidence are labeled insufficient. This makes the target depend on retrieved evidence coverage, not just whether the FEVER claim label is NEI.

## Run the labeler

The labeler uses only the Python standard library. It expects two JSONL files:

- Candidate pool rows with `id` and `gold_evidence_sets` (a list of alternative complete evidence sets, each a list of document IDs).
- Ranking rows with `id` and ordered `ranked_doc_ids` (best ranked document first).

Run from the repository root. Set `POOL` and `RANKINGS` to your input paths and `LABELS_OUT` to your desired output path.

```bash
python final_project/label_sufficiency.py \
  --pool "$POOL" \
  --rankings "$RANKINGS" \
  --k 10 \
  --output "$LABELS_OUT"
```

The cutoff is required so each label file is tied to an explicit retrieval depth. Output rows contain `id` and `sufficiency_label`, where `1` means sufficient and `0` means insufficient. Candidate-pool and ranking rows are aligned by ID, so file order can differ. The CLI reports duplicate IDs, missing/extra claim IDs, invalid JSON, and invalid cutoffs as errors.

The reusable `is_sufficient(ranked_doc_ids, gold_evidence_sets, k)` function is defined in [`label_sufficiency.py`](label_sufficiency.py).

## RQ2 logistic heads

Each head learns from 6,000 FEVER training claims in `reranker/splits/head_pool_ids.txt`. Each example represents one claim and one method’s top 10 retrieved sentences. Sort candidates by decreasing score, breaking ties by document ID, and derive the target from complete gold evidence coverage in that ranking. Two methods can therefore have different targets for the same claim.

The five inputs are the maximum score, the first minus the second score, the score sum, the count above 0.5, and the entropy of the softmax-normalized scores (natural logarithms). The count uses raw scores for every method, including BM25 and DPR, whose scores have no probability interpretation. The reranker head uses the saved `1 - P(neutral)` score. Separate maximum support and refute probabilities would require additional model outputs.

Fit the scaler and L2 logistic regression on the training claims only (`C=1`, LBFGS, 1,000 maximum iterations). Predict sufficient when its probability exceeds 0.5. The CLI checks that each candidate has exactly one finite score and rejects evaluation on training IDs.

### Train and evaluate a head

The repository includes the training claim IDs and code. To reproduce the results, obtain the candidate sentences and per-candidate scores for both splits separately, or generate them using the [retrieval and reranker instructions](reranker/README.md). You can keep the data anywhere on disk.

Run from the repository root with Python 3.11. Install the versions used for the reported runs.

```bash
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.6.1 joblib==1.4.2
```

Set the following shell variables for each run. Use the same candidate pools for all four methods.

| Variable | Value |
|---|---|
| `METHOD` | One of `bm25`, `dpr`, `nli_base`, or `reranker` |
| `TRAIN_CANDIDATES`, `DEV_CANDIDATES` | Paths to candidate rows for the fixed 6,000 training claims and the shared 1,000 dev claims, respectively |
| `TRAIN_SCORES`, `DEV_SCORES` | Paths to the chosen method’s scores for those same candidates |
| `MODEL_OUT`, `EVAL_DIR` | A model output path and an evaluation output directory, unique to the method |

Candidate rows contain `claim_id`, the FEVER `label`, `gold_sets`, and 100 distinct `candidates` with a `doc_id` each. Supply one score row per candidate with `claim_id`, `doc_id`, and a finite `score`. The dev sample uses natural BM25 candidates and seed 42 (see [Build the FEVER subset](#build-the-fever-subset)).

```bash
python final_project/train_sufficiency_head.py train --method "$METHOD" --k 10 \
  --candidates "$TRAIN_CANDIDATES" --scores "$TRAIN_SCORES" --model "$MODEL_OUT"

python final_project/train_sufficiency_head.py evaluate --model "$MODEL_OUT" \
  --candidates "$DEV_CANDIDATES" --scores "$DEV_SCORES" --output-dir "$EVAL_DIR"
```

Evaluation reports Macro-F1 and per-class F1 for all claims and for verifiable claims. Each prediction includes the claim ID, FEVER verdict, ordered top-10 sentence IDs, gold sufficiency label, predicted probability, and binary prediction.

### Held-out sufficiency results at k = 10

All four heads used the same 6,000 training claims, disjoint from reranker training and validation, and the same 1,000 dev claims. Each head predicts coverage of its own ranking. The gold-sufficient count shows how often that ranking placed a complete evidence set in the top 10. Macro-F1 averages F1 for the sufficient and insufficient classes with equal weight.

| Scores used by the logistic head | Gold sufficient out of 1,000 | Macro-F1, all 1,000 | Macro-F1, 673 SUPPORTS/REFUTES |
|---|---:|---:|---:|
| BM25 | 405 | 0.679 | 0.669 |
| DPR | 497 | 0.609 | 0.572 |
| Pretrained NLI | 390 | 0.533 | 0.471 |
| Fine-tuned evidential reranker | 529 | 0.781 | 0.815 |

| BM25 head evaluation group | Claims | Gold sufficient | F1 insufficient | F1 sufficient | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| All dev subset claims | 1,000 | 405 | 0.776 | 0.582 | 0.679 |
| SUPPORTS and REFUTES | 673 | 405 | 0.691 | 0.646 | 0.669 |

The training set had 2,189 sufficient examples under BM25 and 3,054 under the fine-tuned reranker. On the verifiable claims, the sufficient fractions reproduce the reported retrieval Hit@10 for training BM25 (0.547), training reranker (0.763), and dev BM25 (0.602).

### RQ2 claim-only control and downstream verifier

First train and evaluate the head with `METHOD=reranker` using fine-tuned reranker scores. For the commands below, keep `EVAL_DIR` set to that run’s evaluation directory. The comparisons use the claim text and each dev candidate’s `title` and `text`. The claim-only control also needs the training claim text and reranker scores.

```bash
python final_project/compare_rq2_baselines.py claim_only \
  --dev-candidates "$DEV_CANDIDATES" --head-eval-dir "$EVAL_DIR" \
  --train-candidates "$TRAIN_CANDIDATES" --train-scores "$TRAIN_SCORES"

python -m pip install torch==2.3.1 transformers==4.41.2 sentencepiece
python final_project/compare_rq2_baselines.py verifier \
  --dev-candidates "$DEV_CANDIDATES" --head-eval-dir "$EVAL_DIR"
```

The claim-only control fits TF-IDF unigram features and L2 logistic regression on the 6,000 head-pool claim texts. Its binary targets describe the fine-tuned reranker's top 10. The downstream verifier uses the pretrained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` checkpoint. It concatenates the ten retrieved title–sentence pairs in rank order as the premise and supplies the claim as the hypothesis. The model's 512-token input limit applies to the pair; any truncation is taken from the end of the evidence. The verifier's sufficiency score is `1 - P(neutral)`. Both controls use a fixed threshold of 0.5.

The verifier downloads its pretrained checkpoint on first use. Pass `--checkpoint PATH` to use a local copy. Both commands verify the dev labels against the reranker-head predictions and produce per-claim predictions and aggregate metrics.

| Method on the fine-tuned reranker's top 10 | Macro-F1, all 1,000 | Macro-F1, 673 verifiable |
|---|---:|---:|
| Logistic head on reranker scores | 0.781 | 0.815 |
| Claim-only TF-IDF + logistic regression | 0.568 | 0.521 |
| Pretrained NLI on concatenated evidence | 0.348 | 0.440 |

At the fixed cutoff, the verifier predicted sufficient for 999 of 1,000 claims, including all 673 verifiable claims. The gold labels contained 529 sufficient cases. The verifier truncated the end of the evidence for 65 inputs. These results characterize this checkpoint and cutoff on the shared dev subset.

# Final Project: ReasonIR and AVeriTeC

This folder section covers the ReasonIR reranking and AVeriTeC components for RQ1. The historical `milestone/` folder is separate and is not part of this component.

## Method

ReasonIR-8B (4-bit quantized, T4 GPU) reranks the shared BM25 top-100 sentences for a 1,000-claim random sample of the FEVER dev set (seed 42). Each candidate is encoded as its page title plus the sentence (tab-separated hyperlink labels stripped), and claims use the instruction "Given a claim, retrieve evidence that supports or refutes it: ". Metrics are Recall@k, EvidenceSetHit@k and MRR@100 over Supported and Refuted claims.

AVeriTeC gold evidence is annotated as question-answer pairs with source URLs, so AVeriTeC metrics are **URL-level** (archive.org prefixes stripped before matching). They are not directly comparable to the FEVER sentence-level numbers.

## Build the FEVER subset

Set `FEVER_DATA` to the shared directory containing the FEVER claims, natural candidate pool, sentence text, and BM25 rankings. Set `SUBSET_DIR` to the desired output directory.

```bash
python final_project/prepare_subset.py "$FEVER_DATA" "$SUBSET_DIR" 1000
```

The script produces candidate rows with the claim, label, gold evidence sets, and candidate sentence IDs, titles and text. It also writes the corresponding BM25 scores.

## Run ReasonIR

Set `DEV_CANDIDATES` to the prepared subset’s candidate data and `REASONIR_SCORES` to the desired output path.

```bash
python final_project/run_reasonir.py "$DEV_CANDIDATES" "$REASONIR_SCORES"
```

Output rows contain `claim_id`, `doc_id` and `score` (higher is better). Rerunning resumes from the last completed claim.

## Evaluate

```bash
python final_project/evaluate.py "$DEV_CANDIDATES" "$REASONIR_SCORES"
```

Any method that writes `claim_id`, `doc_id`, `score` rows can be evaluated the same way.

## AVeriTeC

Set `AVERITEC_DEV` and `TOP_SENTENCES` to the dev claims and retrieved sentences from the AVeriTeC release. Set `PREPARED_DIR` to the preparation output directory. Use its sentence and URL candidates as `SENTENCE_CANDIDATES` and `URL_CANDIDATES`, and choose output paths for `SENTENCE_SCORES` and `URL_SCORES`.

```bash
python final_project/prepare_averitec.py prepare "$AVERITEC_DEV" "$TOP_SENTENCES" "$PREPARED_DIR"
python final_project/score_nli.py "$SENTENCE_CANDIDATES" "$SENTENCE_SCORES"
python final_project/prepare_averitec.py aggregate "$PREPARED_DIR" "$SENTENCE_SCORES" "$URL_SCORES"
python final_project/evaluate.py "$URL_CANDIDATES" "$URL_SCORES"
```

`score_nli.py` takes an optional third argument, a model name or local checkpoint path (default: the pretrained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`). Sentence scores are aggregated to URL scores by taking the maximum.

## Note on formats

These files use `claim_id`, `gold_sets` and per-document scores. The sufficiency labeler uses `id`, `gold_evidence_sets` and `ranked_doc_ids`, so a small conversion is needed to use these scores with it.

## Data

Download the shared experiment data from the [project data folder](https://drive.google.com/drive/folders/1-fjuiOOMDIrp2a8vtdcPkshHqapC6v7l?usp=drive_link).

# Final Project: Evidential reranker

See [`reranker/README.md`](reranker/README.md). The fixed FEVER train claim splits are in
`reranker/splits/`: the sufficiency head must train on `head_pool_ids.txt` (or other claims not
used by the reranker). `score_nli.py` now builds its premise with `fever_text.premise`, which adds
the page title for FEVER sentences and leaves AVeriTeC sentences (empty title) exactly as before.
