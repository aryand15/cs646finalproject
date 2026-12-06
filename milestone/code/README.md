# FEVER Retrieval Baselines: BM25, DPR, and ReasonIR

This project runs the three must-have retrieval baselines for the claim-verification project:

1. **BM25** with Pyserini/Lucene.
2. **DPR** with pretrained question and context encoders.
3. **ReasonIR-8B** with the official Sentence Transformers interface.

The workflow is designed for an initial **100-claim FEVER development pilot**. Increase `--max-claims` after the pipeline works end to end.

## Quick start

Run these commands from this `code/` directory. First create the environment and install the dependencies described below, then run the complete BM25 + DPR pipeline:

```bash
python run_baseline_experiments.py
```

The runner downloads FEVER data, prepares the corpus, builds the index, generates candidates, runs DPR, and evaluates the rankings. Use `python run_baseline_experiments.py --help` to see options. To run an experiment with existing raw data, pass `--skip-download`. Its outputs default to `data/experiments/fever_pilot/` under this directory; the committed milestone snapshot is stored separately in `../results/fever_pilot/`.

## Experimental setup and limitation

For each claim, `generate_candidates.py` creates a shared candidate pool consisting of:

- the top 100 sentence documents retrieved by BM25 from the indexed FEVER Wikipedia dump; and
- every annotated gold evidence sentence that can be found in that dump.

DPR and ReasonIR rerank this same candidate pool. BM25's ranking is its original top-100 full-index result. This is a **BM25 candidate-generation + dense/reasoning-aware reranking experiment**, not a comparison of three independent full-corpus retrieval systems. The shared pool deliberately includes gold evidence so that DPR and ReasonIR can be tested on hard, topically related negatives even when BM25 did not retrieve the gold sentence. Report this restriction explicitly.

The retrieval metrics are macro-averaged over `SUPPORTS` and `REFUTES` claims for which at least one complete gold evidence set was recovered from the Wikipedia dump. `NOT ENOUGH INFO` claims have no gold evidence and are excluded from Recall/MRR. The script reports how many claims were excluded because their gold evidence could not be mapped to the corpus.

For a claim with alternative gold evidence sets, Recall@k is the **maximum fraction of any one complete evidence set** found in the top k. `EvidenceSetHit@k` is 1 only when all sentences in at least one valid gold evidence set appear in the top k. `MRR@100` is the reciprocal rank of the first gold sentence, truncated at rank 100.

## 1. Environment

Pyserini's current installation instructions specify Python 3.12 and Java 21. Install Java 21 first. A Conda environment is a straightforward option:

```bash
conda create -n fever-retrieval python=3.12 openjdk=21 -c conda-forge -y
conda activate fever-retrieval
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For neural encoders, install a PyTorch build compatible with your GPU/CUDA setup. If the `pip install -r requirements.txt` command changes your Torch installation, reinstall the correct PyTorch build using the official PyTorch selector.

Check Java:

```bash
java -version
```

The output should show Java 21. If Pyserini cannot find Java, set `JAVA_HOME` to your Java 21 installation.

## 2. Download FEVER

From the project root:

```bash
python scripts/download_fever.py --data-dir data/raw
```

This downloads:

- `train.jsonl`
- `shared_task_dev.jsonl` (labelled development set)
- `wiki-pages.zip` (preprocessed June 2017 Wikipedia dump)

The Wikipedia archive is large and takes substantial disk space to download, extract, and index. To download only claim files first:

```bash
python scripts/download_fever.py --data-dir data/raw --skip-wikipedia
```

Official dataset page: https://fever.ai/dataset/fever.html

## 3. Convert Wikipedia to sentence documents

```bash
python scripts/prepare_corpus.py \
  --wiki-dir data/raw/wiki-pages-extracted \
  --output-dir data/processed
```

This creates:

```text
data/processed/lucene_collection/corpus.jsonl
```

Each sentence is one document. Its ID is `WIKIPEDIA_PAGE__SENT__SENTENCE_ID`; its indexed text includes the article title and sentence. The raw JSON also stores the title and sentence separately for the neural models.

Do not use `--max-pages` for the real run; that option is only for a quick format/index smoke test.

## 4. Build the BM25 index

```bash
python scripts/build_index.py \
  --collection-dir data/processed/lucene_collection \
  --index-dir indexes/fever_sentences \
  --threads 8
```

This uses Pyserini's `JsonCollection` and stores raw documents so the candidate-generation script can recover title/text by document ID.

## 5. Generate the shared candidate pool and BM25 baseline

Start with 100 claims:

```bash
python scripts/generate_candidates.py \
  --claims data/raw/shared_task_dev.jsonl \
  --index-dir indexes/fever_sentences \
  --output-dir data/experiments/fever_pilot \
  --max-claims 100 \
  --bm25-hits 100 \
  --seed 42
```

Outputs:

```text
data/experiments/fever_pilot/
  claims.jsonl
  candidate_pool.jsonl
  candidate_docs.jsonl
  bm25_rankings.jsonl
  candidate_stats.json
```

Inspect `candidate_stats.json`. In particular, check `gold_doc_ids_missing_from_index` and the number of complete gold sets. If many gold sentence IDs are missing, stop and fix the corpus/title/sentence-ID mapping before running neural models.

## 6. Run DPR

```bash
python scripts/run_dense.py \
  --model dpr \
  --pool data/experiments/fever_pilot/candidate_pool.jsonl \
  --candidate-docs data/experiments/fever_pilot/candidate_docs.jsonl \
  --output-dir data/experiments/fever_pilot \
  --batch-size 32 \
  --device auto
```

The script uses these pretrained encoders:

- `sentence-transformers/facebook-dpr-question_encoder-single-nq-base`
- `sentence-transformers/facebook-dpr-ctx_encoder-single-nq-base`

DPR uses dot-product similarity, not cosine similarity. The passage input is `title [SEP] sentence`.

## 7. Run ReasonIR

```bash
python scripts/run_dense.py \
  --model reasonir \
  --pool data/experiments/fever_pilot/candidate_pool.jsonl \
  --candidate-docs data/experiments/fever_pilot/candidate_docs.jsonl \
  --output-dir data/experiments/fever_pilot \
  --batch-size 1 \
  --device cuda
```

The model is `reasonir/ReasonIR-8B`. The script uses the official Sentence Transformers loading pattern with `trust_remote_code=True` and `torch_dtype="auto"`, and it scores with dot products. ReasonIR is an 8B-parameter model; the checkpoint is approximately 15 GB and is distributed under a non-commercial license. A GPU with substantial VRAM is strongly recommended. Test on the 100-claim pilot before scaling up.

If the GPU runs out of memory, reduce the batch size to 1 and try a shorter `--max-seq-length` (e.g. 192). If model loading still fails, use a university GPU or cloud GPU. Do not silently switch to a different checkpoint and call it the same baseline.

## 8. Evaluate retrieval

Once the BM25, DPR, and ReasonIR rankings exist:

```bash
python scripts/evaluate.py \
  --pool data/experiments/fever_pilot/candidate_pool.jsonl \
  --bm25 data/experiments/fever_pilot/bm25_rankings.jsonl \
  --dpr data/experiments/fever_pilot/dpr/rankings.jsonl \
  --reasonir data/experiments/fever_pilot/reasonir/rankings.jsonl \
  --output-dir data/experiments/fever_pilot/evaluation
```

Outputs:

- `retrieval_metrics.json`
- `retrieval_metrics.csv`

The main report table should include Recall@1, Recall@5, Recall@10, MRR@100, and EvidenceSetHit@5/10. Keep the claim counts/exclusion counts alongside the metrics.

## 9. Scale up after the pilot

If the 100-claim run works and the model/runtime budget allows it, regenerate a larger deterministic sample:

```bash
python scripts/generate_candidates.py \
  --claims data/raw/shared_task_dev.jsonl \
  --index-dir indexes/fever_sentences \
  --output-dir data/experiments/fever_dev_1000 \
  --max-claims 1000 \
  --bm25-hits 100 \
  --seed 42
```

Then rerun the DPR and ReasonIR commands with the new `candidate_pool.jsonl`, `candidate_docs.jsonl`, and output directory. The full labelled dev set can be selected with `--max-claims 0`.

**Important:** Each output directory represents one fixed sampled experiment. Do not reuse embeddings or candidate outputs across different candidate pools. If you change the sample, candidate-generation depth, corpus, text preprocessing, or model max sequence length, create a fresh output directory or delete the old embedding cache.

## 10. Reproducibility details to record

For the milestone/final report, save:

- Python, Pyserini, PyTorch, Transformers, and Sentence Transformers versions;
- Java version;
- exact FEVER files and Wikipedia dump version;
- number of claims selected and random seed;
- number of sentence documents in the index;
- BM25 `k1`, `b`, and candidate depth;
- exact model checkpoint IDs;
- device/GPU type and VRAM;
- embedding batch size and max sequence length;
- wall-clock encoding and ranking time;
- number of gold evidence sets that could/could not be mapped to the indexed corpus.

## References / implementation docs

- FEVER data and JSONL format: https://fever.ai/dataset/fever.html
- Pyserini custom collection indexing: https://github.com/castorini/pyserini/blob/master/docs/usage-index.md
- DPR Sentence Transformers usage: https://github.com/huggingface/sentence-transformers/blob/main/docs/pretrained-models/dpr.md
- ReasonIR model card: https://huggingface.co/reasonir/ReasonIR-8B
