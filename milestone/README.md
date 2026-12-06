# CS646 Final Project Milestone

This folder contains the final project’s runnable FEVER baseline experiment and its saved pilot results. It replaces the former notebook workflow with a regular Python command-line runner.

## What it runs

The runner performs the full notebook workflow locally:

1. Downloads the FEVER development claims and Wikipedia dump.
2. Converts Wikipedia articles into sentence documents.
3. Builds a BM25 index and retrieves the top 100 candidates for a 100-claim sample.
4. Runs DPR over the shared candidate pool.
5. Evaluates BM25 and DPR, then filters DPR rankings to BM25’s top 100 and evaluates that fair comparison too.

The sample uses seed 42. DPR reranks BM25 candidates plus recoverable gold evidence, so this evaluates reranking on a shared pool rather than independent full-corpus BM25 and DPR retrieval.

## Requirements

- Python 3.12
- Java 21 (required by Pyserini/Lucene)
- Internet access to download FEVER and the pretrained DPR models
- Several tens of gigabytes of free disk space for the Wikipedia dump, extracted corpus, and index
- A CUDA GPU is recommended for DPR. CPU mode is supported but can take substantially longer.

## Setup and run

From the repository root, create and activate an environment, install Java 21 for your operating system, and install the Python dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r milestone/code/requirements.txt
```

Check that Java 21 is available:

```bash
java -version
```

Then run the complete experiment from the repository root:

```bash
python milestone/code/run_baseline_experiments.py \
  --project-dir milestone/code \
  --device auto
```

The runner downloads the data and saves generated files under `milestone/code/data/`, `milestone/code/indexes/`, and `milestone/code/data/experiments/fever_pilot/`. The saved pilot snapshot from the original run is in `milestone/results/fever_pilot/`.

`--device auto` uses CUDA when PyTorch detects it and otherwise uses CPU. To use a CUDA GPU explicitly, pass `--device cuda`. Use `--help` to see all options. To use already downloaded data, pass `--skip-download`. If you need to rebuild an existing corpus and index, pass `--overwrite`.

## Results

The saved run sampled 100 development claims with seed 42. Of these, 66 SUPPORTS/REFUTES claims were evaluable; all 116 recoverable gold evidence sets mapped to the corpus.

| Metric | BM25 | DPR |
|---|---:|---:|
| Recall@5 | 0.460 | 0.854 |
| Recall@10 | 0.573 | 0.957 |
| MRR@100 | 0.413 | 0.711 |
| EvidenceSetHit@5 | 0.439 | 0.833 |
| EvidenceSetHit@10 | 0.545 | 0.939 |

Generated result files are excluded from Git so the repository stays focused on the public experiment code. After a run, the full metrics are available at `milestone/code/data/experiments/fever_pilot/evaluation/retrieval_metrics.json`; the fair DPR metrics are in `evaluation_fair/retrieval_metrics.json` in that same experiment directory.

## Files

- `code/run_baseline_experiments.py` — one-command pipeline runner.
- `code/scripts/` — individual download, corpus preparation, indexing, retrieval, and evaluation commands.
- `code/requirements.txt` — Python dependencies.
- `code/README.md` — detailed notes on the individual pipeline stages and experiment methodology.
