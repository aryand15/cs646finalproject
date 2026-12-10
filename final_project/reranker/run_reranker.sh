#!/bin/bash
# Full evidential-reranker pipeline. Run from the repository root on a GPU node, e.g.
#   sbatch -p gpu --gres=gpu:1 --constraint=a100 -c 8 --mem=48G -t 6:00:00 final_project/reranker/run_reranker.sh
# Set these three paths first. INDEX is the shared sentence-level Lucene index
# (milestone/code/scripts/build_index.py); DEV_SUBSET holds candidates.jsonl from prepare_subset.py
# (the same 1,000 dev claims ReasonIR was run on).
set -euo pipefail
WORK=${WORK:-/scratch4/$USER/cs646}
INDEX=${INDEX:-$WORK/indexes/fever_sentences}
DEV_SUBSET=${DEV_SUBSET:-$WORK/subset}

R=final_project/reranker
OUT=$WORK/reranker
mkdir -p "$OUT" "$WORK/raw"
[ -f "$WORK/raw/train.jsonl" ] || curl -sSL -o "$WORK/raw/train.jsonl" https://fever.ai/download/fever/train.jsonl

# 1. Training pairs (20k claims) and validation pairs (1.5k held-out train claims).
[ -f "$OUT/train_pairs.jsonl" ] || python $R/mine_training_data.py pairs "$WORK/raw/train.jsonl" $R/splits/reranker_train_ids.txt "$INDEX" "$OUT/train_pairs.jsonl" --threads 8
[ -f "$OUT/val_pairs.jsonl" ]   || python $R/mine_training_data.py pairs "$WORK/raw/train.jsonl" $R/splits/reranker_val_ids.txt   "$INDEX" "$OUT/val_pairs.jsonl"   --threads 8

# 2. Fine-tune (bf16 on A100/H100; add --fp16 on a T4). Resumes from the last checkpoint if rerun.
[ -f "$OUT/model/final/config.json" ] || python $R/train_reranker.py "$OUT/train_pairs.jsonl" "$OUT/val_pairs.jsonl" "$OUT/model"

# 3. Dev results: NLI checkpoint without and with our fine-tuning, on the shared 1,000-claim subset.
python final_project/score_nli.py "$DEV_SUBSET/candidates.jsonl" "$OUT/dev_nli_base_scores.jsonl"
python final_project/score_nli.py "$DEV_SUBSET/candidates.jsonl" "$OUT/dev_reranker_scores.jsonl" "$OUT/model/final"
echo "== NLI checkpoint, no fine-tuning"
python final_project/evaluate.py "$DEV_SUBSET/candidates.jsonl" "$OUT/dev_nli_base_scores.jsonl" | tee "$OUT/dev_nli_base_metrics.tsv"
echo "== evidential reranker"
python final_project/evaluate.py "$DEV_SUBSET/candidates.jsonl" "$OUT/dev_reranker_scores.jsonl" | tee "$OUT/dev_reranker_metrics.tsv"

# 4. Sufficiency-head claims (never seen by the reranker): BM25 candidates + reranker scores.
[ -f "$WORK/head_pool/candidates.jsonl" ] || python $R/mine_training_data.py candidates "$WORK/raw/train.jsonl" $R/splits/head_pool_ids.txt "$INDEX" "$WORK/head_pool" --threads 8
python final_project/score_nli.py "$WORK/head_pool/candidates.jsonl" "$WORK/head_pool/reranker_scores.jsonl" "$OUT/model/final"
echo "done. checkpoint: $OUT/model/final"
