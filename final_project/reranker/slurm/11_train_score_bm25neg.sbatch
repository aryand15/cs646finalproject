#!/bin/bash
# GPU job (ablation): train with the same defaults on the BM25-only-negative pairs, then score and evaluate
# the 1,000-claim dev subset. Writes only to $ABL; the main model in $OUT is only read, never written.
#SBATCH --job-name=cs646_train_bm25neg
#SBATCH --partition=gpu-highvram
#SBATCH --qos=short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
ABL=$WORK/reranker_bm25neg
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ -f $ABL/model/final/config.json ] || time python $R/train_reranker.py $ABL/train_pairs.jsonl $ABL/val_pairs.jsonl $ABL/model
cat $ABL/model/val_metrics.json
time python final_project/score_nli.py $DEV_SUBSET/candidates.jsonl $ABL/dev_reranker_bm25neg_scores.jsonl $ABL/model/final
echo "== reranker, BM25 negatives only"
python final_project/evaluate.py $DEV_SUBSET/candidates.jsonl $ABL/dev_reranker_bm25neg_scores.jsonl | tee $ABL/dev_reranker_bm25neg_metrics.tsv
date
