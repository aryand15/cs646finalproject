#!/bin/bash
# GPU job: score all 19,998 full-dev claims (2.0M candidates) with the fine-tuned evidential reranker. ~1h expected, well under 4h.
#SBATCH --job-name=cs646_fulldev_rerank
#SBATCH --partition=gpu-highvram
#SBATCH --qos=short
#SBATCH --gres=gpu:1
# Inference only (fp32), so A100, H100 or L40S give the same scores up to float rounding.
#SBATCH --constraint=a100|h100|l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ ! -e $WORK/full_dev/reranker_scores.jsonl ] || { echo "$WORK/full_dev/reranker_scores.jsonl exists, not overwriting"; exit 1; }
time python final_project/score_nli.py $WORK/full_dev/candidates.jsonl $WORK/full_dev/reranker_scores.jsonl $OUT/model/final
wc -l $WORK/full_dev/reranker_scores.jsonl
python final_project/evaluate.py $WORK/full_dev/candidates.jsonl $WORK/full_dev/reranker_scores.jsonl
date
