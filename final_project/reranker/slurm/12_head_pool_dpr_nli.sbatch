#!/bin/bash
# GPU job: DPR (dev settings) and base NLI checkpoint scores for the 6,000 head-pool claims.
#SBATCH --job-name=cs646_head_dpr_nli
#SBATCH --time=02:00:00
#SBATCH --partition=gpu-highvram
#SBATCH --qos=short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
H=$WORK/head_pool
[ -e $H/dpr_scores.jsonl ] || time python final_project/run_dpr.py $H/candidates.jsonl $H/dpr_scores.jsonl
[ -e $H/nli_base_scores.jsonl ] || time python final_project/score_nli.py $H/candidates.jsonl $H/nli_base_scores.jsonl
wc -l $H/dpr_scores.jsonl $H/nli_base_scores.jsonl
echo "== head pool, DPR";      python final_project/evaluate.py $H/candidates.jsonl $H/dpr_scores.jsonl
echo "== head pool, NLI base"; python final_project/evaluate.py $H/candidates.jsonl $H/nli_base_scores.jsonl
date
