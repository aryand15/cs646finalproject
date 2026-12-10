#!/bin/bash
# CPU job: BM25 top-100 candidates for the 6,000 sufficiency-head claims (never seen by the reranker).
#SBATCH --job-name=cs646_head_cands
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
time python $R/mine_training_data.py candidates $WORK/raw/train.jsonl $R/splits/head_pool_ids.txt $INDEX $WORK/head_pool --threads 8
wc -l $WORK/head_pool/candidates.jsonl $WORK/head_pool/bm25_scores.jsonl
date
