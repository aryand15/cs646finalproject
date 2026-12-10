#!/bin/bash
# CPU job: mine reranker training pairs (20k claims) and validation pairs (1.5k claims).
#SBATCH --job-name=cs646_mine_pairs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
mkdir -p $OUT
time python $R/mine_training_data.py pairs $WORK/raw/train.jsonl $R/splits/reranker_train_ids.txt $INDEX $OUT/train_pairs.jsonl --threads 8
time python $R/mine_training_data.py pairs $WORK/raw/train.jsonl $R/splits/reranker_val_ids.txt   $INDEX $OUT/val_pairs.jsonl   --threads 8
wc -l $OUT/train_pairs.jsonl $OUT/val_pairs.jsonl
date
