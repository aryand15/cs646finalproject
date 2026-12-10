#!/bin/bash
# CPU job (ablation): mine pairs with --neg-source bm25 (all 7 negatives of a verifiable claim from the
# BM25 top 100; NEI claims still 8 BM25 negatives). Same split and seed. Writes only to $ABL.
# Also re-mines the default (mixed) train pairs to a check file and confirms they are byte-identical to the
# main model's train_pairs.jsonl, so the flag did not change the default.
#SBATCH --job-name=cs646_mine_bm25neg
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
ABL=$WORK/reranker_bm25neg
mkdir -p $ABL
time python $R/mine_training_data.py pairs $WORK/raw/train.jsonl $R/splits/reranker_train_ids.txt $INDEX $ABL/train_pairs.jsonl --threads 8 --neg-source bm25
time python $R/mine_training_data.py pairs $WORK/raw/train.jsonl $R/splits/reranker_val_ids.txt   $INDEX $ABL/val_pairs.jsonl   --threads 8 --neg-source bm25
time python $R/mine_training_data.py pairs $WORK/raw/train.jsonl $R/splits/reranker_train_ids.txt $INDEX $ABL/default_recheck_train_pairs.jsonl --threads 8
cmp $ABL/default_recheck_train_pairs.jsonl $OUT/train_pairs.jsonl && echo "default mining unchanged: byte-identical to main train_pairs.jsonl"
wc -l $ABL/train_pairs.jsonl $ABL/val_pairs.jsonl
date
