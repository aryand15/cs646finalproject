#!/bin/bash
# GPU job: fine-tuned reranker scores for the head-pool candidates.
#SBATCH --job-name=cs646_score_head
#SBATCH --partition=gpu-highvram
#SBATCH --qos=short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print(\"torch\", torch.__version__, \"cuda ok:\", torch.cuda.is_available(), torch.cuda.get_device_name(0))"
time python final_project/score_nli.py $WORK/head_pool/candidates.jsonl $WORK/head_pool/reranker_scores.jsonl $OUT/model/final
wc -l $WORK/head_pool/reranker_scores.jsonl
echo "== head pool, BM25";     python final_project/evaluate.py $WORK/head_pool/candidates.jsonl $WORK/head_pool/bm25_scores.jsonl
echo "== head pool, reranker"; python final_project/evaluate.py $WORK/head_pool/candidates.jsonl $WORK/head_pool/reranker_scores.jsonl
date
