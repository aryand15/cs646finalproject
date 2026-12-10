#!/bin/bash
# GPU job: fine-tune with the defaults (1 epoch, batch 32, lr 2e-5, bf16 on A100).
# Resubmit as-is if it hits the time limit: train_reranker.py resumes from the last checkpoint (every 1,000 steps).
#SBATCH --job-name=cs646_train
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
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print(\"torch\", torch.__version__, \"cuda ok:\", torch.cuda.is_available(), torch.cuda.get_device_name(0))"
if [ -f $OUT/model/final/config.json ]; then echo "model/final already exists"; exit 0; fi
time python $R/train_reranker.py $OUT/train_pairs.jsonl $OUT/val_pairs.jsonl $OUT/model
cat $OUT/model/val_metrics.json
date
