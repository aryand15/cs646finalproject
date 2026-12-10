#!/bin/bash
# GPU job: pretrained DPR (milestone settings) over the same 1,000-claim dev subset, then evaluate. Runs after 05.
#SBATCH --job-name=cs646_dpr_dev
#SBATCH --partition=gpu-highvram
#SBATCH --qos=short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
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
mkdir -p $OUT
time python final_project/run_dpr.py $DEV_SUBSET/candidates.jsonl $OUT/dev_dpr_scores.jsonl
echo "== DPR"; python final_project/evaluate.py $DEV_SUBSET/candidates.jsonl $OUT/dev_dpr_scores.jsonl | tee $OUT/dev_dpr_metrics.tsv
date
