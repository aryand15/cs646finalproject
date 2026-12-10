#!/bin/bash
# GPU job: score the shared 1,000-claim dev subset with the base NLI checkpoint and the fine-tuned reranker, evaluate both.
#SBATCH --job-name=cs646_score_dev
#SBATCH --partition=gpu-highvram
#SBATCH --qos=short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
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
time python final_project/score_nli.py $DEV_SUBSET/candidates.jsonl $OUT/dev_nli_base_scores.jsonl
time python final_project/score_nli.py $DEV_SUBSET/candidates.jsonl $OUT/dev_reranker_scores.jsonl $OUT/model/final
echo "== BM25";              python final_project/evaluate.py $DEV_SUBSET/candidates.jsonl $DEV_SUBSET/bm25_scores.jsonl | tee $OUT/dev_bm25_metrics.tsv
echo "== NLI base";          python final_project/evaluate.py $DEV_SUBSET/candidates.jsonl $OUT/dev_nli_base_scores.jsonl | tee $OUT/dev_nli_base_metrics.tsv
echo "== evidential reranker"; python final_project/evaluate.py $DEV_SUBSET/candidates.jsonl $OUT/dev_reranker_scores.jsonl | tee $OUT/dev_reranker_metrics.tsv
date
