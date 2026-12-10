#!/bin/bash
# GPU smoke test: mine 200 train + 60 val claims, 20 training steps, score 20 dev claims (base and smoke model), evaluate.
#SBATCH --job-name=cs646_smoke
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
SM=$WORK/smoke; mkdir -p $SM
head -200 $R/splits/reranker_train_ids.txt > $SM/train_ids.txt
head -60  $R/splits/reranker_val_ids.txt   > $SM/val_ids.txt
head -20  $DEV_SUBSET/candidates.jsonl     > $SM/dev20_candidates.jsonl
time python $R/mine_training_data.py pairs $WORK/raw/train.jsonl $SM/train_ids.txt $INDEX $SM/train_pairs.jsonl --threads 8
time python $R/mine_training_data.py pairs $WORK/raw/train.jsonl $SM/val_ids.txt   $INDEX $SM/val_pairs.jsonl   --threads 8
rm -rf $SM/model
time python $R/train_reranker.py $SM/train_pairs.jsonl $SM/val_pairs.jsonl $SM/model --max-steps 20
python -c "import json; print(json.load(open('$SM/model/final/config.json'))['id2label'])"
time python final_project/score_nli.py $SM/dev20_candidates.jsonl $SM/dev20_base_scores.jsonl
time python final_project/score_nli.py $SM/dev20_candidates.jsonl $SM/dev20_smoke_scores.jsonl $SM/model/final
echo "== BM25 (20 claims)";        python final_project/evaluate.py $SM/dev20_candidates.jsonl $DEV_SUBSET/bm25_scores.jsonl
echo "== base NLI (20 claims)";    python final_project/evaluate.py $SM/dev20_candidates.jsonl $SM/dev20_base_scores.jsonl
echo "== smoke model (20 claims)"; python final_project/evaluate.py $SM/dev20_candidates.jsonl $SM/dev20_smoke_scores.jsonl
date
