#!/bin/bash
# CPU job: evaluate BM25, DPR (ours and Seungmin's unstripped-text run), base NLI and the reranker on full dev (evaluate.py + single/multi split).
#SBATCH --job-name=cs646_fulldev_eval
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
F=$WORK/full_dev
for m in bm25 dpr dpr_seungmin nli_base reranker; do
  echo "== $m"; python final_project/evaluate.py $F/candidates.jsonl $F/${m}_scores.jsonl | tee $F/full_dev_${m}_metrics.tsv
done
python final_project/reranker/eval_by_evidence_size.py $F/candidates.jsonl BM25=$F/bm25_scores.jsonl \
  DPR=$F/dpr_scores.jsonl "DPR, unstripped text (Seungmin's run)"=$F/dpr_seungmin_scores.jsonl "NLI base"=$F/nli_base_scores.jsonl \
  "Evidential reranker"=$F/reranker_scores.jsonl | tee $F/full_dev_by_evidence_size.tsv
date
