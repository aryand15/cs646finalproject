#!/bin/bash
# CPU job: full-dev candidates (all 19,998 claims, prepare_subset.py with N=0 = no sampling), then checks.
#SBATCH --job-name=cs646_full_dev_cands
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
SM="$WORK/dev_data/seungmin/CS646 Project"
mkdir -p $WORK/full_dev
[ ! -e $WORK/full_dev/candidates.jsonl ] || { echo "full_dev/candidates.jsonl exists, not overwriting"; exit 1; }
time python final_project/prepare_subset.py "$SM" $WORK/full_dev 0
python /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/check_full_dev.py $WORK/full_dev "$SM"
ls -l $WORK/full_dev
date
