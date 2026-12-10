#!/bin/bash
# CPU job: build aryan_files.zip (dev_1k scores + head-pool DPR/NLI-base scores + README.txt), unzip a copy and verify.
#SBATCH --job-name=cs646_zip_aryan
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
cd "$REPO"; git log --oneline -1
R=final_project/reranker
OUT=$WORK/reranker
cd "$WORK"
[ ! -e aryan_files.zip ] || { echo "aryan_files.zip exists, not overwriting"; exit 1; }
ST=$WORK/aryan_stage; [ ! -e $ST ] || { echo "$ST exists, not overwriting"; exit 1; }
mkdir -p $ST/dev_1k $ST/head_pool
cp $OUT/dev_reranker_scores.jsonl $OUT/dev_dpr_scores.jsonl $OUT/dev_nli_base_scores.jsonl $ST/dev_1k/
cp $DEV_SUBSET/bm25_scores.jsonl $DEV_SUBSET/reasonir_scores.jsonl $DEV_SUBSET/candidates.jsonl $ST/dev_1k/
cp $WORK/head_pool/dpr_scores.jsonl $WORK/head_pool/nli_base_scores.jsonl $ST/head_pool/
cp /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/aryan_README.txt $ST/README.txt
(cd $ST && time zip -r $WORK/aryan_files.zip README.txt dev_1k head_pool)
unzip -l aryan_files.zip
CHK=$WORK/zip_check/aryan; mkdir -p $CHK; unzip -q -n aryan_files.zip -d $CHK
python - "$ST" "$CHK" <<'PY'
import hashlib, json, os, sys
st, chk = sys.argv[1:3]
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
for root, _, files in sorted(os.walk(st)):
    for f in sorted(files):
        rel = os.path.relpath(os.path.join(root, f), st)
        same = md5(os.path.join(st, rel)) == md5(os.path.join(chk, rel))
        if f.endswith(".jsonl"):
            ids, n = set(), 0
            for l in open(os.path.join(chk, rel)):
                n += 1; ids.add(json.loads(l)["claim_id"])
            print(f"{rel}: md5 identical {same}, {n} rows, {len(ids)} claims")
        else:
            print(f"{rel}: md5 identical {same}")
PY
ls -l $WORK/aryan_files.zip; du -h $WORK/aryan_files.zip
date
