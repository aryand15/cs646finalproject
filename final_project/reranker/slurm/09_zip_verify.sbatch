#!/bin/bash
# CPU job: zip the checkpoint and head-pool files for Drive, unzip copies into $WORK/zip_check and verify them.
# Nothing is deleted; the originals are only read.
#SBATCH --job-name=cs646_zip_verify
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
ABL=$WORK/reranker_bm25neg
cd "$WORK"
[ ! -e reranker_checkpoint.zip ] && [ ! -e head_pool.zip ] || { echo "a zip already exists, not overwriting"; exit 1; }
time zip -r reranker_checkpoint.zip reranker/model/final
time zip -r head_pool.zip head_pool/candidates.jsonl head_pool/bm25_scores.jsonl head_pool/reranker_scores.jsonl
unzip -l reranker_checkpoint.zip; unzip -l head_pool.zip
CHK=$WORK/zip_check; mkdir -p $CHK
unzip -q -n reranker_checkpoint.zip -d $CHK
unzip -q -n head_pool.zip -d $CHK
cd "$REPO"
head -5 $DEV_SUBSET/candidates.jsonl > $CHK/dev5_candidates.jsonl
python final_project/score_nli.py $CHK/dev5_candidates.jsonl $CHK/dev5_original.jsonl $OUT/model/final
python final_project/score_nli.py $CHK/dev5_candidates.jsonl $CHK/dev5_unzipped.jsonl $CHK/reranker/model/final
python - "$CHK" "$OUT/model/final" <<'PY'
import hashlib, json, os, sys
chk, orig = sys.argv[1:3]
a = [json.loads(l) for l in open(f"{chk}/dev5_original.jsonl")]
b = [json.loads(l) for l in open(f"{chk}/dev5_unzipped.jsonl")]
print("checkpoint: scored rows", len(a), len(b), "| identical scores:", a == b,
      "| max abs diff:", max(abs(x["score"] - y["score"]) for x, y in zip(a, b)))
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
for f in sorted(os.listdir(orig)):
    print(f"  {f}: md5 identical {md5(os.path.join(orig, f)) == md5(os.path.join(chk, 'reranker/model/final', f))}")
for f in ("candidates.jsonl", "bm25_scores.jsonl", "reranker_scores.jsonl"):
    ids, n = set(), 0
    for l in open(f"{chk}/head_pool/{f}"):
        n += 1; ids.add(json.loads(l)["claim_id"])
    print(f"head_pool/{f}: {n} rows, {len(ids)} claims")
PY
ls -l "$WORK/reranker_checkpoint.zip" "$WORK/head_pool.zip"; du -h "$WORK/reranker_checkpoint.zip" "$WORK/head_pool.zip"
date
