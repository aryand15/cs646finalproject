#!/bin/bash
# CPU job: check full-dev score coverage (reranker, NLI base, our DPR) against candidates,
# then build full_dev_scores.zip (reranker + NLI base scores), unzip a copy and verify.
#SBATCH --job-name=cs646_zip_full_dev
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version
F=$WORK/full_dev
python - "$F" <<'PY'
import json, math, os, sys
fd = sys.argv[1]
cand = {}
for l in open(os.path.join(fd, "candidates.jsonl")):
    c = json.loads(l); cand[c["claim_id"]] = {d["doc_id"] for d in c["candidates"]}
print("candidates: claims", len(cand), "pairs", sum(map(len, cand.values())))
for name in ["reranker_scores.jsonl", "nli_base_scores.jsonl", "dpr_scores.jsonl"]:
    got, rows, bad = {}, 0, 0
    for l in open(os.path.join(fd, name)):
        r = json.loads(l); rows += 1
        got.setdefault(r["claim_id"], set()).add(r["doc_id"])
        bad += not math.isfinite(float(r["score"]))
    ok = set(got) == set(cand) and all(got[k] == cand[k] for k in cand)
    print(f"{name}: rows {rows}, claims {len(got)}, unique pairs {sum(map(len, got.values()))}, "
          f"every candidate scored exactly: {ok}, non-finite scores {bad}")
PY
cd "$WORK"
[ ! -e full_dev_scores.zip ] || { echo "full_dev_scores.zip exists, not overwriting"; exit 1; }
(cd $F && time zip $WORK/full_dev_scores.zip reranker_scores.jsonl nli_base_scores.jsonl)
unzip -l full_dev_scores.zip
CHK=$WORK/zip_check/full_dev; [ ! -e $CHK ] || { echo "$CHK exists, not overwriting"; exit 1; }
mkdir -p $CHK; unzip -q full_dev_scores.zip -d $CHK
for f in reranker_scores.jsonl nli_base_scores.jsonl; do
  a=$(md5sum < $F/$f); b=$(md5sum < $CHK/$f)
  echo "$f md5 identical: $([ "$a" = "$b" ] && echo yes || echo NO) claims: $(python -c "import json,sys;print(len({json.loads(l)['claim_id'] for l in open(sys.argv[1])}))" $CHK/$f)"
done
ls -l $WORK/full_dev_scores.zip; du -h $WORK/full_dev_scores.zip
date
