#!/bin/bash
# CPU job: download the FEVER Wikipedia dump, write sentence documents, build the BM25 Lucene index.
# Uses the milestone scripts unchanged. Expect about 25.2M sentences from 5,416,536 pages.
#SBATCH --job-name=cs646_build_index
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.out
#SBATCH --error=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646/logs/%x-%j.err
set -euo pipefail
source /scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/jobs/env.sh
hostname; date; module list 2>&1; which python; python --version; java -version 2>&1 | head -1
cd "$REPO/milestone/code"
S=scripts
time python $S/download_fever.py --data-dir "$WORK/raw"
# The zip also contains macOS __MACOSX/._wiki-*.jsonl metadata files; read only the 109 real shards.
# --overwrite replaces the empty corpus.jsonl left by the first (failed) attempt, job 2973921.
time python $S/prepare_corpus.py --wiki-dir "$WORK/raw/wiki-pages-extracted/wiki-pages" --output-dir "$WORK/processed" --overwrite
cat "$WORK/processed/corpus_stats.json"
time python $S/build_index.py --collection-dir "$WORK/processed/lucene_collection" --index-dir "$INDEX" --threads "$SLURM_CPUS_PER_TASK"
python - <<'PY'
import os
from pyserini.search.lucene import LuceneSearcher
s = LuceneSearcher(os.environ["INDEX"])
print("index documents:", s.num_docs)
PY
date
