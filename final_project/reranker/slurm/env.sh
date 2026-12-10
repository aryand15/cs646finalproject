# Sourced by every job script. Paths, modules, venv, caches (never $HOME: it is 92% full).
export WORK=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/cs646
export REPO=/scratch4/workspace/rbhirud_umass_edu-RL_experiments/646_final/cs646finalproject
export INDEX=$WORK/indexes/fever_sentences
export DEV_SUBSET=$WORK/dev_data   # Roland's 1,000-claim subset + bm25_scores built from Seungmin's rankings
export PIP_CACHE_DIR=$WORK/cache/pip
export PIP_USER=0  # profile sets PIP_USER=1, which breaks venv installs
export HF_HOME=$WORK/cache/hf
unset TRANSFORMERS_CACHE HF_DATASETS_CACHE  # profile points these at /work; keep all caches in WORK
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache
# pyserini 2.0 builds an OpenAI client at import time and raises without a key. We never call
# OpenAI; this placeholder only lets 'import pyserini.search.lucene' succeed.
export OPENAI_API_KEY=${OPENAI_API_KEY:-unused-placeholder}
export TMPDIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
module load python/3.12.3 openjdk/21
export JAVA_HOME=$(dirname "$(dirname "$(readlink -f "$(which java)")")")
[ -d "$WORK/venv" ] && source "$WORK/venv/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
