#!/usr/bin/env bash
# Usage:
#   ./run_all.sh final      download the final models from Google Drive and write the final submission
#   ./run_all.sh download   download all trained models and reproduce every reported result
#   ./run_all.sh            train every model from scratch and reproduce every reported result
#   RERANK_BATCH=128 ./run_all.sh ...   smaller reranking batches for GPUs with less than 24 GB
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODE=${1:-train}
case "$MODE" in
  train|download|final) ;;
  *) echo "usage: ./run_all.sh [final|download|train]" >&2; exit 1 ;;
esac
STUDENT_ID=${STUDENT_ID:-2021170827}
RERANK_BATCH=${RERANK_BATCH:-256}

declare -A DRIVE_IDS=(
  [contriever-ltr-tuned]=1bUMQ7atlr89ri-Bb8e_mZ-uiJiHt6JrE
  [rankt5-large-ltr2-fid]=1FiwboPQsj8FRF-5bWN174W8ed4gUbIW1
  [contriever-ltr-all]=1ESNyASLPWmm7RZ_sV0xGmvf4F_cDTOVT
  [rankt5-large-ltr2-fid-all]=1Z22bxmiSc5oUbjGNX-isxGH2vu2xQvZ1
)

download() {
  local name=$1
  [ -f "models/$name/config.json" ] && return
  mkdir -p models
  gdown "https://drive.google.com/uc?id=${DRIVE_IDS[$name]}" -O "models/$name.tar"
  tar -xf "models/$name.tar" -C models
  rm "models/$name.tar"
}

python -m scripts.make_split

if [ "$MODE" != final ]; then
  # Required baselines
  python -m scripts.run_dummy
  python -m scripts.run_bm25 --name bm25
  python -m scripts.run_dense --model facebook/contriever-msmarco --name dense_zeroshot --similarity dot

  # Development pipeline: train on the 18k train split, select settings on the 2k val split
  if [ "$MODE" = download ]; then
    download contriever-ltr-tuned
    download rankt5-large-ltr2-fid
  else
    python -m scripts.train_ltr --out models/contriever-ltr-tuned
  fi
  python -m scripts.run_dense --model models/contriever-ltr-tuned --name dense_ltr_tuned --similarity cos
  if [ "$MODE" = train ]; then
    python -m scripts.mine_negatives --model models/contriever-ltr-tuned --depth 200 --out contriever-ltr-tuned
    python -m scripts.train_ce --negatives contriever-ltr-tuned --out models/rankt5-large-ltr2-fid
  fi
  python -m scripts.run_rerank --model models/rankt5-large-ltr2-fid --first-stage dense_ltr_tuned \
    --name rankt5_large_ltr2_fid --val-only --batch-size "$RERANK_BATCH"
fi

# Final pipeline: same recipe retrained on all 20k labelled queries, val-selected depth 100 and weight 0.1
if [ "$MODE" = train ]; then
  python -m scripts.train_ltr --full --out models/contriever-ltr-all
else
  download contriever-ltr-all
  download rankt5-large-ltr2-fid-all
fi
python -m scripts.run_dense --model models/contriever-ltr-all --name dense_ltr_all --similarity cos
if [ "$MODE" = train ]; then
  python -m scripts.mine_negatives --model models/contriever-ltr-all --full --depth 200 --out contriever-ltr-all
  python -m scripts.train_ce --full --negatives contriever-ltr-all --out models/rankt5-large-ltr2-fid-all
fi
python -m scripts.run_rerank --model models/rankt5-large-ltr2-fid-all --first-stage dense_ltr_all \
  --name rankt5_large_ltr2_fid_all --depth 100 --test-only-weight 0.1 --batch-size "$RERANK_BATCH"

cp outputs/submissions/rankt5_large_ltr2_fid_all.csv "outputs/submissions/${STUDENT_ID}_final.csv"
echo "final submission: outputs/submissions/${STUDENT_ID}_final.csv"
