#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python -m scripts.make_split
python -m scripts.run_dummy
python -m scripts.run_bm25 --name bm25
python -m scripts.run_dense --model facebook/contriever-msmarco --name dense_zeroshot --similarity dot
python -m scripts.train_ltr --out models/contriever-ltr
python -m scripts.run_dense --model models/contriever-ltr --name dense_ltr --similarity cos
python -m scripts.run_hybrid --run-b dense_zeroshot --name hybrid_zeroshot
python -m scripts.run_hybrid --run-b dense_ltr --name hybrid_ltr
