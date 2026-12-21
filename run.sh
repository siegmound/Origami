#!/usr/bin/env bash
# Run in a clean checkout. The four weight shards are verified by get7.py.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p work/results
bash build.sh
python -m unittest discover -s v6 -v
python base/v5/get7.py
python base/v5/data/prepara.py
OPENBLAS_NUM_THREADS=5 python -u v6/baseline.py
OPENBLAS_NUM_THREADS=7 OMP_NUM_THREADS=6 QTHREADS=6 python -u base/p7/grad/measure.py cal
python -u v6/rank.py
OPENBLAS_NUM_THREADS=5 python -u v6/pack.py
python -u v6/speed.py work/origami.oq6 --out work/results --check-only
python -u v6/evaluate.py work/origami.oq6 --out work/results
python -u v6/speed.py work/origami.oq6 --out work/results
