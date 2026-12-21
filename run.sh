#!/usr/bin/env bash
# Run in a clean checkout. The four weight shards are verified by get7.py.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p work/results/{primary,marginal}
bash build.sh
python -m unittest discover -s v6 -v
python base/v5/get7.py
python base/v5/data/prepara.py
OPENBLAS_NUM_THREADS=5 python -u v6/baseline.py
OPENBLAS_NUM_THREADS=7 OMP_NUM_THREADS=6 QTHREADS=6 python -u base/p7/grad/measure.py cal
python -u v6/rank.py
python -u v6/marginal.py
OPENBLAS_NUM_THREADS=5 python -u v6/pack.py --report work/results/primary
python -u v6/speed.py work/origami.oq6 --out work/results/primary --check-only
python -u v6/evaluate.py work/origami.oq6 --out work/results/primary
python -u v6/speed.py work/origami.oq6 --out work/results/primary

OPENBLAS_NUM_THREADS=5 python -u v6/pack.py --plan work/marginal --archive work/marginal.oq6 --report work/results/marginal
python -u v6/speed.py work/marginal.oq6 --out work/results/marginal --check-only
python -u v6/evaluate.py work/marginal.oq6 --label v6m --reference work/results/primary --out work/results/marginal
python -u v6/speed.py work/marginal.oq6 --out work/results/marginal
python v6/verify.py --results work/results --out work/check
