#!/usr/bin/env bash
# Build outside the repository. No downloads or changes to the existing model tree.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$here/../.." && pwd -P)
python_bin=${FAIR_PYTHON:-python3}
if [[ ${1:-} != --test && ${1:-} != --help && -z ${FAIR_PYTHON:-} ]]; then
    root=${1:-}
    if [[ -x "$root/src/.venv/bin/python" ]]; then python_bin="$root/src/.venv/bin/python"; fi
fi
build=$(mktemp -d "${TMPDIR:-/tmp}/origami-diag01.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH="$build:$here:$repo/llm/fair7:$repo/tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE
unset PYTHONOPTIMIZE
"$python_bin" -c 'import numpy,sys; print(sys.executable,sys.version.split()[0],"NumPy",numpy.__version__,flush=True)'
cp "$repo/v6/"{decode,runtime6,evaluate,speed}.py "$build/"
if [[ ${1:-} == --help ]]; then "$python_bin" "$here/driver.py" --help; exit; fi
flags=(-O3 -march=native -std=c++17 -fopenmp -fPIC -shared)
g++ "${flags[@]}" "$repo/v6/decode.cpp" -o "$build/libdecode.so"
g++ "${flags[@]}" "$repo/base/v5/src/linear.cpp" -o "$build/lut.so"
g++ "${flags[@]}" "$repo/base/v5/src/lookup4.cpp" -o "$build/lookup4.so"
for tests in "$repo/llm/fair7" "$here"; do
python_args=(-u -m unittest discover -s "$tests" -p 'test_*.py' -v)
if ! "$python_bin" "${python_args[@]}" >"$build/tests.stdout"; then
    cat "$build/tests.stdout" >&2
    exit 1
fi
done
if [[ ${1:-} == --test ]]; then exit; fi
"$python_bin" -u "$here/driver.py" "$@"
