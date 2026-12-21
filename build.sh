#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
(cd base/v5; bash build.sh)
for name in encode decode importance;do
    g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared "v6/$name.cpp" -o "v6/lib$name.so"
done
