#!/usr/bin/env bash
set -eu
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared src/linear.cpp -o src/lut.so
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared src/lookup4.cpp -o src/lookup4.so
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared src/encode4.cpp -o src/encode4.so
