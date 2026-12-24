#!/usr/bin/env bash
# Optional acceleration of simulated state preparation on Linux.
# The shared library exports prepare() to train_born.py through ctypes.
set -eu
if [ "$#" -ne 1 ]; then
    echo "Usage: bash compile.sh OUTPUT_LIBRARY.so" >&2
    exit 2
fi
source_dir=$(cd "$(dirname "$0")" && pwd)
g++ -fPIC -shared -O3 -march=native -fopenmp "$source_dir/solver.cpp" -lmkl_rt -o "$1"
