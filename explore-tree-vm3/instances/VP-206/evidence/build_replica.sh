#!/usr/bin/env bash
# VP-206: build the pure-local f32 replica (no numpy, no platform)
set -euo pipefail
D=/tmp/vm3-VP-206-dump
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -o "$D/replica" "$D/replica.cpp"
echo "OK -> $D/replica"
