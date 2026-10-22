#!/bin/bash
# CPU 域孪生调试一键运行（本机实测可行路径之一，详见
#   /home/wzh/go/cannjudge/eigh/docs/调研-AscendC工程范式.md §3.2 / §3.10）
set -e
source /home/wzh/go/ascend/cann/set_env.sh
cd "$(dirname "$0")/.."
cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201
cmake --build build -j
./build/eigh_cpu_twin
