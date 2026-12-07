#!/bin/bash
export PATH="$PATH:/home/wzh/go/bin"
set -a; . /home/wzh/go/verimode3/config/verimode3.env 2>/dev/null; set +a
echo "VM3_MODEL=$VM3_MODEL"
which reasonix || echo "NO_REASONIX"
timeout 60 reasonix run --model "$VM3_MODEL" --max-steps 4 -p "执行 shell 命令 echo SMOKE_OK 并原样报告输出" 2>&1 | tail -6
