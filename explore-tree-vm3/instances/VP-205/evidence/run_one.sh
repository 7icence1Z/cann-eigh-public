#!/usr/bin/env bash
# VP-205 单次仿真运行：run_one.sh <code-dir> <vp-label> <log> [sim args...]
set -uo pipefail
CODE="$1"; LABEL="$2"; LOG="$3"; shift 3
cd /home/wzh/go/verimode3
bash tools/build_variant.sh "$CODE" "$LABEL" "$@" > "$LOG" 2>&1
rc=$?
echo "sim_rc=$rc log=$LOG"
grep -E "^\[result\]|^\[summary\]" "$LOG" | tail -5
exit $rc
