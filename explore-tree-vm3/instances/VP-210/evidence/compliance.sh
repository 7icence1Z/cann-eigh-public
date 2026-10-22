#!/usr/bin/env bash
# VP-210 J5: W17 变体合规 grep（f32 / 无 double / solution 写回路径）
set -u
LSTSQ=/home/wzh/go/cannjudge/lstsq
SUB=$LSTSQ/submit/code
OUT=/home/wzh/go/verimode3/instances/VP-210/evidence/compliance_grep.txt
: > "$OUT"
say() { echo "$@" | tee -a "$OUT"; }

say "# VP-210 J5 compliance grep  $(date -Iseconds)"
say "# base submit/code/op_kernel/linalg_lstsq.cpp md5=$(md5sum "$SUB/op_kernel/linalg_lstsq.cpp" | cut -d' ' -f1)"
say ""

for V in W17-V73-colpivot W17-V74-iterrefine W17-V76-colscale W17-V77-backsub W17-V78-reorth W17-V79-probe-sideband; do
  D=$LSTSQ/work/$V/code
  F=$D/op_kernel/linalg_lstsq.cpp
  say "=== $V ==="
  if [ ! -f "$F" ]; then
    say "STATUS=NOT_CREATED ($D missing)"
    say ""
    continue
  fi
  say "cpp_md5=$(md5sum "$F" | cut -d' ' -f1)"
  say "files=$(find "$D" -type f | wc -l)  diff_vs_submit:"
  diff -rq "$SUB" "$D" 2>&1 | sed 's/^/  /' | tee -a "$OUT"
  say "-- grep -n '\\bdouble\\b' (expect empty) --"
  grep -n '\bdouble\b' "$F" | tee -a "$OUT" || true
  say "-- float type count: $(grep -c '\bfloat\b' "$F") --"
  say "-- solution write-back path (ubSol / mSolGm / mResGm) --"
  grep -n 'ubSol\.SetValue\|mSolGm\|mResGm' "$F" | tee -a "$OUT" || true
  say "-- diff hunks touching write-back identifiers (expect none or value-only) --"
  diff -u "$SUB/op_kernel/linalg_lstsq.cpp" "$F" | grep -E '^[+-].*(ubSol|mSolGm|mResGm|solution)' | tee -a "$OUT" || true
  say ""
done

say "=== base submit/code write-back path (reference) ==="
grep -n 'ubSol\.SetValue\|mSolGm\|mResGm' "$SUB/op_kernel/linalg_lstsq.cpp" | tee -a "$OUT"
