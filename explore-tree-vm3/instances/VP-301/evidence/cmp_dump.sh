#!/usr/bin/env bash
# cmp_dump.sh <dirA> <dirB> [files...]
set -uo pipefail
A="$1"; B="$2"; shift 2
for f in "$@"; do
  if cmp -s "$A/$f" "$B/$f"; then
    echo "BITIDENTICAL $f"
  else
    echo "DIFF $f"
    cmp "$A/$f" "$B/$f"
  fi
done
md5sum "$A/sol.f32" "$B/sol.f32" "$A/res.f32" "$B/res.f32"
