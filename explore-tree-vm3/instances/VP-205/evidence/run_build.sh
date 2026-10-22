#!/usr/bin/env bash
# VP-205 build of variant W17-V78-reorth (J2)
set -uo pipefail
cd /home/wzh/go/verimode3
bash tools/build_variant.sh \
  /home/wzh/go/cannjudge/lstsq/work/W17-V78-reorth/code VP-205 --build-only \
  > instances/VP-205/evidence/build.log 2>&1
rc=$?
echo "build_rc=$rc"
exit $rc
