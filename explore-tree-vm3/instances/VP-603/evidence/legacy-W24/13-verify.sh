#!/usr/bin/env bash
# VP-603 复核：编译 rc + bit 对比（生成 =0 差异的机器可判证据）
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null
L=/home/wzh/go/cannjudge/lstsq
bash /home/wzh/go/verimode3/tools/build_variant.sh $L/work/W24-V603-vecaxpy/code VP-603 --build-only >/tmp/vm3-VP-603-build.log 2>&1; echo "build_v603_rc=$?"
bash /home/wzh/go/verimode3/tools/build_variant.sh $L/work/W20-V228-colscale-lastslot/code VP-603-baseline --build-only >/tmp/vm3-VP-603-baseline-build.log 2>&1; echo "build_v228_rc=$?"
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null
(cd /tmp/vm3-VP-603-dump-v228 && VP_DUMP=/tmp/vm3-VP-603-v228.bin ./app_cpu --m=128 --n=64 --k=4 --batch=1 --cores=1 --retries=1 >/tmp/vm3-VP-603-r-v228.log 2>&1)
(cd /tmp/vm3-VP-603-dump-v603 && VP_DUMP=/tmp/vm3-VP-603-v603.bin ./app_cpu --m=128 --n=64 --k=4 --batch=1 --cores=1 --retries=1 >/tmp/vm3-VP-603-r-v603.log 2>&1)
for pair in "v228.bin v603.bin" "v228-b2.bin v603-b2.bin" "v228-s32.bin v603-s32.bin"; do
  set -- $pair
  if cmp -s /tmp/vm3-VP-603-$1 /tmp/vm3-VP-603-$2; then
    echo "cmp $1 vs $2 => IDENTICAL ($(stat -c%s /tmp/vm3-VP-603-$1) B) md5=$(md5sum /tmp/vm3-VP-603-$1 | cut -d' ' -f1)"
  else
    echo "cmp $1 vs $2 => DIFFER"
  fi
done
echo "--- 两侧 [result] 行（应与本次 bit 对比相容）"
grep -h "^\[result\]" /tmp/vm3-VP-603-r-v228.log /tmp/vm3-VP-603-r-v603.log
