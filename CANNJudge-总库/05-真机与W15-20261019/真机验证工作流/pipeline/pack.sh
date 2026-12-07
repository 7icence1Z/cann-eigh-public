#!/usr/bin/env bash
# W15 上机流水线 · 阶段 1：本地打包
# 用法：bash pack.sh <batch_tag> <variant_dir1> [variant_dir2 ...]
# 产物：/tmp/w15/<tag>/upload.tar.gz + job.json
set -euo pipefail
TAG="${1:?tag}"; shift
LSTSQ=/home/wzh/go/cannjudge/lstsq
OUT="/tmp/w15/$TAG"
rm -rf "$OUT"; mkdir -p "$OUT/pkg/code"

for v in "$@"; do
  name=$(basename "$(dirname "$v")")
  cp -r "$v" "$OUT/pkg/code/$name"
done

# 作业单（远端按序执行；全自动、无交互）
cat > "$OUT/pkg/remote_run.sh" <<'EOS'
#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
source /home/developer/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
mkdir -p "$ROOT/logs" "$ROOT/outputs"
{
  echo "=== ENV ==="
  date; uname -a; cat /home/developer/image-version.txt 2>/dev/null
  npu-smi info 2>&1 | head -40
  env | grep ASCEND | sed 's/=.*/=<set>/'
} > "$ROOT/logs/env.log" 2>&1

# A1 真编译门禁
for d in "$ROOT"/code/*/; do
  v=$(basename "$d")
  if [ "${W15_SIM:-0}" = "1" ]; then
    # 演练模式：用本地 CPU 仿真闸门替代真编译（仅验证流程，不代表真机结果）
    bash /tmp/vm3-lane/build_and_check.sh "$d" "w15sim-$v" > "$ROOT/logs/$v.build.log" 2>&1
    echo "[$v] build_rc=$? (SIM)" >> "$ROOT/logs/build.summary"
    continue
  fi
  cmake -S "$d" -B "$ROOT/build-$v" -DASCEND_COMPUTE_UNIT=ascend910b > "$ROOT/logs/$v.cmake.log" 2>&1
  echo "[$v] cmake_rc=$?" >> "$ROOT/logs/build.summary"
  cmake --build "$ROOT/build-$v" -j16 > "$ROOT/logs/$v.build.log" 2>&1
  echo "[$v] build_rc=$?" >> "$ROOT/logs/build.summary"
done

# B-group：打印探针 / 数值 harness（存在就执行）
for h in "$ROOT"/harness/*.sh; do
  [ -x "$h" ] || continue
  n=$(basename "$h" .sh)
  timeout 900 bash "$h" "$ROOT" > "$ROOT/logs/$n.log" 2>&1
  echo "[$n] rc=$?" >> "$ROOT/logs/harness.summary"
done

tar czf "$ROOT/../result.tar.gz" -C "$ROOT" logs outputs 2>/dev/null || true
echo "REMOTE_DONE rc=0"
EOS
chmod +x "$OUT/pkg/remote_run.sh"

tar czf "$OUT/upload.tar.gz" -C "$OUT/pkg" .
cat > "$OUT/job.json" <<JSON
{"tag":"$TAG","created":"$(date -Iseconds)","variants":[$(printf '"%s",' "$@" | sed 's/,$//')],"steps":["env","cmake","build","harness","collect"]}
JSON
echo "[pack] $OUT/upload.tar.gz $(stat -c%s "$OUT/upload.tar.gz")B"
echo "[pack] job: $OUT/job.json"
