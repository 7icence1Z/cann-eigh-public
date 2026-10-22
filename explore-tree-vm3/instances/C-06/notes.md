# C-06 notes

- 基线 `work/v13-mixguard/code`，只改 `op_kernel/linalg_lstsq.cpp`：7 个 `TBuf` + 7 次 `InitBuffer` → 1 个 `tAll` + 1 次 `InitBuffer`，再 `tAll.Get<float>()[off]` 手工切 7 个视图（+29/-15 行）。
- 切法按“逐段等价”设计：每段保留原来的 `+32B` 尾巴，段长天然 32B 对齐 ⇒ 7 个起始 float 偏移都是 8 的倍数（=32B）；`totalBytes` 恰等于原 7 段之和（b4 1120B / b3 2016B）。
- `LocalTensor::operator[]` 在 `ASCENDC_CPU_DEBUG=1` 下可用且有 dataLen 断言，一次编译通过，不需要“只合并 tRow/tT/tCol”的降级版。
- 坑：`build_and_check.sh` 用 `/tmp/vm3-build.lock` 全局串行（9 实例共享），本次排队后两档共 ~2-3 分钟；日志会写 `/tmp/vm3-lane/c06-b{4,3}.log`，已复制进 evidence。
- PRINTF 必须留：改动前后都是 7 条（P0/P1/P2/P3/P4/P5/P9）；运行日志 b4=28 行、b3=21 行，可反证每个 batch 都进入过 SolveOne。
- 判定边界：本 PASS 只覆盖“判据 1-4 全部满足 + 本地两档 PASS”；真机 `batch>=2` 是否仍报 507035 未在本实例验证（不得提交平台）。

复现：

```bash
SRC=/home/wzh/go/cannjudge/lstsq; V=/tmp/vm3-C-06-lane/variant
rm -rf $V; mkdir -p $V; cp -r $SRC/work/v13-mixguard/code $V/code
# 应用 evidence/diff.patch
cd $SRC && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code
bash /tmp/vm3-lane/build_and_check.sh $V c06
```
