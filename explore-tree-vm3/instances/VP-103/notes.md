# VP-103 · W13-V161-templateB 复核笔记

**怎么测的**
1. `diff -ru submit/code work/W13-V161-templateB/code`（只读）：1 个文件 1 个 hunk；hunk 内既有声明的 `template<uint32_t B> SolveOneT` + 5 处实例化调用，也有 W13 探针族公共脚手架（`blk != 0` return、删 P1/P9 PRINTF）。
2. 用现成变体脚本 `local/cpu_sim/_tmp_build_W13-V161-templateB.sh`（KERNEL_SRC 已指向变体）跑 `--build-only`，再跑 `--m=32 --n=16 --k=4 --batch=4 --cores=4`、`--batch=3`、`--batch=5`。
3. J4 双路：静态逐 buffer 算上界（带行号，见 evidence/j4_bounds.md）+ CANN npuchk 运行期对照（变体 vs submit/code，batch=1 cores=1，计数完全一致，且无 RANGE/OUT_OF_BOUND 关键字）。
4. J5 对照：额外 `diff -u work/W13-V43-unroll4 work/W13-V161-templateB`，确认两者脚手架同源，唯一实质差异是字面量实参 vs 模板实例化。

**坑 / 发现**
- `diff -ru` 与 `diff -u` 命中差异时返回码恒为 1，不等于失败，别被 rc 骗。
- batch=5 实测 `bad_sol=64`、`bad_res=4`：正好等于未写 batch 4 的 n*k / k ⇒ 部分写可精确定量；根因是 L97 `if (mBatch > 4u) SolveOneT<3u>` 把 b=3 再算一遍，batch≥4 永不写（V43 保留 `for(b=4;b<mBatch;++b)` 兜底，故这是 V161 的收窄缺陷，平台 batch∈{3,4} 不触发）。
- 变体与 V43 都把 4 个 batch 串行压到 core0（`blk != 0` 直接 return），真机 pr 天然劣于 submit/code 基线，比较 V161↔V43 才干净。
- npuchk 单核 log ~21MB（4 batch 串行时），跑完默认删除，看证据须 `KEEP_NPUCHK=1`。
- shell 工具对 `VAR=...; ...` 复合赋值与 for 循环有审计拦截，改用单条命令/专用 grep 工具。

**复现命令**
```
cd /home/wzh/go/cannjudge/lstsq
diff -ru submit/code work/W13-V161-templateB/code | tee evidence/j1_diff.txt
cd local/cpu_sim
VM3_VP=VP-103 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-103-cpusim bash _tmp_build_W13-V161-templateB.sh --build-only
VM3_VP=VP-103 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-103-cpusim bash _tmp_build_W13-V161-templateB.sh --m=32 --n=16 --k=4 --batch=4 --cores=4
VM3_VP=VP-103 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-103-cpusim bash _tmp_build_W13-V161-templateB.sh --m=32 --n=16 --k=4 --batch=5 --cores=4   # 预期 bad_sol=64 bad_res=4
LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-103-baseline KEEP_NPUCHK=1 bash build_and_run_lstsq.sh --m=32 --n=16 --k=4 --batch=1 --cores=1
```
