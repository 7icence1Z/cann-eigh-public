# C-06 · 7 个 UB buffer 合并为 1 个大 TBuf + 手工切片

基准：`work/v13-mixguard/code`（v13-mixguard）
改动文件：`code/op_kernel/linalg_lstsq.cpp`（唯一文件，`diff -u` 统计 **+29 / -15** 行，共 62 行 patch）

## 改动摘要

1. 删除 7 个独立 `TBuf<TPosition::VECCALC>`：`tRow, tT, tCol, tC, tV, tX, tSol` 与对应 7 次 `InitBuffer`。
2. 改为 1 个 `TBuf<TPosition::VECCALC> tAll` + 1 次 `InitBuffer(tAll, totalBytes)`。
3. `AscendC::LocalTensor<float> ubAll = tAll.Get<float>();` 取基址，再用 `ubAll[off]`（`LocalTensor::operator[]`）
   手工切出 7 个视图。每段字节数与原分配逐段等价：`元素数 × 4 + 32B 尾巴`；四个 `mMp` 段共用同一尺寸。
   因为所有段长天然 32B 对齐，7 个起始偏移（float 计）**全部是 8 的倍数（8 float = 32B）**：
   ```
   offRow = 0                                // byte 0
   offT   = offRow + segRowB/4               // byte segRowB
   offCol = offT   + segTB/4                 // byte segRowB+segTB
   offC   = offCol + segColB/4               // +segColB
   offV   = offC   + segColB/4               // +segColB
   offX   = offV   + segColB/4               // +segColB
   offSol = offX   + segColB/4               // +segColB
   ```
   `totalBytes = segRowB + segTB + 4*segColB + segSolB`，**等于**原 7 段之和（≥ 判据要求，逐段 +32B 尾巴保留）。
4. 数值算法零改动：`tsum_add` / `alpha` 符号选择 / `beta = 2/vtv` / 回代方向 / residuals 逐列累加公式全部保持原样。
5. `PRINTF` 计数保持 **7**（判据要求 ≥7；删 PRINTF 会真机 Runtime Error）：`P0/P1/P2/P3/P4/P5/P9`。
6. 未走降级路线：`LocalTensor::operator[]` 切片写法一次编译通过（`ASCENDC_CPU_DEBUG=1` 下
   `LocalTensor<T>::operator[]` 有 dataLen 断言，本改动偏移均在 `totalBytes/4` 内），因此不需要
   "只合并 tRow/tT/tCol 三段"的最小版本。

## 两档结果（`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-06-lane/variant c06`）

| 档 | 参数 | 结果 |
|---|---|---|
| b4 | `--m=16 --n=8 --k=4 --batch=4 --cores=4` | `rc=0` `sol_worst_rel=2.119e-06 margin=0.019 bad_sol=0 res_worst_rel=2.408e-07 margin=0.001 bad_res=0 => PASS` |
| b3 | `--m=32 --n=16 --k=4 --batch=3 --cores=3` | `rc=0` `sol_worst_rel=2.086e-05 margin=0.050 bad_sol=0 res_worst_rel=1.718e-07 margin=0.001 bad_res=0 => PASS` |

合规：`compliance_check.py` 退出码 0，输出 `✓ 提交红线（规则1+规则2）0 违规，可提交。`
PRINTF 运行证据：b4 日志 28 行（4 batch × 7 条）、b3 日志 21 行（3 × 7），说明 batch>1 的第二次及后续进入确实执行到。

## 真机预期信号（验证假设的直接观测点）

- 假设：7 次独立 `InitBuffer`（每段 +32B 尾巴）的分配形态在 batch 循环第二次进入时导致 UB 地址/别名错误复用；
  单块分配改变该形态。
- 真机跑 `batch>=2`（如 `m=768 n=384 k=4 batch=4`）期望：**不再出现** `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035)`；
  `P1 solve b=k` / `P9 done b=k` 对每个 batch 完整成对出现；`solution` / `residuals` 与 CPU 参考一致。
- 若真机仍然 507035，或在 `b>=1` 的 `P2 TA ok` 处崩溃/数值发散 ⇒ **falsifies** 本假设（分配形态不是根因）。

## 复现

```bash
SRC=/home/wzh/go/cannjudge/lstsq; V=/tmp/vm3-C-06-lane/variant
rm -rf $V; mkdir -p $V; cp -r $SRC/work/v13-mixguard/code $V/code
# 按上表第 1-3 条改 op_kernel/linalg_lstsq.cpp，然后：
cd $SRC && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code
bash /tmp/vm3-lane/build_and_check.sh $V c06
```
