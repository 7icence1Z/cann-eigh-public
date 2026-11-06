# w602c-v8c — Sturm 块 `PV = DB - LM` 整块铺行（repeat 形式 + `src1RepStride = 0` 广播）

**作者当场写的意图段（不可事后补）**

* **底座**：`work\w602\v8`（md5 `36b14dfa09c82b582be14eb1a4b31af0`，360 043 B）——v8 = v3 + `M1DSmallSturm`
  UB 路径（n ≤ 16 走 Sturm 多分节，n > 16 原样走 `M1DSmallQL`）。
* **改了什么（只有两处，都在 `M1DSmallSturm`）**：
  1. 首轮（65 桶定位之后）：`Sub(PV[0], DB[0], LM)` + 循环里每行 `Sub(PV[i], DB[i], LM)`
     → 一条 repeat 形式 `Sub(Sm[PV], Sm[DB], Sm[LM], c64, (uint8_t)n, BinaryRepeatParams(1,1,1,8,8,0))`；
  2. `kSturmRegRound` 轮循环里同一段，同样处理。
  循环里的三参递推（`Div` 求 `WD`、`Sub(PV[i] -= WD)`）**一个字都没动**。
* **为什么**：`PV[i] = DB[i] - LM` 只依赖循环不变量 `DB` 行与本轮 64-lane 探针行 `LM`，与递推无关，
  却被夹在 `Div(i)` 与 `Sub(i)` 之间串行发射。用高维切分形式一次铺满 n 行可把每轮的串行语句数
  从 `3n−2` 压到 `2n−1`。`src1RepStride = 0` 表示每次 repeat 重复读同一块 `LM`（广播），
  这正是厂商 ops-blas antiquant 在 `Add/Mul` 上的既有用法。
* **预期效果**：n=15 语句 1575→1435（−140）、n=16 1654→1504（−150）；n ≥ 50 一位不变。
  按 AGENTS §0d 的 17.7 ns/语句外推：n=15 约 −2.5 µs、n=16 约 −2.7 µs（v8 真机 68.0 / 70.2 µs）。
* **数值预期**：**逐位不变**。算式仍是 `fl(fl(DB[i]-LM) - WD[i])`，操作数顺序与舍入次数未变。

## 已知风险（必须随包携带）

1. `src1RepStride = 0` 的一手依据来自厂商 `Add/Mul`（同一 impl、同一组 stride 形参、无 clamp），
   `Sub` 无直接厂商 0-stride 用例 ⇒ **须一次真机冒烟判决**。判据：n=15/16 的 lam_err 仍为
   2.11e-07 / 4.31e-07、12/12 PASS。
2. Level-0 这一支只做 `SetMask<T>(mask)`，不像 Level-2 那样结尾复位 (`set_mask_norm();
   set_vector_mask(-1,-1)`)。本包其余调用全是 Level-2（各自设/复位 mask），泄漏被包住；
   后续若在两条 Level-0 之间插入 `isSetMask=false` 调用，会吃到「连续模式 mask=64」的残留状态。
3. 只跑过 hostsim（替身按文档语义逐元素实现），**真机耗时未测**。

## 本地证据（v8 对拍）

* `suite_cmp.py` v8 vs v8c：**12/12 BITWISE-SAME**；
* `_cmp8c.py` n=1..16 × mode 0/1/2 × seed 12345,7 × uplo 0/1：**192/192 BITWISE-SAME**；
* `run.py --suite`：**12/12 PASS**，n=15 `2.11e-07 / 3.16e-06 / 4.70e-07`，n=16 `4.31e-07 / 1.24e-06 / 4.02e-07`；
* 完整报告：`work\w602\V8C_REPORT.md`。

<!-- VREC:AUTO -->
<!-- 本段由 work\w480\note.py 维护；手写正文永远在段外 -->
- 内核 md5：`c4898fa515688e097d4e3550f1e72658`（360 477 B，7 566 行；底座 v8 = 7 562 行）
- `linalg_eigh_tiling.h`：`9114b0bea7881c9523a63aa50cf70d43`
- `tiling_key_linalg_eigh.h`：`20c1527ba2d1d260b55b8bb4d03c085d`
- 与底座 v8 的差异：+434 B、+4 行，全部是注释；代码差异 = 2 处锚（`p1-firstpass`、`p2-roundloop`），
  `mk8c.py` 断言反向回环可逐字节回到 v8。
- **提交记录：暂无**（本机无真机、无网络，未向判题 API 提交）⇒ 无 `RESULT.md`
  （该文件只能由 `work\w480\recorder.py` 从判题 API 生成，不得手写）。
