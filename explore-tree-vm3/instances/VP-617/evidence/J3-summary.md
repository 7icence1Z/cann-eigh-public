# J3 — 本地 CPU sim 在 n=200 的越界 / NaN 校验

## 1. 运行方式（可复现）

```bash
cd ~/go/cannjudge/eigh
OUT=/tmp/dstedc_sim_build_VP617 bash work/dstedc/sim/run.sh 200 1 0 5 \
  /home/wzh/go/verimode3/instances/VP-617/evidence/J3-sim-n200-seed5.txt
OUT=/tmp/dstedc_sim_build_VP617 SKIP_BUILD=1 bash work/dstedc/sim/run.sh 200 1 0 1 \
  /home/wzh/go/verimode3/instances/VP-617/evidence/J3-sim-n200-seed1.txt
# 对拍（numpy 在 /home/wzh/go/pylibs，系统 python3 无 numpy）
PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py \
  /home/wzh/go/verimode3/instances/VP-617/evidence/J3-sim-n200-seed5.txt
```

跑的是 `submit/code` 的 kernel = **N200OPT 本体**（md5 `936c99bc`，与 sid `6ad6c739…` 相同），
`ASCENDC_CPU_DEBUG=1`、`blkNum=1`（`sim_main.cpp:172` 的 `td.numBlocks = 1`）。编译日志见 `J3-sim-n200-seed5.runlog`（rc=0）。

## 2. 结果

| 用例 | pr_V | mism | 反号列 | λ_relmax | 判定 | 日志 |
|---|---|---|---|---|---|---|
| n=200 b=1 uplo=L seed=5 | **1.000000** | **0/40000** | 0/200 | 6.068e-08 | PASS | `J3-check-n200-seed5.log` |
| n=200 b=1 uplo=L seed=1 | **0.995075** | **197/40000** | 1/200 | 1.359e-07 | FAIL | `J3-check-n200-seed1.log` |

- **NaN / Inf**：两份 dump 均 `grep -ci 'nan\|inf'` = **0**（dump 各 80,201 行 = header + A 40,000 + w 200 + V 40,000）。
- seed=1 的 `pr_V=0.995075 / 197 失配 / 1 列反号` 与 Desktop CHANGELOG 记的 N200OPT 本地验收数值**逐位相同**
  （「200 seed1 pr_V=0.995075（197/40000，1 列反号）」）⇒ 复现一致，不是本轮引入。

## 3. sim 为什么不可能暴露 J2-C1 的 GM 越界（关键局限，已定位到源码）

`work/dstedc/sim/sim_main.cpp:216`：

```cpp
GM_ADDR wsGM = (GM_ADDR)AscendC::GmAlloc(64u * 1024u * 1024u);   // 固定 64 MB
```

- 真机：workspace = `num_cores_aiv(48) × perCore(2,587,648 B)` = 124.2 MB，每核切片 2.59 MB，
  C1 的越界（1.84 MB）会写进**相邻核的切片**（或越过总量）。
- CPU sim：workspace 是**固定 64 MB 单块**（且 `blkNum=1`），C1 越界的 1.84 MB 落在同一 64 MB 块的未用尾部
  ⇒ 静默、无副作用、数值不受影响。
- ⇒ 「sim n=200 seed=5 PASS」**不能**用来否证「真机越界崩溃」；反之，sim 也**无法**证明真机崩溃。
  两者对 C1 都是盲区，这是本判据的固有局限（已在结论卡中标注）。
- sim 的**有效**结论只有两条：(a) n=200 数值链在无越界副作用时可达到 pr_V=1.0（seed=5）；
  (b) seed=1 的 197 元素失配是既有的数值缺陷（1 列反号），与越界无关。

## 4. canary 实证：C1 越界在仿真里被直接观测到（本轮新增）

把 `sim_main.cpp:216` 的固定 64 MB 改为「**精确单核切片 + 3 MB canary**」，canary 预置 `0xA5`，跑完扫描：

```cpp
const size_t wsBytes  = 2 * (8n² + 16n + 256) * 4;   // = 2,587,648 B（与真机 perCore 相同）
const size_t canBytes = 3 * 1024 * 1024;              // 3 MB，> C1 的 1.84 MB 越界量
memset(wsBlock, 0xA5, wsBytes + canBytes); memset(wsBlock, 0, wsBytes);   // 只清零 ws
// 跑完后统计 wsBlock[wsBytes + i] != 0xA5 的字节数
```
脚本/源码：`evidence/sim_canary_main.cpp`（原文件副本 + canary 补丁），编译产物 `/tmp/dstedc_sim_build_VP617/app_canary`。

| 版本 | canary `dirty_bytes` | `first_dirty_off` | 数值 |
|---|---|---|---|
| **原版 N200OPT**（`ZBT = QB + n*n`） | **318,870 B** | **1,612,416 B** | pr_V=1.000000, mism 0/40000 |
| **修复版**（`ZBT = P + n*n`，槽单位） | **0 B** | −1（未命中） | pr_V=1.000000, mism 0/40000 |

**与 J2-C1 静态预测逐字节吻合**：预测越界写起点 = `2*ZBT` floats = `2 × 525,008 × 4 = 4,200,064 B`（相对 ws 起点），
减去 `wsBytes = 2,587,648` ⇒ 相对 canary 起点 **1,612,416 B** —— 与实测 `first_dirty_off` **完全相同**；
越界长度预测 `2n² × 4 = 320,000 B`，实测 318,870 B（差 1,130 B = 恰好写成 `0xA5` 的字节，可忽略）。

日志：`J3-canary-n200-seed5.log`（原版）、`J3-zbtfix-n200-seed5.log`（修复版）、
`J3-zbtfix-check-seed5.log`（修复后数值对拍）。修复 diff：`evidence/linalg_eigh_zbtfix.cpp`（仅 L3085 一行）。

## 5. 结论

1. **越界确证**（不是猜测）：N200OPT 在 `n > 128` 时于 workspace 精确切片之外写 318,870 B，起点与静态推导一致。
2. **修复方案已本地验证**：`ZBT = P + n * n`（槽单位）后 canary 0 命中、数值逐位不变（pr_V=1.0）。
3. **无 NaN/Inf**；seed=1 的 197 元素失配是既有数值缺陷（1 列反号），与越界无关、修复前后不变。
4. **仍不能解释 N200GM 的 12/12 Fail**（该变体无 ZBT 分支），时间墙假设对 N200GM 依然成立。
