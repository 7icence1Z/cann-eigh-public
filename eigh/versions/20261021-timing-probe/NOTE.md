# 20261021-timing-probe — eigh 大 n 路径分段计时探针

> **用途：只上 CANNLab，绝不上平台。** 本版含 2 处 `AscendC::PRINTF`，违反队规 5。
> 基线 `20261016-m2-dwfix-largen`（kernel md5 `7d09e488c881cd4b4f3c4f0ba86d7e21`，2911 行）。
> 本版 kernel md5 `3deaa9ccd0d7a630566fee4582d3d2ad`，2957 行，**+47 / −2 行**。

## 一、要回答的问题

n=200/256 单 case 约 33.7 s（avgT），整批报告时间 404 s。**这 33.7 s 花在哪？**
四段候选：三对角化 / 迭代求解（dstedc 链）/ 回溯+GM 搬运 / 批次循环开销。
没有这张分解表，任何优化都是盲改。

## 二、改了什么（只加计时，不动数值）

| # | 位置 | 改动 |
|:--|:--|:--|
| 1 | `M1DSolve2Gm` 签名 | 追加可选尾参 `uint64_t* tm = nullptr`（默认 nullptr ⇒ 不启用时零开销） |
| 2 | `M1DSolve2Gm` 内部 | 4 个 `GetSystemCycle()` 边界：三对角化 / dstedc / W 导出 / 回溯 |
| 3 | `Process()` 的 GM 分支 | 3 个边界：A 载入后 / 数值链后 / MGS 后；末尾汇总打印 |

**数值路径一行未动**（`M1DTridiag` / `M1DScaleAndDlaed0` / `M1DBacktransformGm` / `PostMGS…` 的调用与顺序完全不变）。
`GetSystemCycle()` 只读系统计数器，无副作用。

## 三、覆盖范围

只在 **n > 50 的 GM 分支**打点（`else` 分支，L2858+）。所以：

| n | 走哪条路 | 有无探针 |
|--:|:--|:--|
| 15 / 16 | `M1DSolve`（Householder+dsteqr，UB） | ❌ 无输出 |
| 50 | `M1DSolve2`（dstedc，UB） | ❌ 无输出 |
| **64 / 200 / 256** | `M1DSolve2Gm`（dstedc，GM） | ✅ **有输出** |

n=64 是有探针的**已通过** case（pr=1.0 量级），可当**探针自检基准**：
如果 n=64 的分段和也解释不了它的耗时，说明探针本身有问题。

## 四、输出格式

每核每批一行：

```
[EIGHTIME] n=256 b=0 blk=3 load=12345 tri=456789 dst=1123456 wout=78 btr=2345678 mgs=345678 store=234567 tot=4234567 gap=3
```

单位 **kcycle = cycle / 1000**（`int32_t`，原因：PRINTF 只可靠支持 `%d`；64 位 cycle 会溢出）。

| 字段 | 含义 |
|:--|:--|
| `load` | A 从 GM 载入 + 段布局 + int 段清零 |
| `tri` | `M1DTridiag`（Householder 三对角化） |
| `dst` | `M1DScaleAndDlaed0`（缩放 + dstedc 分治数值链） |
| `wout` | 特征值导出到 `W`（O(n)，应极小） |
| `btr` | `M1DBacktransformGm`（回溯，O(n³) GM 标量访问） |
| `mgs` | `PostMGSAndNormalizeColsGm`（段末重正交） |
| `store` | 写 `w` + **逐行**写 `V`（n 次 DMA + 2n 次同步对） |
| `tot` | 本批总耗时 |
| `gap` | `tot − 七段之和`，应 ≈ 0（非零说明有未覆盖区间或计时被优化掉） |

**自检不变式**：`load+tri+dst+wout+btr+mgs+store ≈ tot`（`gap` 小）。若 `gap` 很大，探针不可信。

## 五、判读规则（写死，防事后改口）

跑完后按此表决定下一步，**只看单段占比**：

| 单段占比 | 判读 | 下一步 |
|:--|:--|:--|
| 某段 ≥ 50% 且该段有 ≥2× 现实优化空间 | **有主攻点** | 针对该段开单变量实验 |
| 某段 30~50%，两段合计 ≥ 70% | 双主攻点 | 先做便宜的 30% 那段（探路） |
| 最大段 < 35% 且分散 | **无单段可贡献 2×** | 按预案**重新评估 eigh 是否继续投入** |
| `gap` > `tot` 的 10% | 探针失真 | 先修探针，不下结论 |

## 六、风险（未上机前必须知道）

1. **`GetSystemCycle()` 未经本工程验证**。它出现在 `kernel_operator_sys_var_intf.h` L56（本地调研记录 `api_reference.md` §2.28），`using namespace AscendC;` 后可直接调用。但**没有任何一次真机成功编译记录**。
   - 若编译失败：删掉 2 个 `const uint64_t` 行和汇总块即可回到基线，**不影响数值**。
2. **CPU 仿真给不了这个数**。`GetSystemCycle()` 在 tikicpulib 下不代表真机 cycle，必须真机。
3. **CANNLab 无 runner**（关键，见下）。
4. PRINTF 会增加墙钟时间，但**探针在测量窗口之外**，不影响段间差值。

## 七、关键前提：需要 runner，而它不存在

`cannlab-真机/W15-上机实况与交接.md` §四 原话：
> 「第一棒 = A1 真编译 + 打印探针，**不做数值 harness**」

且 `remote_run.sh` 当时**从未成功执行**（终端输入失效，`RC=127` 后全部失效）。

⇒ **本探针要产生输出，除了「编译通过」还需要一个「用 n=200/256 数据真正调用算子」的 runner。**
目前两种情况都没有落地过。所以本版是**就绪待跑**，不是**已验证可跑**。

替代路线见 `docs/W28-eigh耗时分解-实验计划-20261021.md`（平台消融法，无需 CANNLab）。
分析工具：`tools/analyze_timing.py --probe <log>`（仓库外，与 `static_check.py` 同目录）。

## 八、回滚

直接用 `../20261016-m2-dwfix-largen/`。
