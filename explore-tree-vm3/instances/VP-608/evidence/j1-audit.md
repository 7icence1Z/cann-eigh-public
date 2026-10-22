# J1 — N200GM / N200OPT 失败模式审计（量化）

## 0. 基线定位（任务书路径不存在，已纠正）
- 任务书给的 `variants/{N200GM,N200OPT}/` **不存在**（`work/m4-compute-apply-20261016/cannlab-kit/variants/` 只有 baseline/safe128/safe200/opt-*/stage-*）。
- 真实冻结快照（Desktop 总库）：
  - `/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/01-核心资产/eigh工程/versions/vN200gm-try1-20261020/{linalg_eigh_kernel.cpp,linalg_eigh_host.cpp}`（kernel md5 `6d21a1d3`）
  - `.../versions/vN200opt-20261020/{linalg_eigh_kernel.cpp,linalg_eigh_host.cpp}`（kernel md5 `936c99bc`）
- `submit/code` 当前是**混合态**：kernel = N200OPT（md5 `936c99bc`，与快照逐字节相同），host = 基线（`needGmWs = n>50 && n<=128`，md5 `1fb812a4`）。
  ⇒ 审计对象以冻结快照为准，不用 submit/code 混合态。

## 1. 真机 wall time 分解（Desktop CHANGELOG 2026-10-20 + 2026-10-17 记录）
| 变体 | 关键开关 | 平台 sid | 结果 | 整批 wall |
|---|---|---|---|---|
| safe128（基线） | n>128 return | `6ad30845193e507d8e4b9d80` | 6/12 Pass | **181 s** |
| N200GM | n≤200 走 GM dstedc（全标量） | `6ad6ba0f193e507d8e815615` | 12/12 Fail（缺 prof） | **165 s**（异常样本，见注） |
| N200GM2 | 同上 + blockDim 收缩（ws 93.5MB→1.86MB） | `6ad6bdb6193e507d8e832c5a` | 12/12 Fail（同一 prof 缺失） | **412 s** |
| N200OPT | n>128 分块 DMA + UB 常驻小段 + Q 移 GM | `6ad6c739193e507d8e87c6a1` | 12/12 Fail（缺 prof） | **453 s** |
| 回滚 | — | `6ad30b9a193e507d8e5097ed` / `6ad6c011193e507d8e8440c6` | 6/12 Pass | 181 / 278 s |

**分解（整批 wall 差 → per-case）**
- 412 − 181 = **231 s**，摊到 n=200 的两个 case（tc5/tc11）⇒ **~115 s/case**。
- 453 − 412 = **+41 s** 整批 ⇒ **+20.5 s/case** 是「把标量热点换成分块 DMA」的净代价（N200OPT 比 N200GM 更慢 18%）。
- ⇒ 两个 n=200 case 合计占整批 331~453 s 的 ~50–60%，任一个都远超 ~180 s 评测容器墙。
- 注：N200GM 首发的 165 s 与 N200GM2 的 412 s 是同一份 kernel、仅 workspace/blockDim 不同；165 s 那次评测在缺 prof 后提前终止，不可作 per-case 分解用，故以 412 s 为准。

## 2. 静态 DMA 计数（`evidence/count_dma.py`，正则定位函数定义后数 `DataCopyPad(` 站点 + 按循环结构求值）
| 变体 | M1DTridiagGm | tridiag DMA 站点 | 运行时 tridiag DMA (n=200 / n=256) | bkt DMA 站点 | 运行时 bkt DMA | 每 batch 总 DMA (n=200) |
|---|---|---|---|---|---|---|
| N200GM | **不存在**（纯标量 GM） | 0 | 0 / 0 | 0（回溯逐列标量写 qGm） | 0 | 52（仅 A 搬入 25 + Q 回写 25 + w 1 + 小段 1） |
| N200OPT | 存在（4122 B） | 3 | **59,697 / 97,917** | 2 | **398 / 510** | **60,147** |

**公式**：`M1DTridiagGm` 对每个 k∈[0,n−3) 有 act=n−k−1，三趟逐行搬运（pass1 读算 u；pass2 读-改-写做 rank-2 更新）
⇒ `DMA(k) = 3·act`，`Σ_k 3·act = 3·(n(n−1)/2 − 1)` = **1.5n² 量级**。
n=200 → 59,697；n=256 → 97,917。与 CHANGELOG 的插桩实测 60,690 相差 1.6%（插桩另计了 A/写回/小段）。
**关键**：DMA 次数是 **O(n²)**，不是 O(n³)。

## 3. GM 标量访问计数（N200OPT 作者插桩，CHANGELOG 2026-10-20）
| 阶段 | 改造前（N200GM） | 改造后（N200OPT） |
|---|---|---|
| tridiag | 21,435,066 | **60,690** |
| backtransform | 19,979,400 | **0** |
| dlaed4 | 14,128,862 | 11,208,948（slot 串味，实际应更低） |
| 合计 | **56.3 M** | **~12 M** |

## 4. 整段 GM dstedc 调用次数（每 batch × 每 core 一次）
`Process()` 的 `for (b = batchStart; b < batch; b += blkNum)` 内调用一次 `M1DSolve2`。
| case | n × batch | 核数 | M1DSolve2 调用次数 | GM 工作集/核 |
|---|---|---|---|---|
| tc5 / tc11 | 200 × 2 | 48 | **2** | wsSlots(8n²+16n+256)=323,456 槽 ×8 B = **2.59 MB** |
| tc2 / tc8 | 256 × 4 | 48 | **4**（若放开；当前 return ⇒ 0） | wsSlots=528,640 槽 ×8 B = **4.23 MB** |
| N200GM n=200 | 200 × 2 | 48 | 2 | 243,456 槽 ×8 B = 1.95 MB（CHANGELOG 记 48×1.86MB≈93.5MB） |

## 5. UB 预算实况（n=200，`EIGH_UB_USABLE=188416`）
| buffer | 公式 | 字节 |
|---|---|---|
| tA | aRows·n·4 = 8·200·4 | 6,400 |
| tQ（n>128 仅占位） | 16·4 | 64 |
| tw | n·4 | 800 |
| tM1 | 8·4 | 32 |
| tI | 6(n+8)·4 | 4,992 |
| tBkt | (16n·2+n·2)·4 | 27,200 |
| tSmall | 2(12n+80)·4 | 19,840 |
| **实际合计** | | **59,328**（31.5%） |
| 守护 `ubFloats` 估算 | (n²+aRows·n+n+m1Floats)·4+iFloats·4 | **172,224**（虚高：n>128 时 Q 已在 GM 却仍按 n² 计） |

## 6. 结论（对任务书假设的裁决）
1. **失败模式不是「整段 GM dstedc 调用次数」**：n=200 每 case 只有 2 次 `M1DSolve2` 调用，调用开销可忽略。
2. **逐行 DMA 是次因，不是主因**：N200OPT 把 tridiag/bkt 的 41.4 M 次 GM 标量换成 60,147 次 DMA，换来的是 **+20.5 s/case（+18%）**，而不是加速；说明单次 DMA 固定开销（~0.34 µs 下界，CHANGELOG 判读 3–7 µs 上界）× O(n²) 次数 ≈ 标量省下的时间。
3. **主因是 dstedc 数值链在 GM 上的工作集**：n=200 的 AB/ZB/VB/QL/TMP/S 各 n² 个 TwoFloat = 6×320,000 B = **1.92 MB**，而 UB 只有 184 KB ⇒ 任何实现都必须反复搬运；N200OPT 之后仍有 **~12 M 次 GM 标量**（其中 dlaed4 11.2 M）。
4. **「UB 全驻 n≤152/153」的边界需修正为 n≤151**（见 J2：8n²+6(n+8)·4+n·4+32 ≤ 188416 ⇒ 151；152 需 189,312 B，超 896 B）。
5. ⇒ 任务书假设的前半段成立（n>128 本身不是问题，N200GM 的整段 GM 标量才是），后半段部分不成立（「逐行 DMA 是失败来源」被实测否证：逐行 DMA 只占 +18%；「UB 全驻 n≤152/153」对 n=200/256 不可行，8n²=320 KB/524 KB > 188 KB）。
