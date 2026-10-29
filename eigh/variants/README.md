# `eigh/variants/`：变体索引

更新：**2026-10-29（v2 判题机）**。**当前 best 为 W474-n200ub**（`eigh__v2` 平台 **12/12，全部 ratio = 1.00**，
提交 ID **1006164**，合计 **480 791 µs**，**榜上第三名**）：
① 列符号按 **argmax 取正**规范化（W424）；
② n=200 走 **全 UB 直算**（`M1DN2Solve`，tile 复用 A→Zt，W474），n=200 **101 178→19 136 µs（5.3×）**；
③ n≤64 走 **全 UB 单 tile 直算**（f32 Householder + 隐式 QR，W471），n=64 38.85→3.2 ms；
④ 此前五笔：W437 f32 极点降补偿、W440 n≤50 向量化、W444 wnorm 向量化、W446 世俗快路门槛 128→64、W445 叶子 QR 向量化。
⇒ 梯队 **2 068 859 → 480 791 µs（4.30×）**。**当前结构**：n=256 两例 **431.6 ms（89.8 %）**、n=200 两例 38.6 ms（8.1 %）、
其余八例合计 10.6 ms ⇒ **只剩 n=256 一个战场**（A 线：WY→Sturm 二分→并行反迭代→`V=Q·Y`）。
详见 [W480-状态总览与变体台账](../../docs/W480-状态总览与变体台账-20261029.md)（★ 当前唯一权威）、
[W470-提速十倍方案调研](../../docs/W470-提速十倍方案调研.md)（A 线）。
**权威文档入口**：W480 > W470/W460 > 本文件 > W430（历史）。
**历史上判死的路线**（不要再走）：叶子 `kSmlsiz` 25→12（w441-ad12/w442 真机挂起两次，**永久保持 25**）；
W445+W446 叠加（w447b，两包单独都过、叠加 12/12 Fail time=0）；多核/跨核屏障（w387，WA 100 %）；
w359–w369 整族 DMA 暂存层；三浮点/四浮点（w227/w228）；**GM/DMA 流量优化**（−54 % 流量只换 −2 %、−24.66 % DMA 只换 −3.5 ms）。

## 当前基座与近期结果

| 目录 | 状态 | 已确认结果与用途 |
|---|---|---|
| [w474-n200ub](w474-n200ub/NOTE.md) | ★★**当前 best（12/12，480 791 µs，榜上第三）** | w471 + `kN200Ub` / `M1DN2Solve`：n=200 全 UB 直算，**tile 复用**（先当 A 做 Householder 写出反射子 → 再当 `Zt` 做隐式位移 QL → 排序/转置/反变换）。n=200 **101 178→19 136 µs（5.3×）**；包 302 244→318 524 B，n=256 各 +4.9 ms、n=64 各 +≈1 ms（icache）。精度 n=200：λ 4.11e-7、recon 2.85e-6、orth **2.99e-5**（题面 1e-4，余量 3.3×）、`max\|ΔV\|` 7.05e-5。UB 峰值 **181 632/188 416 B（96.4 %）**。ID **1006164** |
| [w471-smallub](w471-smallub/NOTE.md) | 12/12，639 071 µs（已被 w474 取代） | w445 + `kSmallUb`：n≤64 整块进 UB 做 f32 Householder + **隐式位移 QR**（shim 只有 8 个原语，`ReduceSum/Compare/Select` 缺失 ⇒ 逆迭代/bisection/Jacobi 都做不了）。n=64 **38.85→3.2/3.5 ms**、n=50→1.06 ms、n=15/16→0.13 ms；六例小 case 合计 150→9.4 ms（**−152.6 ms**）。精度：λ 谱归一 7.6e-7、`orth` ≤9.8e-6、`pr_sign`=1.0；`max\|ΔV\|` 中位 7.4e-6（f32 结构下限）。UB n=64 峰值 50 944 B/188 416 B。ID **1005601** |
| [w447b-steqr-sec64](w447b-steqr-sec64/NOTE.md) | **真机失败：12/12 Fail，time=0** | w445 + w446 叠加（两包单独都 12/12 Pass）。⇒ 两层在设备侧有交互；疑 `leafCap` 降级式断言吞掉越界。**不要再用这个组合** |
| [w446-sec64](w446-sec64/NOTE.md) | 平台 **12/12，909 403 µs** | w444 + `kSecMinN` 128→64（世俗快路门槛）；n=64 段 −50.2 %，牛顿步 486→258。est→真机放大 **1.6×** 的标定来源 |
| [w445-steqrvec](w445-steqrvec/NOTE.md) | 平台 **12/12，791 679 µs**（w446+w445 的 w471 之基座） | 叶子 QR 向量化：Z 转置 + hi-only + pad `ceil8(ldZ)=32`，一次 Givens 旋转 5 条向量指令 ⇒ 段 −83 %。`M1DDlasr` 的向量快路在叶子上下文**从未命中**（`ZB=4*matsiz+8`），故此前全是标量 |
| [w444-wnorm-only](w444-wnorm-only/NOTE.md) | 平台 **12/12，954 576 µs** | w440 + `kWnormVec`：dlaed3 的 wnorm 段 −49.4 %。安全回退基座（`kWnormVec=false`） |
| [w443-wnormvec](w443-wnormvec/NOTE.md) | 被 w444 取代 | wnorm 向量化的开发包（w444 为其干净版） |
| [w442-smlsiz12](w442-smlsiz12/NOTE.md) | **真机挂起 89 分钟，无结果** | w440 + 叶子 12。与 w441-ad12 同结论 ⇒ 叶子尺寸永久保持 25 |
| [w441-ad12](w441-ad12/NOTE.md) | **真机挂起 27 分钟，无结果** | w439 + 叶子 12（**另一基座**，与 w442 互证）。含同队列三发对照实验记录 |
| [w440-n50vec](w440-n50vec/NOTE.md) | 平台 **12/12，1 074 594 µs** | `M1DTridiagUbF32` + UB 回代 + GEMM tile（n≤50 向量化）**−7 %** |
| [w439-tridiagA](w439-tridiagA/NOTE.md) | 平台 **12/12，1 154 244 µs** | 删三对角化 pass A |
| [w438-vecsmall](w438-vecsmall/NOTE.md) | 未提交，被 w440 取代 | 当时的 n≤50 向量化，带**三个设备侧致命缺陷**（`r*n` 对齐盲区、缺 flag、UB 超预算）——"本地全绿≠设备正确"的标本 |
| [w437-f32pole](w437-f32pole/NOTE.md) | 平台 **12/12，1 154 704 µs** | **世俗极点降补偿**：补偿 296→28 条向量指令，`kSecF32Tol=4.5e-9`、迭代 300→64；连带发现 f32 精度下限使残差判据永不触发（牛顿步 41 328→7 699）。**−38 %** |
| [w436-secgated](w436-secgated/NOTE.md) | 平台 **12/12，1 858 296 µs** | 世俗快路门控 |
| [w434-laed4vec](w434-laed4vec/NOTE.md) | 平台 **12/12，1 884 335 µs** | laed4 向量化 |
| [w432-sb-free](w432-sb-free/NOTE.md) | 平台 **12/12，2 025 353 µs** | SB 去补偿（今日梯队的起点） |
| [w447-laed4batch](w447-laed4batch/NOTE.md) | **半成品，未提交** | laed4 世俗方程**跨特征值 lane 化**（batch≤32）。机器逐位正确、三审计全过，但**批内 0 列收敛**（127/128 列退回标量），n=64 est **+7.88 %** ⇒ 当前净亏。卡在"区间塌缩 vs 收敛判据"的次序 |
| [w462-wyprobe](w462-wyprobe/NOTE.md) | 骨架，未提交（`kProbeWy=false`） | f32 分块 WY 三对角化 + Q 累乘（`M1DWyProbe`，+331/−0 纯插入，UB 峰值 143 744 B，零新增平面）。数值与 `work/w461/wy.py` 对齐；**三处矩阵乘是标量累加 ⇒ 性能不可证** |
| [w472-cubeprobe](w472-cubeprobe/NOTE.md) | 探针，**Runtime Error** | cube f32 矩阵乘探针。首发 host 侧 `optiling::TCubeTiling` 命名空间遮蔽（CANN **9.0.0**）；修好后 kernel 侧 Runtime Error，**f32 cube 是否可用仍未定性** |
| [w389-stack-safe](w389-stack-safe/NOTE.md) | **本地逐位等价，待平台** | =w388 + 余量规则：`tSec`（laed4 镜像瓦片）只在总 UB ≤75 % 预算时才申请，否则 laed4 退回 w386 标量路径。n=64/128/200 保留 −46…−48 % 标量；n=256 因此等价 w386（瓦片版余量只有 19.9 % < 25 % 门槛，回退后 24.05 %）。包 `work/w389/w389-stack-safe.zip`（36 930 B，`286E220A…140204`）。不替换 best：未上真机 |
| [w388-stack](w388-stack/NOTE.md) | **已投平台、等结果（2026-10-28）** | w386 + w383 的 laed4 逐元素批处理（`DELTAB` hi/lo 平面镜像）；镜像改用**独立 `TBuf` + `InitBuffer`**（绝不 carve 别人的瓦片——w383 的死因），`secFits` 门禁 + 全标量回退；与 w386/w372 在 27/27 配置逐位相同。预测 n=200 334→250 ms、n=256 496→361 ms。包 `work/w388/w388-stack.zip`（36 888 B，`DA7692F8…E1E364`）。不替换 best：等真机结果（同族 w383 曾在 tc2 RE） |
| [w428-n64-bulk](w428-n64-bulk/NOTE.md) | ★**当前 best-submit（v2 判题机 12/12，ratio 全 1.00）** | w424 + 一处：`n==64` 三对角化由标量 TwoFloat 切到 f32 向量化 `M1DTridiagBulkF32`。hostsim n=64 b=4 555→56.7 ms；真机 tc2 **159 467→51 147 µs**、tc8 **150 557→54 216 µs**；12 点中 8 点 <100 ms。已装 `best-submit-12of12-v2/`（提交 ID **994619**） |
| [w424-canon-argmax](w424-canon-argmax/NOTE.md) | ★**v2 判题机的符号口径基线（12/12）** | 输出前按列 `argmax\|V[:,j]\|` 取正（UB 路径 + GM 路径，必须在行循环外否则 O(n³) TLE）；tc1 列命中 5/16→16/16。换机后每点 0.3125 的根因即此。ID 992643/992971 |
| [w392-secular-vec](w392-secular-vec/NOTE.md) | **本地逐位等价、待平台（v1 口径）** | 建在 w388 之上：`M1DDlaed4` 的 8 个 + `M1DDlaed4EvalILess` 的 2 个求和循环 → 64 lane 分块求和 + **补偿式**六级树归约（项结构未改）。n=256 全核标量 7 219 233→3 689 065（−49 %）、laed4 桶 4 361 924→831 756（−81 %）；预测 n=256 264→156–213 ms、n=200 195→127–161 ms。8 个必需点 0.00 %、λ 与 w388 逐位相同、V 最大 \|ΔV\|=2.6e-07。包 `work/w392/w392-secular-vec.zip`（40 689 B，`181EB28B…E7F4729`），kernel `F9120259…9037363E` |
| [w387-par-canary](w387-par-canary/NOTE.md) | **真机失败：多块形状全部 WA 100 %（多核屏障不可用）** | w372 + 40 块 epoch 自旋屏障（`5*(n-2)+4`/核），数值一字未动、本地与 w386/w372 逐位相同。真机 tc2 143 / tc3 526 / tc6 363 / tc8 148 / tc9 598 / tc12 348 ms **全部 WA 100 %**，标量尺寸六点全过 ⇒ 用时与单核版完全相同（属主核从未被对等核拖住，屏障首读即通过），且是 WA 而非 RE ⇒ `3.4e38` 放弃分支未触发，屏障区（切片 0 尾部 192 float）落进了大布局的活跃数据。**没有 SyncAll / cache-flush ⇒ 40 块无法协同，多核永久关闭**。包 `work/w387/w387-par-canary.zip`（37 113 B，`A033CAA9…AFEA16`） |
| [w386-qv-2col](w386-qv-2col/NOTE.md) | **v1 判题机的 best（已被 W428 取代）** | n=64 路径只改 Qv 原语：1 列→2 列一趟、4 limb 平面、每函数入口 1 条 barrier；标量 DAG 未变 ⇒ 与 w372 逐位相同（27/27 + 17/17）。tc2 142→**87.5**、tc8 149→**94.1** ms，8/12 点 <100 ms。包 `work/w386/w386-qv-2col.zip`（35 877 B，`74819B41…11065F4`）；kernel `E29CD598…FEADBB7`。**注意**：换到 `eigh__v2` 后它在 n=64 上不如 w428（51/54 ms），且 v2 上必须先做 argmax 符号规范化 |
| [w385-qv-tier1](w385-qv-tier1/NOTE.md) | **未提交（UB 预算太紧）** | 同族 4 列一趟版：`qbFloats` 45 568、入口守卫 185 568 B ⇒ 余量只剩 2 848 B（1.5 %）；"贴边预算"历史全是 RE，所以降成 2 列 = w386。包 `work/w385/w385-qv-tier1.zip`（36 049 B，`6EB9640E…A77612`） |
| [w383-secular-batch](w383-secular-batch/NOTE.md) | **真机失败（tc2 RE），已作废** | laed4 世俗方程逐元素批量化：本地 27/27 与 w372 逐位相同、n=256 预测 −135 ms，但真机 tc2 Runtime Error——hi/lo 镜像是从 `gtile` 的 `4k+2n+72` 硬编码切出的。做法本身逐位中性，已用独立瓦片重建为 w388 |
| `w376-nodma` | **真机失败：又错又慢** | 剥掉 W361/W362/W364 三层推进的对照版：平台仍错，且这三层在 w376 实测 **tc3 523→2723 ms（慢 5×）** ⇒ 三层同时判死。包 `work/w376/w376-nodma-clean.zip`（38 369 B，`E09032A0…D217F6`） |
| [w373-ub-all-clean](w373-ub-all-clean/NOTE.md) / `w374a-evfix` / `w374b-dma1d` | **真机全部失败** | 2-D 分块合并 DMA 一族：w374a 换 fence、w374b 改 1-D 传输各做一次对照 ⇒ **既不是 fence 类型也不是传输大小**；w373 为对照清理版。包 `work/w373/w373-ub-all-clean.zip`（`276F2034…C03B3424`）、`w374a-evfix-clean.zip`（`CEDE906D…3B125E`）、`w374b-dma1d-clean.zip`（`B7F4E67B…B76F37`） |
| [w372-leaf-only](w372-leaf-only/NOTE.md) | **平台 12/12（已被 w386 取代）** | W358 + 叶子 dsteqr/排序/V 写回整段搬进 UB（纯标量暂存、**无新 DMA**）；tc2 142 / tc8 149 / tc3 523 / tc6 358 / tc9 595 / tc12 344 ms。它同时证明"纯标量 UB 暂存真机安全"。包 `work/w372/w372-leaf-only-clean.zip`（37 453 B，`11AB7C54…12881402`） |
| `w359`–`w369`（DMA 暂存系） | **全部真机失败，整系作废** | 新增 DMA 暂存层一族的坟场：tc2/tc3 W 全错、tc6 RE、或 12 点全 Fail，**无一存活**；其中 W361/W362/W364 的"提速层"在 w376 实测既错又慢。根因：`DataCopyPad` 需 32 B 对齐而 hostsim 不检查 ⇒ 本地全绿 ≠ 设备正确。包见 `work/w359`…`work/w369/*.zip` |
| [w364-q2cache](w364-q2cache/NOTE.md) | **真机失败（已随 w376 判死）** | GEMM 的 Q2 列读改 UB 缓存；与 W362 逐位相同；n=256 GM 3.83M→1.33M（−65%）。本地数字好不代表设备安全 |
| [w363-qblk-ub](w363-qblk-ub/NOTE.md) | **未通过，不可提交** | 头部 Q 的 k×k 块暂存 UB：与 W362 不逐位相同，排查记录见 NOTE |
| [w362-head-ub](w362-head-ub/NOTE.md) | **真机失败（已随 w376 判死）** | dlaed3 去标量化：GEMM 交错累加 + 头部 W/S 上 UB；与 W360 逐位相同；n=256 GM 3.83M→1.45M |
| [w360-ub-all](w360-ub-all/NOTE.md) | 已并入 W362（整系真机失败） | 叶子/合并拷贝/重排/清零/写出全改 DMA；与 W359 逐位相同 |
| [w359-leaf-ub](w359-leaf-ub/NOTE.md) | 已并入 W360（整系真机失败） | W358 + 叶子 dsteqr/排序整段搬进 UB（逐位相同） |
| [w358-bulk-tridiag-all-n](w358-bulk-tridiag-all-n/NOTE.md) | **平台 12/12（已被 W372→W386 取代）** | n=128/200 复用向量化三对角化；tc6 991→380、tc12 951→329；其余点不变。包 `work/w358/w358-bulk-tridiag-all-n.zip`（69 654 B，`A5B20398…FB7F7C`） |
| [w353-tol-half](w353-tol-half/NOTE.md) | 数值基座；平台 12/12（已被 W372/W386 取代） | tc3 由 WA0.10% 变 Pass；全部 0.00%。包 `work/w353/w353-tol-half.zip`（68 639 B，`F501E7E4…23CC95A`） |
| [w329-w326-tolw310](w329-w326-tolw310/NOTE.md) | 1× 阈值对照，平台11/12 | tc3 0.10%/596ms；保留作阈值对照基座（= best-submit-11of12） |
| [w345-separated-bulk-axpy](w345-separated-bulk-axpy/NOTE.md) | **待平台验证** | 固定n256三对角化乘加舍入；双模型下D/E及反射子相同，默认模型输出逐位保留；可能增加用时 |
| [w342-signed-rowmode](w342-signed-rowmode/NOTE.md) | 平台11/12，未提分 | tc3仍0.10%/599ms，tc9 Pass/521ms；修复合法大尺度λ反例，但不替换best |
| [w336-scalednorm](w336-scalednorm/NOTE.md) | 平台11/12，未提分 | tc3仍0.10%/601ms，tc9 Pass/521ms；安全范数修复保留为数值修复，不替换best |
| [w334-tiny-tail](w334-tiny-tail/NOTE.md) | 平台11/12，未提分 | tc3仍0.10%/610ms，tc9 Pass/529ms；尾递推没有消除残留，不替换best |
| [w335-vsign256-probe](w335-vsign256-probe/NOTE.md) | **诊断完成，平台10/12** | tc3 99.83%、tc9 99.94%；确认n>200的V符号敏感，不再提交该探针 |
| [w328-tftri200-vec](w328-tftri200-vec/NOTE.md) | **平台9/12，n200路径已撤回** | tc6/12约98%错误，tc3 0.20%；本地逐位一致不能证明设备正确，不再作提交基座 |
| [w326-qtri64-vec](w326-qtri64-vec/NOTE.md) | n64优化已由W329实测确认 | 四浮点向量化保留在W329；独立原包仍含大四倍阈值，不默认提交 |
| [w324-child-gemm](w324-child-gemm/NOTE.md) | 组件已并入W329 | n64/n200子合并向量化，边界保留TwoFloat；不作为最新整包 |
| [w322-secular-ub](w322-secular-ub/NOTE.md) | 组件已并入W329 | GM逻辑访问减少不等于已证明提速，历史W46/W47曾证实只换介质无收益 |
| [w321-native-tol](w321-native-tol/NOTE.md) | 阈值已在W329回退 | 本地NumPy的64×eps规则不等于判题机规则，本地代理12/12未转化为平台12/12 |
| [w310-boundary-rows](w310-boundary-rows/NOTE.md) | 历史11/12 | 首次tc9 Pass，tc3 0.10%/523ms；当前best目录已不是W310源码 |
| [w295-comp](w295-comp/NOTE.md) | 历史10/12回退 | tc3/9为3.03%/3.12%；归档[best-submit-10of12](../best-submit-10of12/NOTE.md) |
| [w297-tolcmp](w297-tolcmp/NOTE.md) | 历史数值基座 | 已由W310/W329接替 |
| `w279-bulk-coherent` | 历史10/12 | tc2/8首次通过，不等于当前best内容 |
| `w245-smallvec` | 历史8/12 | 保留best-submit-8of12历史记录 |

当前实测见[W329](../../docs/W329-W326阈值回退与真机回归-20261026.md)、[W334](../../docs/W334-尾递推校正平台复测-20261026.md)；诊断边界见[W332复核](../../docs/W332-W329基座与边界行证据复核-20261026.md)。

## 诊断结论的边界

- `mk_kc.py`默认仍编译W297。分析当前问题必须显式指定W329并记录哈希，未绑定源码的旧`z≈1e-10`表不能当作当前W329证据。
- 当前W329 seed7三列z约5e-15～8e-15；极小负DELTA可是真实位移，不能直接当成随机抵消残差并强制定号。
- W335已确认n>200的V符号参与平台判分；**W353已证明原0.10%就是一个阈值边界列**：
  该列 `m=rho·|z|/tol∈(0.5,1]`，0.5× 阈值后全 12 点 0.00%。本地符号代理仍不等于隐藏数据。
- 本地门禁、W/V逐位一致不能替代CANN编译及设备验证，W328已提供反例。**W386 已把 8/12 点压到 <100 ms**
  （tc1/2/4/5/7/8/10/11）；tc3 522 / tc6 358 / tc9 595 / tc12 344 ms 四点（n=200/256）未达。
  该四点**在无多核时不可达 100 ms**（w387 真机判死跨核屏障）⇒ 现实目标 ~160–250 ms。
- **成本模型（真机实测，保留）**：`t ≈ 36.3 ns × 标量 tensor 访问数`，截距 −6 ± 10 ms
  （早期"103 ms 地板"是形状错配的假象：tc8 是 n=64、tc3 是 n=256/b4）。
  100 ms ⇒ 每矩阵 ≤ **2.75 M** 次标量访问；n=256 现在约 14.6 M ⇒ 剩四点仍是标量受限。
- **真机硬规则**：① UB 预算留 ≥30 % 余量（1.5 % RE / 32.5 % 通过）；② 绝不从别人 tile 里 carve
  scratch，必须 `InitBuffer` 专用 `TBuf`；③ 新增 DMA 层即使 hostsim 逐位相同也会在设备上挂；
  ④ hostsim 逐位只说明**数值中性**，不说明设备正确。
- 自写hostsim不是官方CPU孪生；devcheck仅为静态规则检查。工具链检查及官方文档依据见[W346](../../docs/W346-官方孪生调试与自写模型边界-20261026.md)。

## 仅保留作证据的路线

| 目录或路线 | 原因 |
|---|---|
| `w289-paired-ql`、`w287-ql-residual`、`w288-ql200` | 自建QL数值通过没有转化为平台收益；W289实测8/12，不恢复为默认路径 |
| `w280-host-marker`、`w281-host-independent` | host求解仅为诊断，用户已退出该提交路线 |
| `w223-signneg` | 历史整体取反探针，平台6/12，不作提分版 |
| `w225-n256`、`w217-n256`、`w190-scale256`、`w199-iwork512`、`w203-batchsep` | 历史慢路径曾超时并连坐Skipped，不代表当前n256必须早退 |
| `w231-quadtri` | 当时未覆盖目标分支，不能据此否定后来已实测有效的n64四浮点路线 |
| `w211a-noscale`、`w211b-pow2scale`、`w211c-condscale` | 历史缩放负结果，包含tc1 RE，不作为当前基座 |
| `_mg*`、`_g512`、`_mvk`、`_r2k`、`_uv`、`w77*`、`w78*`、`w80*`、`w82*`、`w95*`等 | 旧消融/参数扫描，逐个查NOTE及后续平台记录，不能只按编号选提交版 |

NOTE保留当时认知；冲突时以[文档索引](../../docs/README-索引.md)列出的最新实测与源码哈希为准。

## 新变体验证

1. 核对best的platform-result.json和源码哈希，确认目标分支实际执行。当前n256已开放，不沿用旧“n>200全早退”前提。
2. 同时报λ、有限性、正交/重构、带符号与允许变号误差。两版相同的NaN不是通过；病态族不直接等同隐藏测试。
3. 提交包无BOM，保留7文件哈希及ZIP回读校验。设备验证前不得用hostsim耗时推断NPU速度。

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
python D:\cann2026\work\w95\presubmit.py D:\cann2026\cann-eigh-w27\eigh\variants\w329-w326-tolw310 --expect=12 --expect-plat=8
```

W329门禁为题面12/12、代理8/12，实际平台11/12。诊断包必须有明确判读方式，不当作best。

## 附：历史 —— `w28-abl-A1..A4` 大 n 四级消融（2026-10-21，**已失效，仅存档**）

> 这份内容原本是本目录的 README，但描述的是 6/12 时代的 n=200 消融实验
> （当时 n=200 单 case ≈75 s、n=256 判"短期无望"）。**现状完全不是这样了**：
> 当前以W329实测为准：n200约1秒且Pass，n256已完整执行，不再是早退路径。
> 保留原文是为了查"当时为什么那么判"。

**这四个变体对 n=200 的答案是错的（pr ≈ 0），永远不要当成提交候选。**
它们的唯一用途是把 `time` 侧信道当作分段计时器用——平台不回传 stdout
（见 `eigh/CHANGELOG.md` 里「W28 真机排查」条的 PRINTF 一段；该 CHANGELOG 已于 2026-10-25
改为时间倒序重排，旧的 `L281` 行号引用全部失效），
所以没有别的办法在真机上拿到分段耗时。

| 变体 | 跑完到哪 | n=200 行为 | n=64 / n≤128 | n=256 |
|:--|:--|:--|:--|:--|
| **A1** | A 矩阵载入 + 段布局 | 载入完 `return` | **完全不变** | guard return |
| **A2** | + 三对角化 `M1DTridiag` | tri 完 `return` | **完全不变** | guard return |
| **A3** | + dstedc 数值链 `M1DScaleAndDlaed0` | dst 完 `return` | **完全不变** | guard return |
| **A4** | + 回溯 `M1DBacktransformGm` | btr 完 `return`（不做 MGS、不写回） | **完全不变** | guard return |

计划与判读规则见 `../../docs/W28-eigh耗时分解-实验计划-20261021.md`；
生成工具 `tools/gen_ablation.py`（仓库外）；基线 `../versions/20261016-m2-dwfix-largen/`
（kernel md5 `7d09e488c881cd4b4f3c4f0ba86d7e21`）。
