# `eigh/variants/` —— 变体目录索引

> 权威现状：`../../docs/W231-现状总览与路线判决-20261025.md`
> 文档该信哪份：`../../docs/README-索引.md`
> 本目录存放**全部试验变体**（每个变体 = 一份完整的 `linalg_eigh.cpp` + tiling 头 + `NOTE.md`）。
> 只有极少数是"提交面"，其余都是负结果/探针，**默认不要提交**。

## 一、当前最优归档（2026-10-26）

| 目录 | 平台 | 说明 |
|---|---|---|
| `w310-boundary-rows/` | **11/12，当前最优** | tc9首次Pass，仅tc3 WA0.10%；归档`../best-submit-11of12/` |
| `w295-comp/` | 10/12，历史回退 | tc3/9 WA3.03%/3.12%；保留`../best-submit-10of12/` |
| `w297-tolcmp/` | 本地指标同W295 | W310的精确比较基座，已由W310接替 |
| `w279-bulk-coherent/` | 历史10/12 | tc2/8首次通过；不是当前best目录内容 |
| `w289-paired-ql/` | 历史平台8/12 | QL相位与平台符号口径不匹配，见W291；不恢复提交 |
| `w287-ql-residual/`、`w288-ql200/` | 历史自建样例路线 | 自建数值通过不能当作平台通过，暂不作提交方案 |
| `w245-smallvec/` | 历史8/12 | `../best-submit-8of12/`回退记录 |
| `w280-host-marker/`、`w281-host-independent/` | 历史诊断 | 用户已退出host代算路线，不进入best-submit |

最新逐点数据与因果证据见`../../docs/W310-平台11of12与边界行精度修复-20261026.md`。目标先12/12，再每点<100ms。agent不自动提交平台；用户当前无独立真机。

## 二、⛔ 绝对不要提交

| 目录 | 平台 | 原因 |
|---|---|---|
| `w223-signneg/` | 6/12 | 整列取反实验，把 tc6/tc12 也打坏了 |
| `w225-n256/`、`w217-n256/`、`w190-scale256/`、`w199-iwork512/`、`w203-batchsep/` | 5/12 | 放开 n=256 ⇒ 单点超时 ⇒ tc9 RE ⇒ tc10–12 连坐 Skipped |
| `w231-quadtri/` | 8/12 | 四浮点试验。平台数字与基线**一位不差**，因为它只改 `25<n<=50`，而 tc2/tc8 是 **n=64**，从未执行到；仅作证据保留 |
| `w211a-noscale/`、`w211b-pow2scale/`、`w211c-condscale/` | 0~8/12 | 归一化三连，`w211c` 直接把 tc1 打成 Runtime Error（代码膨胀） |

## 三、按性质分类

| 类别 | 代表目录 | 用途 |
|---|---|---|
| **当前最优** | `w279-bulk-coherent`、`best-submit-10of12` | 平台10/12；其余best-submit-*为历史归档 |
| **负结果（保留作证据）** | `w208-orth`、`w209-orth2`、`x-scalarbt`、`w210-dsteqr`、`w211*`、`w231-quadtri` | 记录旧实验的局部失败，不代表tc2/8不可修复 |
| **探针** | `x-q0probe`、`x-q0probe8`、`x-dumpz`、`x-dumpt`、`x-vecprobe`、`w108-probe107`、`w127/129/131-probe-sign64`、`w170-tc3only`、`w215-n256-min` | 取侧信道 / 分离根因 |
| **消融与参数扫描** | `_mg*`、`_g512`、`_mvk`、`_r2k`、`_uv`、`w77-safe-v2`、`w78-canon`、`w80-*`、`w82-gm512`、`w86-g256`、`w95-*`、`w96-*`、`w97-halfbatch`、`w99-zbzero100` … | 性能/块宽扫描，多数已被取代 |
| **历史版本** | `w37`~`w45` 等早期 | 只作对照 |

> `NOTE.md` 是每个变体的原始记录，**按当时的认知写的**。若与 W231 冲突，以 W231 为准；
> 已知含过期结论的有：`w206-bw32v2/NOTE.md`（tc2 的正交/子空间归因）、
> `w223-signneg/NOTE.md`（符号可修的前提）、`w231-quadtri/NOTE.md`（"四浮点有收益"未成立）。

## 四、新增变体前必须确认的两件事

1. **目标 case 的 n 会走到你改的那条分支吗？**
   `m1Floats` / `aUbFloats` / `qbFloats` 的分支边界是 `n≤25`、`25<n≤50`、`n>50`（GM 路径），
   `n>200` 一律早退。本轮就栽在这里：改了 `25<n≤50`，而目标是 n=64。
   查法：`grep -n 'm1Floats\|aUbFloats\|if (n <= 50)' 变体/linalg_eigh.cpp`。
2. **本地能不能复现平台的失败量级？**
   良态随机矩阵一律 0 错，必须用 `rowscale4`（`d=10^U[-4,4]`）、`circulant`、`clust8` 等病态族，
   并用**逐元素带符号**比较（`work/w95/sweep64b.py` 是现成的：报反号列数 + 平台口径错误占比）。

## 五、构建与自查

```bash
# 字节级构建（不要用 Set-Content，BOM 会导致 tc1 Runtime Error）
python D:\cann2026\work\w95\mk_w231.py          # 以 w231 为例：copy + 锚点插入，每次断言命中 1 处

# 提交前自查（devcheck + 官方 12-case + 守卫）
python D:\cann2026\work\w95\presubmit.py D:\cann2026\cann-eigh-w27\eigh\variants\<变体目录>
```

---

## 附：历史 —— `w28-abl-A1..A4` 大 n 四级消融（2026-10-21，**已失效，仅存档**）

> 这份内容原本是本目录的 README，但描述的是 6/12 时代的 n=200 消融实验
> （当时 n=200 单 case ≈75 s、n=256 判"短期无望"）。**现状完全不是这样了**：
> 现在 n=200 是 1018 ms 且 Pass，n=256 是 `n>200` 早退的 3.7 μs。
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
