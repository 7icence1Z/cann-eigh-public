# `eigh/variants/`：变体索引

更新：2026-10-27。**当前 best 为 W353，平台12/12（全部 0.00%）。**
源码：[w353-tol-half](w353-tol-half/NOTE.md)；归档：[best-submit-12of12](../best-submit-12of12/NOTE.md)。
W353 = W329 只把 `M1DDlaed2` 的 eps 由 `2^-52` 改为 `2^-53`（收缩阈值 0.5×）。
12/12 已达成，下一阶段只做性能：6 个大点 152/601/991/149/519/951ms → 每点 <100ms；
不自动提交平台，不使用 host 代算。

## 当前基座与近期结果

| 目录 | 状态 | 已确认结果与用途 |
|---|---|---|
| [w353-tol-half](w353-tol-half/NOTE.md) | **当前最优，平台12/12** | tc3 由 WA0.10% 变 Pass；全部 0.00%；6 个大点仍 152~991ms。后续从这里做性能 |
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
- 本地门禁、W/V逐位一致不能替代CANN编译及设备验证，W328已提供反例。每点<100ms仍未达成。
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
