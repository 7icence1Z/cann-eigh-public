# 私有仓库侦察 · U-Illll/cann-eigh · 2026-10-20

> 只读侦察（GitHub API + 浅克隆分支），不改变远端任何状态。

## 1. 仓库概况

| 项 | 值 |
|---|---|
| 可见性 | private（admin 权限） |
| 默认分支 | `main`（`23819d83`，我们 10-19 推的 workflows） |
| 分支 | `main` / `cqc`（`cd849c2a`，我们的归档）/ **`feat/w21-ubsafe-clean`（`7033acc6`，7icence1Z）** |
| PR / Issue / Tag | 0 / 0 / 0 |
| Fork | 0（private 不对外 fork） |
| 最近推送 | 2026-10-20T03:40:55Z（= 11:40 CST，7icence1Z） |

## 2. 协作者（7 人）

| 账号 | 角色 | 是否有产出 |
|---|---|---|
| U-Illll | admin | 是（main 的 init + 归档） |
| 7icence1Z | write | **是（唯一非 main 分支）** |
| XiaobxTim / KawitD / dumixthestpd / Shirakawa-Kotone / wwwwilliam-newaccount | write | 否（无分支/提交/PR） |

## 3. 7icence1Z 的三个提交（`feat/w21-ubsafe-clean`）

| sha | 时间 | 内容 |
|---|---|---|
| `249be26` | 10-20 03:39Z | `eigh/versions/20261020-clean-noprobe`：基于 `20261016-m2-dwfix-largen`，删 EIGHPROBE 探针（+3/−4 行，kernel md5 `d1629f8b…`） |
| `57fa001` | 10-20 03:40Z | `lstsq/work/W21-V245-sanitize`：基于 `best-submit-1of12`（351 行，md5 `26eafbb0…`），删 7 处 PRINTF + 加 UB 容量守卫（+27/−18，md5 `1c46e7be…`） |
| `7033acc` | 10-20 03:40Z | `docs/W21-提交面清洗-20261020.md` + README 补目录/状态 |

**两份变体均未上机、未提交平台**（NOTE 明写「算力要半夜抢」）。

## 4. 与我们 W25 结论的交叉验证

| 议题 | 队友（W21） | 我们（W25） | 判定 |
|---|---|---|---|
| eigh n=200/256 的 4 个 0 分 | `20261016-m2-dwfix-largen` 已放行，UB 仅 7424/9440 B ⇒ **不是 UB 问题**；但算法仍是 v8 Jacobi 回退，pr≈0 + 百秒级 | UB 占用 59,328 B（N200OPT）/7,424 B（safe200）≪ 188,416 B；整批墙 ∈(181,331]s | **一致**：不是 UB，是「算法慢 → 超墙」 |
| lstsq 提交面 | `best-submit-1of12` 归档仍含 7 处 PRINTF；无 UB 守卫 | V228/V603（含 Axpy）同样 7 处 PRINTF、无守卫 | **一致**，且我们当前 latest 也带 PRINTF |
| eigh 当前分数 | README 写「6/12 Pass，均分 73.32%」 | 实测 latest = **65.66%**（73.32% 是 10-14 的 A2 版） | **队友口径过期**，需更正 |

## 5. 可借鉴项与已落地动作

1. **已移植（本地，零风险）**：把队友的「删 7 处 PRINTF + UB 守卫」搬到我们的 V603（Axpy 基线），产出
   `~/go/cannjudge/lstsq/work/W26-V621-clean/code`
   - `PRINTF` 7 → **0**；守卫与 `InitBuffer` 共用 `needRow/needT/needCol/needSol/needS`
   - `build_variant.sh --build-only` **rc=0**
   - 数值对照（m=128 n=64 k=4 b=1）：`[sol dbg]` 与 `[result]` 与 V603 **逐位相同**（sol_worst_rel=1.000e+00 / margin=9815.568 / bad_sol=1，两版一致）
   - 未提交平台（等决策）
2. **不采用**：`20261020-clean-noprobe`（m2-dwfix-largen 谱系，n>128 放行）。理由：放行后按我们的墙结论会整批 12/12 Fail；它自己也承认「不解决 4 个 0 分」。
3. **可选借鉴**：它的 NOTE 形态（改了什么/预期/判读口径/回滚 md5/没做什么）值得纳入我们的变体交付模板。

## 6. 风险与提醒

- 队友的 `D:\cann2026\tools\static_check.py` 在本机不存在（不同机器）；我们的等价物是
  `lstsq/tools/compliance_check.py` + `verimode3/tools/build_variant.sh --build-only`。
- 仓库 README 的「73.32%」会让其他队友误判当前成绩，建议在下一次推送时更正为
  「eigh latest 65.66%（6/12），73.32% 为 2026-10-14 A2 版；lstsq latest 0.9919（8×total−1）」。

## 7. 坐标

- 侦察克隆：`/tmp/gh-cann-eigh`（浅克隆 `feat/w21-ubsafe-clean`，可删）
- 新候选：`~/go/cannjudge/lstsq/work/W26-V621-clean/`
- 队友文档：`/tmp/gh-cann-eigh/docs/W21-提交面清洗-20261020.md`
- 分支 diff 入口：`git -C /tmp/gh-cann-eigh log 23819d8..7033acc --stat`
