# 本地 CANN 资产全量归档（2026-10-22 收尾）

> 本目录是 `~/go/` 与 `Desktop/CANNJudge-总库/` 的**离线快照**，用于在清理本地磁盘后仍可完整复原。
> 全部为源码 / 笔记 / 实验台账；**已排除**仿真产物（`.sim` 652 MB）、运行日志（`.log` 33 MB）、
> 构建产物（`.o/.so/build/`）与 CANN 工具链本体（`~/go/ascend` 3.4 GB，可重装）。

## 目录

| 路径 | 来源 | 大小 | 说明 |
|---|---|---|---|
| `lstsq-local/` | `~/go/cannjudge/lstsq/` | 25 MB / 2433 文件 | **233 个版本**（`work/`）、`notes/`（29 篇）、`explore/`（探索树卡片与备份）、`local/`（本地验证）、`tools/`、`probe/`、`w15/`、`versions/`、`submit/` |
| `eigh-local/` | `~/go/cannjudge/eigh/` | 28 MB / 1098 文件 | `work/`（只保留 `.cpp/.h/.md/.py/.cce/.json`，243+110+95+94+70+json）、`versions/`、`submit/`、`src/`、`tools/`、`docs/`、`discussion/`、`proto/`、`npuchk/`、`logs/` |
| `explore-tree-kb/` | `~/go/cann-kb/` | 9.1 MB / 36 文件 | 探索树记忆库：`kb.json`、`cards-extra.jsonl`、`edges-extra.jsonl`、构建与入口脚本 |
| `explore-tree-vm3/` | `~/go/verimode3/` 的数据层 | 70 MB / 3626 文件 | `instances/`（验证点实例与 result.json）、`state/`（queue/lease/orchestrator db）、`reports/`、`registry/`、`prompts/` |

## 不在本归档内（有意排除）

| 项 | 大小 | 原因 |
|---|---|---|
| `eigh/work/**/*.sim` | 652 MB | CPU 仿真中间产物，可由 `hostsim` 重跑 |
| `eigh/work/**/*.txt`、`*.log` | 351 MB | 仿真输出与运行日志 |
| `~/go/cannjudge/pyvenv/` | 332 MB | Python 虚拟环境，可重建 |
| `~/go/ascend/cann-9.0.0/` | 3.4 GB | CANN 工具链，可重装 |
| `Desktop/CANNJudge-总库/` | 258 MB | 与本归档内容重叠（台账与源码已在此备份） |
| `C:\Users\汪子恒\cannjudge-bot/profile*` | — | 浏览器登录态（凭据，不入库） |

## 恢复方法

```bash
# 1) 版本工程
rsync -a lstsq-local/ ~/go/cannjudge/lstsq/
rsync -a eigh-local/  ~/go/cannjudge/eigh/

# 2) 探索树
rsync -a explore-tree-kb/  ~/go/cann-kb/
rsync -a explore-tree-vm3/ ~/go/verimode3/     # 只覆盖数据层，框架代码在仓库 workflows/verimode3/

# 3) 重建 KB 索引
cd ~/go/cann-kb && python3 build_kb.py --extra
```

## 关键坐标（恢复后）

- lstsq 当前最优：`lstsq-local/work/W35-609-full`（c0 Pass）→ 归档版 `lstsq/work/W85-ddot5`（c0 1.0 / 168 µs）
- eigh 当前最优：`eigh/best-submit-7of12`（= `w77-safe-v2`，7/12）
- 判题机制定稿：`lstsq-local/notes/lstsq-W36-三步实证-元素级门禁-20261022.md`
- 平台侧拓扑与补丁：`lstsq-local/notes/pentest-20261021/`、`platform-patch-forensics-20261021.md`
