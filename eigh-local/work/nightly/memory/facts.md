# F 事实（Facts）· eigh 攻坚真相源

> 四型记忆之 **F 型**。本文件是**本机真相源（source of truth）**；ruflo `memory_store` 只做可重建索引。
> 每条格式：`F-<id> | <key> | <value> | <来源坐标>`。**只记事实，不记推论**（推论进 `conclusions.md` / `semantics.jsonl`）。

## 1. 计榜基线（平台实测）

- F-001 | `baseline.avg` | `0.6566`（R22 均值；口径 `sum(pr)/12`，`pr=元素通过率`） | `work/nightly/scores/R22_avg0.6566_6ad0a87f/meta.json` → `avg=0.6565532986111111`
- F-002 | `baseline.prs` | `1.0, 0.9336, 0, 1.0, 0.99973, 0, 1.0, 0.9453, 0, 1.0, 1.0, 0` | 同上 `prs`
- F-003 | `baseline.pass` | `4/12 满分`（其余为部分失配 / 0 分） | 同上
- F-004 | `baseline.plat_status` | `Wrong Answer` | 同上
- F-005 | `baseline.sid` | `6ad0a87faad397b6d9f626b4`（R22 计榜提交） | 同上 `sid`
- F-006 | `baseline.ts` | `2026-10-15T23:41:26` | 同上 `ts`
- F-007 | `baseline.verdict` | `improved` | 同上 `verdict`
- F-008 | `baseline.family` | `mgs-normalize-only`（R12 有效族，作回归保护） | 同上 `family`

## 2. Kernel 指纹（hash / md5）

- F-010 | `hash.kernel_md5` | `6c4ccf36f7fa6465739a55b55c4579ba`（R12 成功版 kernel；`6c4ccf36` 为前 8 位） | `versions/20261015-r12-success/MANIFEST.txt`；`meta.json.hashes.linalg_eigh_kernel.cpp=6c4ccf36f7fa`
- F-011 | `hash.host_md5` | `1fb812a45f84`（前 12 位） | `meta.json.hashes.linalg_eigh_host.cpp`
- F-012 | `hash.tiling_md5` | `ed1cec1671d6`（前 12 位） | `meta.json.hashes.linalg_eigh_tiling.h`
- F-013 | `commit.r12` | `6ad09126aad397b6d9dacd6a`（R12 平台计分提交 @16:39） | `CHANGELOG.md` §R12
- F-014 | `commit.r18` | `6ad0a3d8aad397b6d9f1227a`（R18 @17:58，逐点与 R12 相同 ⇒ 中性） | `CHANGELOG.md` §R12

## 3. 测试用例形状表（12 点，tiling 侧信道）

- F-020 | `tc.shape` | tc0=16 · tc1=64 · tc2=256×4 · tc3=15 · tc4=50×3 · tc5=200×2 · tc6=16 · tc7=64 · tc8=256×4 · tc9=15 · tc10=50×3 · tc11=200×2 | 设计草案 §0；`task` 侧信道 `CHANGELOG §第十六轮`
- F-021 | `tc.n_groups` | n 集合 = `{16,15,64,50×3,256×4,200×2}` | 设计草案 §0
- F-022 | `tc.batch` | 64→b1 · 50→b3 · 256→b4 · 200→b2 · 16/15→b1 | 设计草案 §0
- F-023 | `tc.path_map` | UB 路径(n≤50): tc0/3/6/9(16/15)、tc4/10(50×3) pr≈1.0；GM 路径(50<n≤128): tc1/7(**64**) pr=0.9336/0.9453；未实现(n>128): tc2/5/8/11 pr=0 | 设计草案 §3.1

## 4. 硬件平台

- F-030 | `hw.model` | Ascend **910B3** | `platform_config/Ascend910B3.ini`
- F-031 | `hw.cube_cores` | **20 AIC**（AI Cube 核） | 同上
- F-032 | `hw.vector_cores` | **40 AIV**（AI Vector 核，本地 platform_config 实证） | 同上；设计草案 §0
- F-033 | `hw.cores_note` | `GetBlockNum()` 常返回 AI Core 数（24 一档），真机 AIV `GetBlockIdx()` 空间可达 `0..47`（48） | `round-35.json plan`；⚠未在 M5 核实，仅登记为「待核事实候选」

## 5. UB 与内存常量

- F-040 | `ub.usable` | `EIGH_UB_USABLE = 188416`（字节，≈184 KB） | `versions/vA1-n50-20261013/linalg_eigh_tiling.h:7`
- F-041 | `ub.guard_rule` | UB 判据：`8n² + 4n + 32 > 188416 ⇒ n ≥ 154 直接 return` | 设计草案 §2.1（引 `op_kernel/linalg_eigh.cpp:2586`）
- F-042 | `ub.resident_model` | `tA(n²) + tQ(n²)` 常驻 UB：n=200 → 320 KB(1.70×)、n=256 → 512 KB(2.78×)，均超 184 KB | 设计草案 §2.1
- F-043 | `ws.percore_slice` | A2 每核私有切片 `ws + blkIdx*wsSlots*2`；n=256 时 `40 核 × 3.17 MB ≈ 127 MB`，结构不可行 | 设计草案 §2.1
- F-044 | `smLSize` | LAPACK `SMLSIZ = 25`（`dsyevd` 在 n≤25 走 dsteqr，n>25 走 dstedc 分治） | `CHANGELOG` §2026-10-12

## 6. 判分口径

- F-050 | `judge.eigval` | 特征值 `atol/rtol = 1e-4`（题面）；读法 A=AND 与读法 B=allclose 两种解释 | 交接文档§5.1
- F-051 | `judge.eigvec` | 特征向量**实测按逐元素**，tol≈`5e-3`；`pr = 元素通过率`（`precision_ratio`=逐元素 isclose 匹配率） | 设计草案 §0；`CHANGELOG` §判分口径
- F-052 | `judge.same_as_platform` | `RTOL = ATOL = 5e-3`（注释：判据与平台同口径） | `work/dsh-r14/analyze_mismatch.py:5,10`
- F-053 | `judge.golden` | golden = `numpy.linalg.eigh` = **`dsyevd`（分治 D&C）**，不是 `dsyev`（dsteqr） | `CHANGELOG` §2026-10-12（三条独立证据）
- F-054 | `judge.ranking_mode` | `ranking_submission_mode = latest`（最新提交计榜，编译错误也覆盖好成绩；每天 ≤50 次） | 交接文档 §5.2

## 7. 环境与命令

- F-060 | `env.python` | `/home/wzh/go/cannjudge/pyvenv/bin/python`（Python 3.13.16） | 实测
- F-061 | `env.numpy_scipy` | numpy `2.5.3` / scipy `1.18.1` | 实测
- F-062 | `env.node` | node `v22.22.1`（`/usr/bin/node`） | 实测
- F-063 | `env.cann` | ASCEND_HOME_PATH = `/home/wzh/go/ascend/cann-9.0.0` | 交接文档 §4
- F-064 | `env.ruflo_mcp` | `/home/wzh/go/ruflo-runtime/ruflo-mcp-lite.py`（333→5 族白名单代理） | 实测
- F-065 | `env.ruflo_upstream` | `node .../claude-flow/v3/@claude-flow/cli/bin/mcp-server.js`（MCP 上游，stdout 纯 JSON-RPC，日志走 stderr） | ruflo-mcp-lite.py 头注
- F-066 | `env.no_cmake` | 本机无 cmake；kernel 模板实例化靠 `proto/sim/instantiate.cpp` | 交接文档 §4

## 8. 关键算法事实（已定）

- F-070 | `algo.chain` | `Jacobi(round-robin) → MGS 重正交 → Rayleigh 商 λ 精化 → 非降序排序+Q 列置换 → 写回`；顺序不可违反（Rayleigh 必须在 MGS 之后） | 交接文档 §3.2/§6b
- F-071 | `algo.parallel` | 分核维度 = **batch**（核间无通信）；核内逐矩阵串行；纯 AIV | 交接文档 §3.2
- F-072 | `algo.mgs_evidence` | MGS 重正交必需：n=512 不做→`orth=1.387e-04` FAIL；做→`8.87e-06` PASS（16×） | 交接文档 §3.3 发现 1
- F-073 | `algo.rayleigh_evidence` | Rayleigh 商 λ 精化必需：n=192→λ 绝对误差 `3.05e-4` FAIL；精化后→`3.05e-5` PASS（=`n·eps` float32 地板） | 交接文档 §3.3 发现 2
- F-074 | `proto.ubmode` | `ubMode=0`(n≤128, UB 全驻, GM≈0) / `ubMode=1`(n>128, GM scratch 降级) | 交接文档 §3.2
- F-075 | `sim.domain_limit` | `tikicpulib` GM 路径不可信（多进程都自认 blockIdx=0、GM 共享→并发交叉写）；**n>128 CPU 仿真结果不可信**，须 Python 参考对拍或真机 | 交接文档 §3.4
- F-076 | `perf.truth` | `sweeps/rotations/ubPeak` 是真值；`ubPeak(128)=128.5KB < 184KB` ⇒ UB 预算通过；无真机周期计数 | 交接文档 §3.5

## 9. 战略 / 赛事

- F-080 | `strategy` | **12/12 是入场券**：13 队已达标，未达标者 score=0；名次由性能分决定 | 设计草案 §0；赛事情报 §一
- F-081 | `ranking.top13` | 全部 12/12 Pass；榜首 89.25 ↔ 第 13 名 11.62（≈7.7× 差） | 赛事情报 §一
- F-082 | `deadline.prelim` | 预赛截止 **2026-11-06 12:00** | 交接文档 §1
- F-083 | `perf.space` | 榜首算 n=16 需 438 ms（CPU <1ms）⇒ 全场粗粒度标量，性能优化空间 2~3 数量级 | 赛事情报 §一
