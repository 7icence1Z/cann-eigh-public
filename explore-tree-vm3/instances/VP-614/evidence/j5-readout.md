# J5 — submit-candidate 与期望判读表

## 1. submit-candidate（1 发可提交）

```
变体目录：/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V614-n200tile/
├── op_kernel/linalg_eigh.cpp            168,803 B  md5 44f062bdd6be852662dae8296663432c  (= vN200opt 底 936c99bc + R=80 分块)
├── op_kernel/linalg_eigh_tiling.h           428 B  md5 ed1cec1671d6c0a717884a3cc7a71059  (基线逐字节相同)
├── op_kernel/tiling_key_linalg_eigh.h       320 B  md5 c6c571dd0ab2d307eeca93a2df4fa32b  (基线逐字节相同)
└── op_host/linalg_eigh.cpp                4,442 B  md5 3ff5efbe5464a7ee699775c6f6a66d36  (= vN200opt host 逐字节相同)
```

切换 / 提交链路（**本实例不执行**，由 `submit/worker.py` 串行做）：
```bash
bash work/m4-compute-apply-20261016/cannlab-kit/variants/switch-variant.sh W25-V614-n200tile
python3 work/nightly/tools/compliance_check.py submit/code      # 已在变体目录预跑：0 违规
```
`switch-variant.sh` 已能列出该变体（`W25-V614-n200tile`；脚本正则只认 128/256 故显示「未知」，实际 `needGmWs = n>50 && n<=200`，与 N200OPT 一致）。
机器可读清单：`evidence/j5-submit-candidate.json`。

**门禁预检（全部通过）**
| 门 | 结果 |
|---|---|
| J1 4 文件落位 | ✓ md5 源=目标 |
| J2 编译 | KERNEL_RC=0 / HOST_RC=0，0 error |
| J3 diff | 5 hunk，+76/−33，数值核心 0 改动 |
| J4 本地数值 | n=200 b=1 seed=5 → pr_V=1.0、mism=0/40000 |
| 合规门禁 | `compliance_check.py` rc=0，规则1/2/3 全 0 违规 |

## 2. 期望判读表（真机 1 发后按此裁决）

| 观测（真机） | 判读 | 后续动作 |
|---|---|---|
| **12/12 Fail** | **关闭该线（dead_end）**：分块搬运不是 n=200 的墙 | 记录整批 wall；后续只走「dlaed4 11.2 M 次随机 GM 标量 + merge 阶段」重写，不再做 tridiag DMA 增量 |
| **pr 非 0（0 < pr < 1）** | **记录 time**：数值侧首次有非零命中 | 存 (case, pr, time) 三元组；若 time 进墙则转数值攻坚 |
| pr=1.0 且 time 超墙（整批 > 412 s 或单 case > 180 s） | 记录 time；性能未过关 | 转性能攻坚（同上） |
| pr=1.0 且 time 进墙（整批 ≤ 412 s） | 该线成立 | 升级为提分候选，继续修 tc1/tc7（pr=.9336/.9453）达到 12/12 |

**预期（先验，用于对照判读表）**
- tridiag DMA/case：59,697 → 1,068（55.9×）；总 DMA/batch：60,147 → **1,482**（40.59×）。
- 只消掉 N200OPT 新增的 DMA 净代价（真机 453−412=41 s 整批 ⇒ 20.5 s/case）：
  ⇒ per-case 预期 **115–120 s**，整批预期 **405–420 s**。
- 平台墙位于 181 s（safe128 过）与 412 s（N200GM 挂）之间 ⇒ **先验判断仍超墙**，
  故最可能落到第 1 行「12/12 Fail ⇒ 关闭该线」。这与 VP-608 的 INCONCLUSIVE 结论一致。
- 数值旁证：n=200 seed=1 在 N200OPT 与本变体均为 `pr_V=0.995075`（197/40000、1 列反号），
  ⇒ 即使时长进墙，n=200 的 pr 也未必是 1.0；该失配是本变体继承的既有缺陷，与分块无关。

## 3. 判读需要的机器字段（建议 worker 采集）
```
sid, batch_wall_s, per_case[{case_id, n, batch, pr, time_s, pass}], verdict_counts{pass,fail}
```
