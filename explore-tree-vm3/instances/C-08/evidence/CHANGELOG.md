# C-08 CHANGELOG — 阻断 InitBuffer 尺寸的编译期常量折叠

## 改动摘要

基线：`/home/wzh/go/cannjudge/lstsq/work/v13-mixguard/code`（v13-mixguard）
变体：`/tmp/vm3-C-08-lane/variant/code`（仅改 `op_kernel/linalg_lstsq.cpp`）

- 在 `Process()` 内、`TPipe pipe;` 之前引入运行时不可折叠的等价尺寸变量：
  - `const uint32_t rtA = (mA == 0x7fffffffu) ? 1u : mMp;`（L62）
  - `const uint32_t rtN = (mN == 0x7fffffffu) ? 1u : mN;`（L63）
  - `const uint32_t rtK = (mK == 0x7fffffffu) ? 1u : mK;`（L64）
- 用 rtA/rtN/rtK 替换 `InitBuffer` 尺寸表达式中的 mMp/mN/mK：
  - `rowForA = (R * rtN + 7u) & ~7u`（L69）
  - `rowForB = alignUp8(R) * rtK`（L70）
  - `tForA = alignUp8(R) * rtN`（L74）、`tForB = alignUp8(R) * rtK`（L75）
  - `tCol/tC/tV/tX` 的 `rtA * sizeof(float) + 32u`（L78-L81）
  - `tSol = (rtN * rtK + 7u) / 8u * 32u + 32u`（L82）
- v13 已有的 `tRow/tT` 取 max 逻辑（`rowAlloc`/`tAlloc`）原样保留，只替换变量来源。
- 未改数值算法：`tsum_add` / `alpha` / `beta` / 回代 / residuals 公式与基线逐字相同。
- `PRINTF` 数量保持 7（`grep -c "PRINTF"` = 7），未删任何真机诊断打印。

**diff 行数**：`diff -u` 共 43 行输出，+17 / -10（其中含 `+++`/`---` 头；实际新增 16 行、删除 9 行）。
补丁全文：`instances/C-08/evidence/diff.patch`。

## 合规检查

```
cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py /tmp/vm3-C-08-lane/variant/code
```
退出码 0；汇总 `✓ 提交红线（规则1+规则2）0 违规，可提交。`（规则1/2/3 均为 0）

## 本地两档结果（CPU 仿真）

命令：`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-08-lane/variant c08`

```
[c08/b4] rc=0 [result] attempt=1 wall_ms=197.0  sol_worst_rel=2.119e-06 margin=0.019 bad_sol=0  res_worst_rel=2.408e-07 margin=0.001 bad_res=0  => PASS
[c08/b3] rc=0 [result] attempt=1 wall_ms=397.4  sol_worst_rel=2.086e-05 margin=0.050 bad_sol=0  res_worst_rel=1.718e-07 margin=0.001 bad_res=0  => PASS
```

- b4：m=16 n=8 k=4 batch=4 cores=4，4 核各处理 1 个 batch，P0→P9 全打印，`PASS`
- b3：m=32 n=16 k=4 batch=3 cores=3，3 核各处理 1 个 batch，P0→P9 全打印，`PASS`
- 两档均无 `507035` / `VECTOR_CORE_EXCEPTION`，无越界/重启（attempt=1）。

## 真机预期信号

1. `P0 m=.. n=.. k=.. batch=.. blk=.. blkNum=.. mp=..` 打印的 `mp` 与 `alignUp8(m)` 一致（本改动不改变取值，只改变计算时机）；
2. batch>1 / 多核场景下 `P1 solve b=..` → `P9 done b=..` 每个 batch 成对出现，无 `507035`、
   无 `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION`、无 507053/507015 类 UB 越界；
3. `solution` / `residuals` 精度门通过（本地 CPU 仿真 sol_worst_rel ≤ 2.086e-05、res_worst_rel ≤ 2.408e-07，
   真机量级应同阶）；
4. 若平台侧有重复调用（同一 kernel 二次进入）场景，第二次进入时 UB 分配尺寸应与首次一致。

## falsifies（否证条件）

- 真机仍报 `507035 VECTOR_CORE_EXCEPTION`（或同族 UB 越界）且 `P0` 打印的 `mp` 与 `alignUp8(m)` 不一致 ⇒
  说明折叠假设成立但本改法未阻断（例如编译器把恒假分支也消掉了），假设被否证；
- 两档中任一档出现 `bad_sol>0` / `bad_res>0` / 超差，或 `P1` 无对应 `P9` ⇒ 等价性被破坏，假设被否证；
- 合规检查出现任何规则 1/2 违规 ⇒ 改动不可提交，验证点否证为"不可行"。

## 备注

- 本地 CPU 仿真每个核只执行一次 `Process()`，无法复现"第二次进入"的失效路径；本实例验证的是
  "改动可编译、语义等价、两档不回归"，折叠是否真的被阻断需真机/IR 侧信号确认。
