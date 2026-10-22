# CHANGELOG — C-10 变体（偶奇双函数体分派）

基座：`work/v13-mixguard/code`（md5 ef23678c78bb0d7e0d8643c78b452812）
变体：`/tmp/vm3-C-10-lane/variant`

## 1. 改动摘要

| 项 | 值 |
|---|---|
| 文件 | `code/op_kernel/linalg_lstsq.cpp` |
| 行数 | 351 → 588（+237） |
| diff | `+240 / -3`（不含 `+++`/`---` 头；补丁见 evidence/variant.diff） |
| 新函数 | `SolveOneAlt`（230 行，与 `SolveOne` 归一化后 sha256 全等 `eba99cd3…`） |
| PRINTF 计数 | 7 → 13（`grep -c PRINTF`=13，满足 ≥7） |

### 1.1 函数体复制

`SolveOne` 整份复制为 `SolveOneAlt`，**函数体逐字节相同**，仅两处文本差异：
- 函数名 `SolveOne` → `SolveOneAlt`
- 内部 PRINTF 标签前缀 `P` → `Q`（`P2/P3/P4/P5` → `Q2/Q3/Q4/Q5`）

归一化（`SolveOneAlt`→`SolveOne`、`PRINTF("Q`→`PRINTF("P`）后两份 sha256 一致，
且逐行比较 `differing_lines_after_norm = 0`（evidence/verify_variant.log）。

### 1.2 Process 偶奇分派（第 93–104 行）

```cpp
for (uint32_t b = blk; b < mBatch; b += mUsed) {
    if ((b & 1u) == 0u) {
        AscendC::PRINTF("P1 solve b=%d\n", (int32_t)b);
        SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
        AscendC::PRINTF("P9 done b=%d\n", (int32_t)b);
    } else {
        AscendC::PRINTF("Q1 solve b=%d\n", (int32_t)b);
        SolveOneAlt(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
        AscendC::PRINTF("Q9 done b=%d\n", (int32_t)b);
    }
}
```

两条分支各自保留自己的首尾打印（`P1/P9` 与 `Q1/Q9`），便于真机按日志判别走了哪个编译产物。

### 1.3 未改动项（数值算法零改动）

`tsum_add`（TwoSum/Knuth）、`alpha = (a0 >= 0) ? -nrm : nrm`、`beta = 2/vtv`、
回代 `R X = C`、residuals 逐列累加公式全部原样保留；两函数体内各命中 2 次
（即原版 + 复制版，文本完全相同）。workspace 布局、UB buffer 分配、事件同步均未改。

## 2. 本地两档结果（`bash /tmp/vm3-lane/build_and_check.sh $V c10`）

| 档 | args | 结果 | sol_worst_rel | res_worst_rel | margin |
|---|---|---|---|---|---|
| c10/b4 | `--m=16 --n=8 --k=4 --batch=4 --cores=4` | **=> PASS** | 2.119e-06 | 2.408e-07 | 0.019 / 0.001 |
| c10/b3 | `--m=32 --n=16 --k=4 --batch=3 --cores=3` | **=> PASS** | 2.086e-05 | 1.718e-07 | 0.050 / 0.001 |

分派生效的直接证据（CPU 仿真 PLOG）：
- b4（batch=4）：b=0/2 打 `P1..P9`，b=1/3 打 `Q1..Q9`
- b3（batch=3）：blk=0→b=0 打 `P1..P9`、blk=2→b=2 打 `P1..P9`、blk=1→b=1 打 `Q1..Q9`

与基线 v13-mixguard 的 b4 数值完全一致（sol_worst_rel 2.119e-06、res_worst_rel 2.408e-07），
说明复制+分派未引入任何数值或调度回归。

合规：`tools/compliance_check.py $V/code` 退出码 0，输出 “提交红线（规则1+规则2）0 违规”。

## 3. 真机预期信号

1. PLOG 中同一 batch 的日志应出现成对且互斥的标签：偶数 batch 只出 `P1 solve b=`/`P9 done b=`，
   奇数 batch 只出 `Q1 solve b=`/`Q9 done b=`；若出现 `P1` 与 `Q1` 同 batch 交错，说明分派未生效。
2. `SUCCESS exit success!` 逐核齐全，无 `507035`（VECTOR_CORE_EXCEPTION）——复制函数体不得引入
   额外的 `InitBuffer`/TPipe（本变体未改 buffer 分配，故不应触发）。
3. solution/residuals 与基线一致：sol_worst_rel ≈ 2.1e-06（b4）/ 2.1e-05（b3）量级，
   bad_sol=0、bad_res=0。
4. **关键判据**：若假设成立，本变体在真机应 PASS，而 `v13-mixguard`（单函数体、batch 被多次进入）
   在同一 case 上应复现此前错误；这种“同代码不同函数体数目”的对照才是假设的直接证据。

## 4. Falsifies（何种观测会推翻假设）

- 真机上 `Q` 分支（第二份函数体）产出的 batch 仍出现与 `v13-mixguard` **相同**的错误
  （solution/residuals 偏差或 runtime error），而 `P` 分支正常
  → 说明问题与“同一函数体被第二次进入”无关（可能是 batch 步进/workspace 复用/同步），假设被推翻。
- 真机上 `P`、`Q` 两分支**都**出错且错误形态一致
  → 复制函数体无效，错误来自更上游（tiling/workspace/DMA），假设被推翻。
- 真机上只有 `Q` 分支出错而 `P` 正常
  → 复制本身引入了差异（编译器对两份 body 的处理不同），属于“让每个 batch 走独立产物”这一
    具体手段的失效，而非假设被证实；须记录为“机制不成立”。
- 本地已可排除的伪证：本地仿真 PASS 不能证明 Ascend 编译器 bug 存在与否（仿真不复现该编译期问题），
  因此本地结果只证明“语义等价、可编译、无回归”。
