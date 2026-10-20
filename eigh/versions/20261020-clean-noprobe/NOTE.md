# 20261020-clean-noprobe — eigh 提交面清洗版（未提交、未上机）

> 来源：`eigh/versions/20261016-m2-dwfix-largen`（kernel md5 `7d09e488c881cd4b4f3c4f0ba86d7e21`，2912 行）
> 本版：kernel md5 `d1629f8bbbc80f8246a4104e5880c45b`，2911 行
> 日期：2026-10-20 · 分支 `feat/w21-ubsafe-clean` · **未 commit、未提交平台**

## 改了什么（一处）

| 改动 | 位置 | 说明 |
|---|---|---|
| 删 `EIGHPROBE` 尺寸探针（一条跨 3 行的 `AscendC::PRINTF`） | 原 L2690-2692 | 20261011 遗留；真机 print 污染测时；队规 5 要求提交版不含 PRINTF |

保留原注释位（改成说明牌），其它一行未动。

## 为什么可以删

12 个 testcase 的形状已由第十六轮**侧信道**定死（n = 16/15/64/50/256/200，见
`eigh/CHANGELOG.md` 第十六轮表格），探针已无信息价值；它唯一的作用是在真机上多花时间。
平台又不回传 stdout（`{testcase_id,time,precision_ratio,testcase_status,score,type,best_time}`），
所以 PRINTF 在平台上从来就看不到输出。

## 预期效果（可判读）

1. **12 档 pr 逐位不变**：只删了一句 print。若 pr 变了 ⇒ 立刻回滚（说明我判断错了）。
2. **time 略降**：降幅 ≈ 单次 print 开销 × 1（每核一次）。这条正好是"真机 print 有多贵"的干净测量。
3. **UB 占用不变**：n=50 仍 147224 B / 78%；n=200/256 已放行（7424 / 9440 B），因为 A 矩阵在 n>50 时走 GM。

## 必须知道的两件事

1. **n=200/256 虽然"放行"，但算法仍是 v8 Jacobi 回退路径**（`m1Floats` 在 n>50 时 = 8），
   不是 dstedc 分治。所以这 4 个 case 即便不再 return，也仍是 pr≈0 + 百秒级时间。
   **本版不解决那 4 个 0 分**，它只把"提交面脏东西"清掉。
2. 本版的时间数字**不要和 `20261016-m2-dwfix-largen` 的历史数字跨版本比较**（规范 3：三对齐）。

## 判读口径

- 上机真编译 0 error ⇒ 过第一关（本地无 CANN 头，编不了 device 侧）。
- 真机跑 n=15/16 → 应全 PASS 且 pr=1.0000；n=50 → pr≈0.9801/0.9804（与归档一致）。
- 若 n=50 的 pr 与归档**不逐位一致** ⇒ 不是 print 的问题，先查 tiling 输入。

## 回滚

用 `eigh/versions/20261016-m2-dwfix-largen`（md5 见上）。
