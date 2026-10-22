# R10 前置分析：brief 方向与内核结构冲突

## 事实 1：tA/tQ 无法"降维为 GM 驻留"
n>50 的 GM 分支里，A/Q 仍是 **UB 张量**，且是 M1DSolve2 的输出契约：
  linalg_eigh.cpp:2427  for i: Wout.SetValue(i, tf_get(t, DB+(i+1)).hi)   -> 写向量 W(UB)
  linalg_eigh.cpp:2428  M1DBacktransform(t, ZB, VB, TB2, n, Qout, SC3)    -> 写 Q(UB)
故审核约束 1「移除 tA/tQ 的 n*n*4 UB 分配」不可实现——移除即断链。

## 事实 2：UB 需求是 2n²，n=256 时 512KB >> 188416B
n=256: tA+tQ = 524288B 单独就超 UB 2.8 倍。
=> "只跳过 2n² 前置 if 检查" 会让 InitBuffer 收到 512KB 请求 = Gemini REJECT 所述致命缺陷，成立。

## 事实 3：workspace 公式 48n²+96n+832 与内核实际不符
内核实际 wsSlots = 6n²+12n+128 (TwoFloat 槽)，字节 = (6n²+12n+128)*2*4 = 48n²+96n+1024。
brief 写 +832，实际 +1024 —— 差 192B/核。按 brief 分配会 **每核少 192B = GM 越界**。

## 事实 4：n=128/batch=16 基线已 FAIL
b7 pr_V=0.992615, b8 pr_V=0.992981 —— GM 路径既有精度缺陷，非本轮引入。

## 结论
brief 的"唯一改动"在 n>128 处不可实施：要让 dstedc 跑在 GM 上，必须
同时把 A/Q 的 UB 驻留改为 GM 驻留（含 DataCopyPad 直拷 GM->GM 不可行，
需 UB staging 分块），这是远超"改一个 return 阈值"的重构。

---

## R10 执行结果（用户裁决：只落地安全子集）

### 实际改动（2 文件）
kernel linalg_eigh.cpp:
  L2491-2501  新增 iFloats（上界 129）+ ubNeed = 2n²·4+n·4+m1·4 **+iFloats·4**（原漏计 tI）
  L2535-2536  删除重复 iFloats 定义（改用上方）
  L2632       `else if (n <= 128)` -> `else if (n <= 129)`
host linalg_eigh.cpp:
  L54-73      perCore 直算 wsSlots*2*4 并 align_up512；上界 129；加 256MB 硬上限

### 定位到的真实缺陷（三条，均已修）
1. **iFloats 陈旧阈值**：`(n <= 128) ? 6*(n+8) : 8` 与放宽后的分支不同步 ⇒
   n=129 时 iFloats 退化成 8，而调用点按 822 槽寻址 ⇒ UB 越界写。
   实测表现：pr_V=0.046992 / λ_relmax=1.0（完全错误，非精度问题）。修正后 n=129
   batch0 逐位 pr_V=1.0（mism=0/16641）。
   注：这正是 P3 批评者"跳过 UB 检查≠支持大 n"的实证。
2. **UB 守护漏计 tI**：原查 (2n²+n+m1) 三项，未含 tI（6(n+8)·4B）。
3. **host workspace 公式短算**：brief 的 48n²+96n+832 比内核实际（=48n²+96n+1024）
   少；对齐到 512 后，在 51..129 区间有 **30 个 n 值**欠分配 ⇒ GM 越界写。
   已改为按 wsSlots 直算 + align_up512，全区间 slack>=0。

### 本地验收
- bash submit/check_build.sh -> EXIT=0（kernel/host 语法均 OK）
- verify.py gate -> ok:true（n=16/15/50 全 pr=1.0）
- 回归：n=64/b1 pr=1.0；n=128/b16 与改动前**逐 batch 完全一致**（b7/b8 FAIL，
  既有 GM 精度缺陷，非本轮引入）
- n=129/b2：batch0 = 1.0（新能力），batch1 = 0.9928（同 n=128 的既有精度特征）
- n=256/b4：仍 FAIL（ubNeed 守护提前 return，无输出）—— 安全，非回归

### 未达成（明确报告）
brief 目标 tc2/tc8(n=256,b4) 与 tc5/tc11(n=200,b2) **仍未通过**。原因：这需要
A/Q 从 UB 驻留改为 GM 驻留（M1DSolve2 的输出契约写 W/Q），是重构级改动，
超出"只做这一个方向"边界；且 Gemini REJECT 指出的 UB 越界风险确证存在。
均分预期仍为 ~73.32%（本轮不改变得分，只消除两处潜在越界 + 把 GM 路径上界
从 128 安全推进到 129）。
