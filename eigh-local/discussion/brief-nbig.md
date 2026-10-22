# 任务书：eigh kernel n>24 路径扩展设计（三模型并发评审）

## 背景
CANNJudge eigh 算子（昇腾 CANN，Ascend C kernel，AIV-only）。判分 = precision_ratio（列级符号匹配，rtol=atol=5e-3）。
平台 golden 符号 = LAPACK(dsytrd+dsteqr+dorgtr) 自然符号轨迹。

## 已完成（G0 里程碑）
- n≤24 路径已换新算法并**全部 Pass**（tc0/tc3/tc6/tc9 pr=1.0）：
  two-float(~48bit) 模拟 + 严格 LAPACK dsteqr 逐行翻译（QL/QR 分块选择、dlartg、dlaev2、DLASR）+ dorgtr 回溯。
- 实测依据：f32 裸跑反号 32.9%，two-float 48bit 反号 0.42%（f64 基准 0%）。
- n>24 仍走旧的 v8 Jacobi（pr≈0.44~0.55）。

## 本次目标（单变量）
把 **同一套 two-float + LAPACK 约定** 拓展到 n>24，替换 v8 Jacobi。

## ★ 核心约束：UB 内存
- UB 可用上限：`EIGH_UB_USABLE = 188416` 字节。
- 现保护线：`(2*n*n*4 + n*4) > 188416 ⇒ return`（即 n≤153 才进入）。
- **two-float 全量需求 = 3 个 n×n 矩阵（A_2f/Z_2f/Vh_2f）× 2 floats = 24n² 字节**：
  | n | 需求 | 判定 |
  |---|---|---|
  | 24 | 13.8 KB | ✓（已用） |
  | 50 | 60 KB | ✓ |
  | 64 | 98 KB | ✓ |
  | 88 | 186 KB | ✓（临界，24×88²=185856） |
  | 100 | 240 KB | ✗ |
  | 128 | 393 KB | ✗ |
  | 512 | 6.3 MB | ✗ |
- 平台 case：tc7 n=64（D=4096）；tc4/tc10 n=50 或 25（D=7500）；**tc1 n=128（D=16384）**；tc5 n=50/100/200 带 batch；tc2/tc8 n=512。

## 请评审的问题（按优先级）
1. **n≤88 的直接扩展**：把 `if (n <= 24)` 改为 `if (n <= 88)` 直接复用 M1DSolve —— 有无隐藏坑？
   （UB 初始化 `InitBuffer(tM1, 6*24*sizeof(float))` 是按 n≤24 硬编码的，需要改成运行时 n；TBuf 大小必须在 Init 时确定 ⇒ 需按 tiling 的 n 计算。）
2. **n=128 (tc1) 怎么办**？当前它走 v8 Jacobi 得 0.5042，**如果改成保护 return 会掉到 0（更差）**。可选：
   (a) 用 GM workspace 存中间矩阵（kernel 已收到 `GM_ADDR workspace`），UB 只放分块；
   (b) 混合精度：三对角化用 f32、QL+回溯用 two-float（省 1/3 内存）；
   (c) 降级：n>88 保留 v8 Jacobi 不动（保 0.5042，牺牲 tc1 的满分机会）；
   (d) 分块 Householder（LAPACK 式分块，UB 内滚动）。
   请给推荐 + 理由 + 风险。
3. **two-float 内存复用**：能否省掉 Vh_2f（回溯时直接从 A_2f 的下三角读反射子）⇒ 16n² B ⇒ n≤108 可做？有无正确性风险？
4. **n>88 保留旧路径的收益/风险**：单变量纪律下，"n≤88 新路径 + n>88 旧 Jacobi" 是否可接受？
5. **预估**：tc7(n=64)/tc4/tc10(n=50) 达到 pr=1.0 的概率？n=50/64 的 48bit 反号率是否可能高于 n=24 的 0.42%（矩阵更大、迭代更多）？

## 参考坐标
- 现有 kernel：`/home/wzh/go/cannjudge/eigh/versions/vM1D3/linalg_eigh.cpp`（907 行）
- 移植笔记：`/home/wzh/go/cannjudge/eigh/versions/vM1D3/PORT-NOTES.md`
- Python 蓝本（已验证）：`/home/wzh/go/cannjudge/eigh/work/householder/chain_fix.py`

## 输出要求
1. 问题 1 的直接答案（可行性 + 坑）。
2. 问题 2 的方案推荐 + 理由。
3. 问题 3/4 的判断。
4. 若建议改造，给出关键代码骨架片段。
回复 ≤2000 字。
