# w530-pkg —— n=256 cube 接线 + 删 Qv 死代码链（302423B）

作者：w530（2026-11-01）
底座：`w530-pkg-onbase`（= ilp1b + cube 接线，393 170 B）
实体位置：`D:\cann2026\work\w530\cube200\pkg\`

> 本目录是**记录用**，不放代码。代码在 `work\w530\cube200\pkg\`。

## 说明

### 改了什么

在 `w530-pkg-onbase` 的基础上，**再删掉一条死代码链**，把 kernel 从 393 170 压到 302 423 B
（`mk_lean.py`，从 `w525\mk_lean4.py` 改）：

1. 删掉唯一那一行 `else if(n==64) M1DTriagQVec64(...)` 调用；
2. 级联删孤儿 `__aicore__ inline` 函数到不动点（只删“全域只出现一次定义”的函数）。

共删 **24 个函数 / 90 741 B**：

- 第 1 轮（14）：`AccumQ, ApplyRotationSym, ComputeRotation, LoadAeff, M1DBacktransformVec,
  M1DTriagQVec64, ReorthQ, SortAscendingWithQ, df_add_f, tf_abs_lo, tf_asqrt_f, tf_hi, tf_lt, tf_sub_f`
- 第 2 轮（10）：`QvAdd, QvBroadcast, QvColumnRead, QvColumnWrite, QvLaneGet, QvLaneSet,
  QvMatrixGet, QvMatrixSet, QvMul, QvSub`

最大的是 `QvMul`（1 168 行）、`QvSub`（207）、`QvAdd`（202）。

脚本硬保护：拒 CRLF；必须消失 `QvMul/QvAdd/QvSub/M1DTriagQVec64`；必须保留
`M1DTriagBulkF32, M1DTriagQ, M1DALineSolve, M1DN2Solve, M1DDlaed0, M1DTriagPar, M1DDlaed4,
M1DDsteqr, tf_get, tf_set, M1DDlaed3, M1DBacktransformGmVec`。

### 为什么改

**纯粹为了让编译预算绝对安全**（实测墙 389 752 PASS / 396 578 TIMEOUT，而
`pkg_onbase` 的 393 170 B 正落在不确定带里）。本包 302 423 B，余量 87 KB。

### 预期效果 / 已知风险

- hostsim **12/12 PASS**，数值与 ilp1b 逐位相同。
- **但删掉的那条链正是 n=64 的向量化专用路径。** 参照 `w525\lean4`：同类死代码删除
  （313 547 B）在真机上让榜面从 **26.8700 掉到 25.9752（−0.8948）**，
  而小 n 八格本来就贡献 25.65/26.87 = **95.4%** 的分数。
- 也就是说：本包用**确定的 −0.89** 换一个**上限 +0.195** 的潜在收益 ⇒ **净 −0.70**。

**所以本包不是首选交付，`w530-pkg-onbase` 才是。** 本包只在
「393 170 B 编译超时」且「不愿放弃 cube」时作为备份。

详见 `work\w530\cube200\NOTE.md`。
