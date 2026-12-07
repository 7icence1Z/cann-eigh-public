# -*- coding: utf-8 -*-
"""生成 w32-brgv-sizing：相对 BRG-VEC 只改「回溯工作列的存储介质」。

设计意图（关键）：三次提交（w29-scalar-bt / w29-n200 / w31-ub-col）都把
qb/sz/sv 从 BRG-VEC 的 n²/8n/2n 压到了 8，而这三次**连 n=15/16/50 这些与
BRG-VEC 逐字节相同的小 n 用例也没有时间**。说明失败发生在算子级（编译或
启动），而不是大 n 的数值/耗时路径。因此本变体把尺寸变量完全隔离：

  与 BRG-VEC 的差异仅两处：
    1. M1DBacktransformGm 的工作列由 GM scratch 改为 UB（算法逐行不变）
    2. 撤销 n%8==0 的向量回溯分派，统一走标量（该向量路径已证实在
       n=56/64 产出非正交特征向量）

  保持 BRG-VEC 原样的部分：
    - qbFloats = n²、szFloats = RBv*2n、svFloats = 2n（尺寸完全不变量）
    - UB 守卫 n > 200（n=256 仍空返回，与 BRG-VEC 一致）
    - host、workspace、写回路径、MGS 全部不变

预期本地 10/12（n=64 与 n=200 修好；n=256 与 BRG-VEC 一样空返回）。
若真机能返回 10 个时间，则确认：平台健康 + UB 工作列有效 + 尺寸不是元凶。
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w28-brg-vec"
DST = ROOT / "w32-brgv-sizing"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
t = k.read_bytes().decode("utf-8").replace("\r\n", "\n")


def rep(old, new, cnt=1):
    global t
    got = t.count(old)
    assert got == cnt, "count=%d (want %d) for %r" % (got, cnt, old[:90])
    t = t.replace(old, new, cnt)


rep(
    """__aicore__ inline void M1DBacktransformGm(const TfCtx& t, int64_t ZB, int64_t VB,
                                          int64_t TB, int64_t n, __gm__ float* QoutGm,
                                          int64_t SC3 = -1) {
    TwoFloat outSa[26];
    const bool oUB = (SC3 >= 0);
#define M1O(i)       (oUB ? tf_get(t, SC3 + (i)) : outSa[(i)])
#define M1O_SET(i, x) do { if (oUB) tf_set(t, SC3 + (i), (x)); else outSa[(i)] = (x); } while (0)""",
    """__aicore__ inline void M1DBacktransformGm(const TfCtx& t, int64_t ZB, int64_t VB,
                                          int64_t TB, int64_t n, __gm__ float* QoutGm,
                                          LocalTensor<float>& Xub) {
    // [W32-UB-COL] 工作列改驻 UB（TwoFloat 交错 ⇒ 需 2n 个 float；调用点传 uSz，
    //   BRG-VEC 下该缓冲为 RBv*2n = 8n 个 float，容量足够）。
    //   原实现把工作列放在 GM scratch（SC3 槽段）：每列对它做 n² 次跨行 GM 标量
    //   读写，n 列合计 n³ 次（n=200 时约 2.4e7 次访问），步进 n*4 字节 ⇒ 每次访问
    //   都换 cache line、无法合并。
    //   本改动只换存储介质：k 降序、r 升序、TwoFloat 运算顺序全部不变。
    const TfCtx tU{&Xub, nullptr};
#define M1O(i)       tf_get(tU, (i))
#define M1O_SET(i, x) tf_set(tU, (i), (x))""",
)

rep(
    """    if ((n & 7) == 0) {
        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);
    } else {
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);
        PostMGSAndNormalizeColsGm(QoutGm, n);
    }""",
    """    // [W32-UB-COL] 统一走标量回溯（工作列驻 UB）+ GM 上的条件 MGS。
    //   向量路径（n%8==0）已证实在 n=56/64 产出非正交特征向量，故撤销。
    (void)Qub; (void)SC3; (void)uSv; (void)RB;
    M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz);
    PostMGSAndNormalizeColsGm(QoutGm, n);""",
)

k.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
print("OK  ->", DST)
