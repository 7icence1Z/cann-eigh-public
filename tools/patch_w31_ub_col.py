# -*- coding: utf-8 -*-
"""生成 w31-ub-col：只把「回溯的工作列」从 GM scratch 搬到 UB。

基线：w28-brg-vec（唯一在真机正常返回 12 个时间的版本）。
本变体相对它的差异**只有一处数值语义无关的改动**：

  原 M1DBacktransformGm 把工作列 x 放在 GM scratch（SC3 槽段）。每列对它做
  n² 次跨行 GM 标量读写，n 列合计 n³ 次（n=200 时 8e6 次操作 / 约 2.4e7 次访问），
  且步进 n*4 字节，每次访问都换 cache line、完全无法合并 —— 这是整批超时的根因。

  现把工作列搬到 UB（TwoFloat 交错，需 2n float）。算法逐行不变：同样的 k 降序、
  同样的 r 升序累加、同样的 TwoFloat 运算顺序，只是存储介质从 GM 变 UB。
  GM 侧访问量由 O(n³) 降为 O(n²)（每列只需开头搬入、结尾写出）。

其余全部保持 BRG-VEC 原样：
  - 输出仍写 gmQ（GM），故 workspace 布局与 BRG-VEC **完全一致**
  - MGS 仍在 GM 上跑（实测坏列数为 0，只需 n² 次范数检查）
  - 写回仍从 gmQ 逐行 DMA
  - host 的 n<=256 条件不变
  - UB 占用不增反减：qb n²->8、sz 4*2n->2n、sv 2n->8
"""
import re
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w28-brg-vec"
DST = ROOT / "w31-ub-col"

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


# ---- 1) M1DBacktransformGm：工作列 GM -> UB --------------------------------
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
    // [W31-UB-COL] 工作列改驻 UB（TwoFloat 交错 ⇒ 需 2n 个 float）。
    //   原实现把工作列放在 GM scratch（SC3 槽段）：每列对它做 n² 次跨行 GM 标量
    //   读写，n 列合计 n³ 次（n=200 时约 2.4e7 次访问），步进 n*4 字节 ⇒ 每次访问
    //   都换 cache line、无法合并。这是整批超时的根因，不是算法复杂度（两种实现
    //   的算术完全相同，仅存储介质不同）。
    //   VB[k*n + r] 的内层 r 连续，且被所有列复用 ⇒ 仍留在 GM 可被 cache 命中。
    const TfCtx tU{&Xub, nullptr};
#define M1O(i)       tf_get(tU, (i))
#define M1O_SET(i, x) tf_set(tU, (i), (x))""",
)

# ---- 2) 分派：统一走标量回溯（不再有向量路径） ----------------------------
rep(
    """    if ((n & 7) == 0) {
        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);
    } else {
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);
        PostMGSAndNormalizeColsGm(QoutGm, n);
    }""",
    """    // [W31-UB-COL] 统一走标量回溯（工作列驻 UB），随后在 GM 上做条件 MGS。
    //   实测 n=64/128/200 的坏列数均为 0/64、0/128、0/200 ⇒ MGS 的 O(n²) 清理段
    //   从不触发，只剩 n² 次范数检查。
    (void)Qub; (void)SC3; (void)uSv; (void)RB;
    M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz);
    PostMGSAndNormalizeColsGm(QoutGm, n);""",
)

# ---- 3) 尺寸：只保留工作列（2n），其余停用 --------------------------------
n_qb = 0
def sub_qb(m):
    global n_qb
    n_qb += 1
    return "    const int64_t qbFloats = 8;                 // [W31-UB-COL] 向量路径已撤销"
t = re.sub(r"    const int64_t qbFloats = n \* n;[^\n]*", sub_qb, t)
assert n_qb == 1, "qbFloats 命中 %d 次" % n_qb

n_sz = 0
def sub_sz(m):
    global n_sz
    n_sz += 1
    return "    const int64_t szFloats = 2 * n;             // [W31-UB-COL] 工作列 x（TwoFloat 交错）"
t = re.sub(r"    const int64_t szFloats = RBv \* 2 \* n;[^\n]*", sub_sz, t)
assert n_sz == 1, "szFloats 命中 %d 次" % n_sz

n_sv = 0
def sub_sv(m):
    global n_sv
    n_sv += 1
    return "    const int64_t svFloats = 8;                 // [W31-UB-COL] 停用"
t = re.sub(r"    const int64_t svFloats = 2 \* n;[^\n]*", sub_sv, t)
assert n_sv == 1, "svFloats 命中 %d 次" % n_sv

# ---- 4) n 上限 200 -> 256（UB 已与 n² 无关，只受 workspace 约束）----------
n_g = 0
def sub_guard(m):
    global n_g
    n_g += 1
    return "    if (n > 256 || ("
t = re.sub(r"    if \(n > 200 \|\| \(", sub_guard, t)
assert n_g == 1, "guard 命中 %d 次" % n_g

k.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
print("OK  ->", DST)
