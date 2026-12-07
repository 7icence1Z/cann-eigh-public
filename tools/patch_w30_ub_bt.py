# -*- coding: utf-8 -*-
"""生成 w30-ub-bt：把 n>50 的回溯 + MGS 从 GM 标量搬到 UB。

相对 w29-scalar-bt 的改动（全部为存储介质迁移，不改变任何数值语义）：
  1. 新增 M1DBacktransformColsUb：与 M1DBacktransformGm 逐位等价，
     唯一差别是工作列 x 与输出 Q 落在 UB。
  2. 调用点：M1DBacktransformGm + PostMGSAndNormalizeColsGm
              -> M1DBacktransformColsUb + PostMGSAndNormalizeCols
  3. 尺寸：qbFloats 恢复 n²（n>50 时）；szFloats 改 2n（TwoFloat 交错）。
  4. n 上限 256 -> 200（n² UB 决定的物理上限，256 需列分块）。
  5. 写回：从 gmQ 改读 tQbV（省掉 GM 往返）。
  6. host：workspace 条件同步回 200。
"""
import re
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w29-scalar-bt"
DST = ROOT / "w30-ub-bt"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

NEW_FN = '''
// ============================================================================
// [W30-UB-BT] n>50 的回溯 + MGS 全部搬进 UB。
//
// 背景（实测推断）：原 M1DBacktransformGm 用 GM 标量逐元素访问，且读的是
//   ZB[r*n + col]——列方向，步进 n*4 字节（n=200 时 800B）。每一次访问都落在
//   不同 cache line 且完全无法合并，故 n³ 次跨行访问是 n=200 超时的根因，
//   而不是算法复杂度（复杂度两种实现相同）。
//
// 本实现与 M1DBacktransformGm **逐位等价**：同样的 k 降序、同样的 r 升序累加、
//   同样的 TwoFloat 运算顺序。唯一差别是存储介质：
//   - ZB 每列只在开头做一次 n 次跨行读（合计 n² 次，而非 n³ 次）
//   - VB[k*n + r] 内层 r 连续，且被所有列复用 ⇒ 可被 cache 命中
//   - Q 直接写进 UB，随后由 PostMGSAndNormalizeCols 就地处理
//     （该函数与 PostMGSAndNormalizeColsGm 的阈值 5e-5/1e-5/1e-6/1e-30
//      与 Kahan 累加完全一致，故数值不变）
//
// UB 需求：Qout 需 n² 个 float；Xub 需 2n 个 float（TwoFloat 交错布局）。
// ============================================================================
__aicore__ inline void M1DBacktransformColsUb(const TfCtx& tG, int64_t ZB, int64_t VB,
                                              int64_t TB, int64_t n,
                                              LocalTensor<float>& Qout,
                                              LocalTensor<float>& Xub) {
    const TfCtx tU{&Xub, nullptr};
    for (int64_t col = 0; col < n; ++col) {
        for (int64_t r = 0; r < n; ++r) tf_set(tU, r, tf_get(tG, ZB + r * n + col));
        for (int64_t k = n - 3; k >= 0; --k) {
            TwoFloat bta = tf_get(tG, TB + k);
            if (bta.hi == 0.0f) continue;
            const int64_t beg = k + 1;
            TwoFloat pr = tf_get(tU, beg);
            for (int64_t r = beg + 1; r < n; ++r)
                pr = tf_add(pr, tf_mul(tf_get(tG, VB + k * n + r), tf_get(tU, r)));
            pr = tf_mul(pr, bta);
            tf_set(tU, beg, tf_sub(tf_get(tU, beg), pr));
            for (int64_t r = beg + 1; r < n; ++r)
                tf_set(tU, r, tf_sub(tf_get(tU, r), tf_mul(tf_get(tG, VB + k * n + r), pr)));
        }
        for (int64_t r = 0; r < n; ++r) Qout.SetValue(r * n + col, tf_get(tU, r).hi);
    }
}
'''

k = DST / "linalg_eigh.cpp"
t = k.read_bytes().decode("utf-8").replace("\r\n", "\n")


def rep(old, new, cnt=1):
    global t
    got = t.count(old)
    assert got == cnt, "count=%d (want %d) for %r" % (got, cnt, old[:90])
    t = t.replace(old, new, cnt)


# ---- 1) 在 M1DBacktransformGm 之后插入新函数 -------------------------------
anchor = """        for (int64_t r = 0; r < n; ++r) QoutGm[r * n + col] = M1O(r).hi;
    }
#undef M1O
#undef M1O_SET
}
"""
rep(anchor, anchor + NEW_FN)

# ---- 2) 调用点 --------------------------------------------------------------
rep(
    """    M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);
    PostMGSAndNormalizeColsGm(QoutGm, n);""",
    """    // [W30-UB-BT] 回溯与 MGS 全在 UB 内完成（详见面函数注释）
    M1DBacktransformColsUb(t, ZB, VB, TB2, n, Qub, uSz);
    PostMGSAndNormalizeCols(Qub, n);""",
)

# ---- 3) 尺寸 ---------------------------------------------------------------
n_qb = 0
def sub_qb(m):
    global n_qb
    n_qb += 1
    return "    const int64_t qbFloats = (n <= 50) ? 8 : (n * n);   // [W30-UB-BT] 回溯输出 Q 驻 UB"
t = re.sub(r"    const int64_t qbFloats = 8;[^\n]*", sub_qb, t)
assert n_qb == 1, "qbFloats 命中 %d 次" % n_qb

n_sz = 0
def sub_sz(m):
    global n_sz
    n_sz += 1
    return "    const int64_t szFloats = (n <= 50) ? 8 : (2 * n);   // [W30-UB-BT] 工作列 x（交错）"
t = re.sub(r"    const int64_t szFloats = 8;[^\n]*", sub_sz, t)
assert n_sz == 1, "szFloats 命中 %d 次" % n_sz

# ---- 4) n 上限 256 -> 200 ---------------------------------------------------
n_g = 0
def sub_guard(m):
    global n_g
    n_g += 1
    return "    if (n > 200 || ("
t = re.sub(r"    if \(n > 256 \|\| \(", sub_guard, t)
assert n_g == 1, "guard 命中 %d 次" % n_g

# ---- 5) 写回改读 UB ---------------------------------------------------------
rep("                        Q.SetValue(c, gmQ[r * n + c]);",
    "                        Q.SetValue(c, tQbV.GetValue(r * n + c));   // [W30-UB-BT] 直接从 UB 取")

# 保持 CRLF，与仓库一致
k.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))

# ---- 6) host ---------------------------------------------------------------
h = DST / "op_host_linalg_eigh.cpp"
ht = h.read_bytes().decode("utf-8").replace("\r\n", "\n")
assert ht.count("tiling->n > 50 && tiling->n <= 256") == 1
ht = ht.replace("tiling->n > 50 && tiling->n <= 256", "tiling->n > 50 && tiling->n <= 200")
h.write_bytes(ht.replace("\n", "\r\n").encode("utf-8"))

print("OK  ->", DST)
