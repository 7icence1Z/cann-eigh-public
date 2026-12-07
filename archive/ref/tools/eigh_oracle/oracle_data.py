# -*- coding: utf-8 -*-
"""oracle_data.py —— 测试数据生成 + 12 格形状表（**必须与 judge.py 同源**）。

本文件有两块内容，来源不同，都在下面逐段标了出处：

  A. `make_A()` —— **逐行照抄** `D:\\cann2026\\tools\\hostsim\\judge.py:33-72`。
     oracle 与判题必须看到**同一份数据**，否则"本地过了云上不过"永远说不清。
     照抄的科学性由 `check_same_source()` 兜底：若 judge.py 在机器上可读，
     就直接 import 它跑一遍，逐位（bit-for-bit）比对 A_in / A_eff。

  B. 12 格形状表 —— **修正过**的版本。
     `judge.py:126-127` 与 `run.py:55-59` 的 batch 列是错的：
         n=64  batch 1 → **4**（否则 D=4096，而平台实测 D=16384，差 4 倍）
         n=200 batch 2 → **3**（否则 D=80000，而平台实测 D=120000，差 1.5 倍）
     推导见 `D:\\cann2026\\ref\\research\\W571_JUDGE_PROTOCOL.md:209-216`
     （D = batch·n² 反解）。oracle **一律用修正表**；runner 那边错表不影响正确性
     判定（它只是把 batch 开小了，见 W571x_HOSTSIM_ORACLE.md §5）。

⚠️ 关于 family='garbage'：`judge.py:13` 的 docstring 里列了 `garbage`，
   但 `make_A()`（行 60-61）会直接 `raise ValueError`。即那条 usage 是**跑不通的**。
   本文件只实现真正存在的 5 个族，遇到未知族给出可操作的报错。
"""
from __future__ import annotations

import numpy as np

FAMILIES = ("random", "cluster", "tight", "laplacian", "scaled")
FAMILIES_DOC = {
    "random":    "B+Bᵀ，标准随机对称阵（谱间距 O(1)）",
    "cluster":   "正交相似 diag，间隔下限 1e-4·2.5 —— 题面保证的紧聚类",
    "tight":     "同上但间隔 1e-6·2.5，比题面狠 100× —— 最容易触发简并/重根问题",
    "laplacian": "加权图拉普拉斯（行和为零 ⇒ 最小特征值 0，且可能重根）",
    "scaled":    "random 的 1e3 倍 —— 大数值量级（重建/容差都要重新验）",
}

# ---------------------------------------------------------------------------
# A. 数据族生成（照抄 judge.py:33-72，行号见每段注释）
# ---------------------------------------------------------------------------

def make_A(n, family, uplo, seed, garbage=1e6):
    """返回 (A_input(float32, 未选中三角填垃圾), A_eff(float64))

    *** 与 judge.py:33-72 逐行一致，不要"顺手优化" ***
    注意 A_eff 是由 **float32 的 A_in** 重新镜像出来的，所以 golden 必须分解
    A_eff（fp32 数据），不能分解 fp64 的原始 A —— 否则基准值本身就和判题不同。
    """
    rng = np.random.default_rng(seed)                       # judge.py:35
    if family == "random":                                  # judge.py:36-38
        B = rng.standard_normal((n, n))
        A = B + B.T
    elif family == "cluster":                               # judge.py:39-45
        # 题面保证的最小间隔：1e-4·‖A‖₂
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-4 * 2.5)
        A = (Q * d) @ Q.T
    elif family == "tight":                                 # judge.py:46-51
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-6 * 2.5)
        A = (Q * d) @ Q.T
    elif family == "laplacian":                             # judge.py:52-56
        W = rng.uniform(0.1, 1.0, (n, n))
        W = np.triu(W, 1)
        W = W + W.T
        A = np.diag(W.sum(1)) - W
    elif family == "scaled":                                # judge.py:57-59
        B = rng.standard_normal((n, n))
        A = (B + B.T) * 1e3
    else:
        raise ValueError("未知 family %r；可用: %s"
                         "（注意 judge.py 的 docstring 提到过 'garbage'，"
                         "但 make_A 里并没有实现，传进来会 ValueError）"
                         % (family, ", ".join(FAMILIES)))

    Ai = A.astype(np.float32)                               # judge.py:62
    Ai = np.tril(Ai) + np.tril(Ai, -1).T        # 先给一个严格对称的合法矩阵 (judge.py:63)
    if uplo == 0:                               # 'L'：上三角填垃圾 (judge.py:64-67)
        A_in = Ai.astype(np.float32).copy()
        A_in[np.triu_indices(n, 1)] = garbage
        A_eff = np.tril(A_in) + np.tril(A_in, -1).T
    else:                                       # 'U'：下三角填垃圾 (judge.py:68-71)
        A_in = Ai.astype(np.float32).copy()
        A_in[np.tril_indices(n, -1)] = garbage
        A_eff = np.triu(A_in) + np.triu(A_in, 1).T
    return A_in.astype(np.float32), A_eff.astype(np.float64)


def batch_mats(A_in, batch):
    """judge.py:97 `np.repeat(A_in[None,:,:], batch, axis=0)` —— 同一份 A 复制 batch 份。"""
    return np.repeat(np.asarray(A_in, np.float32)[None, :, :], int(batch), axis=0)


def a_eff_from_input(A_in, uplo):
    """把「半存 + 垃圾」的输入还原成 kernel 该看到的完整对称阵。

    UPLO='L'(uplo=0)：只有下三角有效 ⇒ A_eff = tril + tril(-1)ᵀ
    UPLO='U'(uplo=1)：只有上三角有效 ⇒ A_eff = triu + triu(+1)ᵀ
    **不做这一步，残差会到 2.19 量级**（垃圾 1e6 直接把矩阵污染掉）。
    """
    A = np.asarray(A_in, dtype=np.float64)
    if uplo == 0:
        return np.tril(A) + np.tril(A, -1).T
    return np.triu(A) + np.triu(A, 1).T


# ---------------------------------------------------------------------------
# B. 12 格形状表（修正版）
# ---------------------------------------------------------------------------

# 每个形状的 (n, batch)。**修正后的正确值**。D = batch·n² 见 SHAPE_D。
SHAPES = [(16, 1), (64, 4), (256, 4), (15, 1), (50, 3), (200, 3)]

# judge.py:126-127 / run.py:56-58 里的错表（仅供对照显示，绝不用于生成）
SHAPES_BUGGY = [(16, 1), (64, 1), (256, 4), (15, 1), (50, 3), (200, 2)]

# 12 个判题格：tc 编号与 uplo 交错顺序**照抄 run.py:55-59**，只把 batch 换成修正值。
# (tc, n, batch, uplo)   uplo: 0='L'(下三角有效，上三角是垃圾)  1='U'
CASES = [
    (1,  16, 1, 0), (2,  64, 4, 1), (3, 256, 4, 0), (4,  15, 1, 0),
    (5,  50, 3, 0), (6, 200, 3, 1), (7,  16, 1, 1), (8,  64, 4, 0),
    (9, 256, 4, 1), (10, 15, 1, 1), (11, 50, 3, 1), (12, 200, 3, 0),
]


def D_of(n, batch):
    """判分分母 D = batch·n²（W571_JUDGE_PROTOCOL.md:127）。"""
    return int(batch) * int(n) * int(n)


def cell_name(tc, n, batch, uplo, family):
    """golden 文件名的唯一约定（compare.py / selftest.py 都依赖它）。"""
    return "tc%02d_n%03d_b%d_u%d_%s" % (tc, n, batch, uplo, family)


def select_cells(shapes="all", tc_filter=None):
    """--shapes all | '16,64,256' | 'tc:1,2,9'  → CASES 子集。"""
    cases = list(CASES)
    if tc_filter:
        want = {int(t) for t in str(tc_filter).replace("tc:", "").split(",") if t.strip()}
        cases = [c for c in cases if c[0] in want]
    if shapes in (None, "all", ""):
        return cases
    want_n = {int(x) for x in str(shapes).replace("n=", "").split(",") if x.strip()}
    return [c for c in cases if c[1] in want_n]


# ---------------------------------------------------------------------------
# C. 与 judge.py 的逐位同源自检
# ---------------------------------------------------------------------------

def load_judge_module():
    """只读地 import judge.py；拿不到就返回 None（oracle 仍可独立工作）。"""
    import importlib.util
    import sys
    from pathlib import Path
    p = Path(r"D:\cann2026\tools\hostsim\judge.py")
    if not p.exists():
        return None, "找不到 %s" % p
    try:
        if str(p.parent) not in sys.path:
            sys.path.insert(0, str(p.parent))
        spec = importlib.util.spec_from_file_location("_hostsim_judge_ro", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)          # 只执行模块级定义，不跑 main()
        return mod, ""
    except Exception as e:                    # noqa: BLE001
        return None, "%s: %s" % (type(e).__name__, e)


def check_same_source(ns=(16, 15, 64, 200), fams=FAMILIES, seeds=(12345,), verbose=True):
    """逐位比对：本文件的 make_A 与 judge.py:33-72 是否产出**完全相同**的字节。

    返回 (ok, msg)。ok=True 才算「同源」；任何一处不同都打印第一个差异位置。
    """
    judge, err = load_judge_module()
    if judge is None:
        msg = "judge.py 不可用（%s）⇒ 无法逐位自检，只能靠注释里的照抄对照" % err
        if verbose:
            print("[同源自检] " + msg)
        return None, msg
    bad = 0
    for seed in seeds:
        for n in ns:
            for fam in fams:
                for uplo in (0, 1):
                    a1, e1 = make_A(n, fam, uplo, seed)
                    a2, e2 = judge.make_A(n, fam, uplo, seed)
                    same_in = (a1.dtype == a2.dtype and a1.shape == a2.shape
                               and np.array_equal(a1.view(np.uint32), a2.view(np.uint32)))
                    same_eff = np.array_equal(e1, e2)
                    if not (same_in and same_eff):
                        bad += 1
                        if verbose:
                            fi = (np.argwhere(a1.view(np.uint32) != a2.view(np.uint32))[:1]
                                  if a1.shape == a2.shape else "shape %s vs %s"
                                  % (a1.shape, a2.shape))
                            print("[同源自检] ✗ n=%d fam=%s uplo=%d seed=%d  "
                                  "A_in 相同=%s A_eff 相同=%s 首个差异=%s"
                                  % (n, fam, uplo, seed, same_in, same_eff, fi))
    ncase = len(seeds) * len(ns) * len(fams) * 2
    ok = (bad == 0)
    msg = ("%d/%d 组逐位相同（A_in 按 uint32 位型比较、A_eff 逐元素 ==）"
           % (ncase - bad, ncase))
    if verbose:
        print("[同源自检] %s %s  ← 对照对象 %s" % ("✓" if ok else "✗", msg, judge.__file__))
    return ok, msg


def shape_table_text():
    """打印修正表 vs 错表，并给出 D 的差异。"""
    lines = []
    lines.append("%-4s %-14s %-14s %-12s %-12s %s"
                 % ("n", "正确(batch)", "错表(batch)", "D 正确", "D 错表", "差"))
    for (n, b_ok), (n2, b_bad) in zip(SHAPES, SHAPES_BUGGY):
        assert n == n2
        d_ok, d_bad = D_of(n, b_ok), D_of(n, b_bad)
        lines.append("%-4d %-14d %-14d %-12d %-12d %s"
                     % (n, b_ok, b_bad, d_ok, d_bad,
                        "—" if d_ok == d_bad else "×%.4g" % (d_ok / d_bad)))
    return "\n".join(lines)


if __name__ == "__main__":
    import io
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    print("12 格（修正表）：")
    for tc, n, b, u in CASES:
        print("  tc%02d  n=%3d  batch=%d  uplo=%s  D=%d"
              % (tc, n, b, "L" if u == 0 else "U", D_of(n, b)))
    print("\n" + shape_table_text())
    print()
    check_same_source()
