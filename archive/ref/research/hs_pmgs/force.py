# -*- coding: utf-8 -*-
"""force.py -- 强制点亮 MGS 分支，实测它的 GM 标量代价上限（成本侧，不是判题数据）。

做法：把两个 5e-5 闸门换成 > -1.0f（对任何有限 normSq 恒真，NaN 仍走 continue，
语义与 :6493 一致），把 1e-5 的校正闸门也换成 > -1.0f ⇒ 每一列、每一个 k 都做满。
这只是**成本测量**，输出不再是对角化结果；文件清楚标注非提交版。
"""
import hashlib
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import k2lib as K
import pmgs_probe as P

SRC = HERE / "var_probe"          # 从探针版派生 ⇒ 自带计数器（探针版本身与 var_orig 逐位一致）
DST = HERE / "var_force"
FILES = ["linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"]

SUBS = [
    ("if (EighAbsF(normSq - 1.0f) > 5e-5f) {",
     "if (EighAbsF(normSq - 1.0f) > W571Y_FORCE_T) {"),
    ("if (EighAbsF(dot) > 1e-5f) {",
     "if (EighAbsF(dot) > W571Y_FORCE_T) {"),
]


def make():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir()
    for f in FILES:
        shutil.copy2(SRC / f, DST / f)
    txt = (SRC / "linalg_eigh.cpp").read_text(encoding="utf-8")
    for old, new in SUBS:
        c = txt.count(old)
        print("  锚点 %r 命中 %d 次" % (old[:44], c))
        assert c == 2, c
        txt = txt.replace(old, new)
    # 编译期阈值：-1.0f ⇒ 恒真
    txt = txt.replace("__aicore__ inline float EighAbsF(float x)",
                      "#ifndef W571Y_FORCE_T\n#define W571Y_FORCE_T (-1.0f)\n#endif\n"
                      "__aicore__ inline float EighAbsF(float x)", 1)
    (DST / "linalg_eigh.cpp").write_text(txt, encoding="utf-8")
    m = hashlib.md5((DST / "linalg_eigh.cpp").read_bytes()).hexdigest()
    print("var_force md5 = %s （强制点亮，非提交版）" % m)
    return m


def analytic(n, ncol_trig, ncol_norm):
    """按 :6496-6512 的逐行 GM 访问数算成本（全部纠正都做满）。"""
    rd = n * n                                   # EighKahanNormSqGm 无条件
    wr = 0
    rd += n * ncol_trig                          # :6514 重算
    rd += 2 * n * (ncol_trig * (ncol_trig - 1) // 2)   # :6500 dot 2 读/i
    rd += 2 * n * (ncol_trig * (ncol_trig - 1) // 2)   # :6510 更新 2 读/i
    wr += n * (ncol_trig * (ncol_trig - 1) // 2)       # :6510 更新 1 写/i
    rd += n * ncol_norm                          # :6520 归一 1 读/i
    wr += n * ncol_norm                          # :6520 归一 1 写/i
    return rd, wr


def main():
    global MPI
    mf = make()
    EO = P.build(HERE / "var_orig")
    EP = P.build(HERE / "var_probe")
    EF = P.build(HERE / "var_force")
    print("原版 md5 = %s" % hashlib.md5((HERE / "var_orig" / "linalg_eigh.cpp").read_bytes()).hexdigest())
    print("探针 md5 = %s" % hashlib.md5((HERE / "var_probe" / "linalg_eigh.cpp").read_bytes()).hexdigest())
    print("强制 md5 = %s" % mf)
    n, batch = 256, 4
    A, _ = P.make_batch("random", n, 5000, batch)
    _, W0, V0, e0, d0 = P.run(EO, A, 0)
    _, W1, V1, e1, d1 = P.run(EP, A, 0)
    _, W2, V2, e2, d2 = P.run(EF, A, 0)
    g1, g2 = P.agg(P.probe(e1)), P.agg(P.probe(e2))
    print("")
    print("n=%d batch=%d random seed=5000" % (n, batch))
    print("  原版    : %.2fs  orth=%.3e" % (d0, P.orth_of(V0, n)))
    print("  探针版  : %.2fs  orth=%.3e  mgsCol=%d GM读=%d GM写=%d"
          % (d1, P.orth_of(V1, n), g1["mgsCol"], g1["gmRead"], g1["gmWrite"]))
    print("  强制点亮: %.2fs  orth=%.3e  mgsCol=%d MGS_k=%d 校正=%d GM读=%d GM写=%d"
          % (d2, P.orth_of(V2, n), g2["mgsCol"], g2["mgsK"], g2["mgsDot"],
             g2["gmRead"], g2["gmWrite"]))
    tr, tw = g2["gmRead"] - g1["gmRead"], g2["gmWrite"] - g1["gmWrite"]
    print("  ⇒ 全触发带来的增量：读 +%d  写 +%d  合计 +%d  (= %.2f M)"
          % (tr, tw, tr + tw, (tr + tw) / 1e6))
    print("  ⇒ 基线（MGS 不触发）PostMGS 全量：读 %d 写 %d 合计 %d (= %.3f M)"
          % (g1["gmRead"], g1["gmWrite"], g1["gmRead"] + g1["gmWrite"],
             (g1["gmRead"] + g1["gmWrite"]) / 1e6))
    rd, wr = analytic(n, n, n)
    print("  [公式] 每矩阵 n² 读 + 2n²(n-1) 读 + n²(n-1)/2 写 + n² 读 + n² 写")
    print("         = 读 %d 写 %d（×%d 矩阵 = 读 %d 写 %d，合计 %.2f M）"
          % (rd, wr, batch, rd * batch, wr * batch, (rd + wr) * batch / 1e6))
    print("         实测全量 = 读 %d 写 %d" % (g2["gmRead"], g2["gmWrite"]))
    print("  逐位：强制版 vs 原版 V 相同 = %s（应 False，因为强制改了数值）"
          % K.bits_equal(V0, V2)[0])
    # 单列触发的最坏增量：只有最后一列 j=n-1 触发，且所有 dot 都做满
    j = n - 1
    r1 = 2 * n * j + 2 * n * j + n + n   # dot 2n/j 次 + 更新 2n/j 次 + 重算 n + 归一 n
    w1 = n * j + n                       # 更新 n/j 次 + 归一 n
    print("  [公式] 只有最后 1 列触发（dot 全做满）的增量：读 +%d 写 +%d 合计 +%d"
          % (r1, w1, r1 + w1))
    print("  [公式] 若 4 个矩阵各只有 1 列触发：合计 +%d（= %.2f M，相对 5.447M 的 +%.1f%%）"
          % ((r1 + w1) * batch, (r1 + w1) * batch / 1e6,
             100.0 * (r1 + w1) * batch / 5447388.0))


if __name__ == "__main__":
    main()
