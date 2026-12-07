# -*- coding: utf-8 -*-
"""把 w82-gm512 里唯一那处 dlaed6/dlaed4 ETA 失败修复移植到 w77-safe-v2 副本（w84-dlaed6）。
只做两处文本替换，其余一字不动。"""
import io, sys

P = r"D:\cann2026\cann-eigh-w27\eigh\variants\w84-dlaed6\linalg_eigh.cpp"
src = io.open(P, encoding="utf-8").read()
orig_len = len(src)

# ---------------- site 1: 8-space indent ----------------
old1 = """        if (etainfo != 0) {                                   // ETA is None
            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
            infoOut = 1;
            return;
        }
        eta = tf_get(t, unitTmp + 7);
"""
new1 = """        if (etainfo != 0) {                                   // ETA is None
            // [w84] 原为「带 stale tau 直接返回 + INFO=1」（LAPACK dlaed4 的忠实翻译）。
            //   dlaed6 在一类数据上会求 ETA 失败（实测 n=128 merge、i=6、orgati=1、niter=2），
            //   带回来的 stale tau 让该世俗根偏离约 1.8e-3（远超 atol=1e-4），其余根全对。
            //   改为退回 LAPACK 自己的括号中点公式（与本函数 577–582 行的回退一致），
            //   继续一维搜索 ⇒ 仍收敛到正确根。
            //   只在 dlaed6 失败（etainfo != 0）时进入 ⇒ 正常数据逐位不变。
            eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)
                                : tf_mul_f(tf_sub(dltlb, tau), 0.5f);
        } else {
            eta = tf_get(t, unitTmp + 7);
        }
"""

# ---------------- site 2: 12-space indent ----------------
old2 = """            if (etainfo != 0) {
                dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
                infoOut = 1;
                return;
            }
            eta = tf_get(t, unitTmp + 7);
"""
new2 = """            if (etainfo != 0) {
                // [w84] 同上一处：dlaed6 失败时退回括号中点，不带着 stale tau 返回。
                eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)
                                    : tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            } else {
                eta = tf_get(t, unitTmp + 7);
            }
"""

for name, old, new in (("site1", old1, new1), ("site2", old2, new2)):
    c = src.count(old)
    print(name, "occurrences:", c)
    if c != 1:
        sys.exit("ABORT: expected exactly 1 occurrence of " + name)
    src = src.replace(old, new)

io.open(P, "w", encoding="utf-8", newline="\n").write(src)
print("written, len %d -> %d" % (orig_len, len(src)))
