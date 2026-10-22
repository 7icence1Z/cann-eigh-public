#!/usr/bin/env python3
"""VP-605 / W33 B2：Householder tau/beta/denom 双字化 patch。

用法：
    python3 b2_patch_twofloat.py <目标 code 目录>          # 原地打补丁
    python3 b2_patch_twofloat.py <目标 code 目录> --check   # 只检查锚点

设计约束（判据 3）：所有改动必须落在 QR 列循环内（基线行号 272–378），
因此不新增任何模块级函数/原语，全部用基线已有的 tsum_add(TwoSum) 与
tsum_mul(Dekker TwoProduct, Veltkamp split) 在现场拼出双字运算。
"""
import sys
import io

QR_LO, QR_HI = 269, 380  # QR 列循环所在行区间（基线 271 注释 / 379 P4 QR）

OLD_DLARFG = """            const float a0 = ubCol.GetValue(j);
            float ss = 0.0f, ssC = 0.0f;
            for (uint32_t i = j + 1u; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                tsum_mul(ss, ssC, v, v);
            }
            const float xnorm = sqrt(ss + ssC);
            const float beta = ((a0 >= 0.0f) ? -1.0f : 1.0f) * dlapy2(a0, xnorm);
            const float tau = (beta != 0.0f) ? ((beta - a0) / beta) : 0.0f;
            const float denom = a0 - beta;

            if (tau != 0.0f && denom != 0.0f) {
                ubV.SetValue(j, 1.0f);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    ubV.SetValue(i, ubCol.GetValue(i) / denom);
                }
"""

NEW_DLARFG = """            const float a0 = ubCol.GetValue(j);
            float ss = 0.0f, ssC = 0.0f;
            for (uint32_t i = j + 1u; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                tsum_mul(ss, ssC, v, v);
            }
            // [W33-V605 / B2] dlarfg 段双字化：xnorm/beta/tau/denom 全部以 (hi, lo) 表示并参与
            //   后续 v 与 w 的计算。只用基线已有的 tsum_add(TwoSum)/tsum_mul(Dekker TwoProduct)。
            //   xnorm：ss+ssC 用 TwoSum 保住补偿位，sqrt 后按一阶牛顿修正得到 lo。
            float xnS = ss, xnSE = 0.0f;
            tsum_add(xnS, xnSE, ssC);                        // xnS + xnSE == ss + ssC（精确）
            const float xnH = sqrt(xnS);
            const float xnL = (xnS > 0.0f) ? (xnSE / (2.0f * xnH)) : 0.0f;
            // beta = sign * dlapy2(a0, xnorm)：沿用同一缩放公式，但把 hi 步的 round-off 收进 lo
            const float ax0 = (a0 >= 0.0f) ? a0 : -a0;
            float bmH = 0.0f, bmL = 0.0f;
            if (xnH == 0.0f) {
                bmH = ax0;
            } else {
                const bool a0Big = (ax0 > xnH);
                const float wMag = a0Big ? ax0 : xnH;
                const float zMag = a0Big ? xnH : ax0;
                const float rQ = zMag / wMag;
                float prP = 0.0f, prE = 0.0f;
                tsum_mul(prP, prE, rQ, wMag);                // rQ*wMag 精确 == prP + prE
                const float rQE = ((zMag - prP) - prE) / wMag;   // 残差商：r = rQ + rQE
                float sqP = 0.0f, sqE = 0.0f;
                tsum_mul(sqP, sqE, rQ, rQ);                  // rQ^2 精确 == sqP + sqE
                float s1H = 1.0f, s1E = 0.0f;
                tsum_add(s1H, s1E, sqP);                     // 1 + rQ^2 精确到 (s1H, s1E)
                s1E += sqE + 2.0f * rQ * rQE;                // 二阶交叉项
                const float srtH = sqrt(s1H);
                const float srtL = (s1H > 0.0f) ? (s1E / (2.0f * srtH)) : 0.0f;
                tsum_mul(bmH, bmL, wMag, srtH);              // wMag*srtH 精确 == bmH + bmL
                bmL += wMag * srtL;                          // + 一阶 lo
            }
            if (xnH != 0.0f && bmH != 0.0f) { bmL += (xnH / bmH) * xnL; }  // dβ/dx = x/β 传播 xnorm.lo
            const float bsgn = (a0 >= 0.0f) ? -1.0f : 1.0f;
            const float betaH = bsgn * bmH;
            const float betaL = bsgn * bmL;
            // tau = (beta - a0)/beta 双字：分子 TwoSum 精确，商再用 TwoProduct 收残差
            float tauH = 0.0f, tauL = 0.0f;
            if (betaH != 0.0f) {
                float numH = betaH, numE = 0.0f;
                tsum_add(numH, numE, -a0);                   // betaH - a0 精确 == numH + numE
                tauH = numH / betaH;
                float qtP = 0.0f, qtE = 0.0f;
                tsum_mul(qtP, qtE, tauH, betaH);             // tauH*betaH 精确 == qtP + qtE
                tauL = (((numH - qtP) - qtE) / betaH) + (numE / betaH);
            }
            // denom = a0 - beta 双字
            float dnH = a0, dnE = 0.0f;
            tsum_add(dnH, dnE, -betaH);
            dnE -= betaL;
            const float beta = betaH;
            const float tau = tauH;
            const float denom = dnH;

            if (tau != 0.0f && denom != 0.0f) {
                ubV.SetValue(j, 1.0f);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    // v = col/denom：单字商的残差 + denom.lo 的一阶修正后再舍入
                    const float vv = ubCol.GetValue(i);
                    const float vQ = vv / dnH;
                    float vpP = 0.0f, vpE = 0.0f;
                    tsum_mul(vpP, vpE, vQ, dnH);             // vQ*dnH 精确 == vpP + vpE
                    const float vQL = (((vv - vpP) - vpE) / dnH) - vQ * (dnE / dnH);
                    ubV.SetValue(i, vQ + vQL);
                }
"""

OLD_W_VEC = """                        w = tau * ubRed.GetValue(0);"""

NEW_W_VEC = """                        // [W33-V605 / B2] tau 的 lo 位参与 w
                        const float redSum = ubRed.GetValue(0);
                        w = tau * redSum + tauL * redSum;"""

OLD_W_A = """                        for (uint32_t i = j; i < mA; ++i) {
                            tsum_mul(w, wC, ubV.GetValue(i), ubC.GetValue(i));
                        }
                        w = tau * (w + wC);"""

NEW_W_A = """                        for (uint32_t i = j; i < mA; ++i) {
                            tsum_mul(w, wC, ubV.GetValue(i), ubC.GetValue(i));
                        }
                        // [W33-V605 / B2] 点积的双字和与 tau 的双字一起参与 w
                        float wSumH = w, wSumE = 0.0f;
                        tsum_add(wSumH, wSumE, wC);
                        w = (tau * wSumH + tauL * wSumH) + tau * wSumE;"""

OLD_W_B = """                    for (uint32_t i = j; i < mA; ++i) {
                        tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
                    }
                    w = tau * (w + wC);"""

NEW_W_B = """                    for (uint32_t i = j; i < mA; ++i) {
                        tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
                    }
                    // [W33-V605 / B2] 点积的双字和与 tau 的双字一起参与 w
                    float wSumH = w, wSumE = 0.0f;
                    tsum_add(wSumH, wSumE, wC);
                    w = (tau * wSumH + tauL * wSumH) + tau * wSumE;"""

REPL = [
    ("dlarfg xnorm/beta/tau/denom 双字化 + v 除法双字化", OLD_DLARFG, NEW_DLARFG),
    ("向量化分支 w = tau*ReduceSum", OLD_W_VEC, NEW_W_VEC),
    ("标量 A 分支 w = tau*(w+wC)", OLD_W_A, NEW_W_A),
    ("标量 B 分支 w = tau*(w+wC)", OLD_W_B, NEW_W_B),
]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    if path.endswith(".py") or not path:
        raise SystemExit("目标必须是 code 目录，不是文件")
    src_path = path.rstrip("/") + "/op_kernel/linalg_lstsq.cpp"
    with io.open(src_path, encoding="utf-8") as f:
        text = f.read()

    for name, old, _new in REPL:
        cnt = text.count(old)
        if cnt != 1:
            raise SystemExit("[fatal] 锚点不唯一/缺失：%s（命中 %d 次）\n---\n%s" % (name, cnt, old[:200]))

    new_text = text
    for name, old, new in REPL:
        new_text = new_text.replace(old, new)

    # 判据 3 的静态自检：所有被改动的行必须落在 QR 列循环内
    old_lines = text.split("\n")
    new_lines = new_text.split("\n")
    import difflib
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    touched = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        touched.append((tag, i1 + 1, i2, j1 + 1, j2))
    # base 侧：改动必须落在 base 的 QR 列循环行区间内
    bad = [t for t in touched if not (QR_LO <= t[1] and t[2] <= QR_HI)]
    # new 侧：按新行号定位 QR 列循环的首尾（注释行 / P4 打印行），改动必须严格夹在中间
    hdr = "// ---------- 3) Householder QR ----------"
    tail = "AscendC::PRINTF(\"P4 QR ok"
    nh = [k for k, l in enumerate(new_lines, 1) if hdr in l]
    nt = [k for k, l in enumerate(new_lines, 1) if tail in l]
    if len(nh) != 1 or len(nt) != 1:
        raise SystemExit("[fatal] new 侧 QR 边界定位失败：hdr=%r tail=%r" % (nh, nt))
    bad += [t for t in touched if not (nh[0] < t[3] and t[4] < nt[0])]
    print("changed hunks (base_lo, base_hi, new_lo, new_hi):")
    for t in touched:
        print("   %-8s base %d-%d  new %d-%d" % (t[0], t[1], t[2], t[3], t[4]))
    print("QR 列循环区间 = base L%d..L%d / new L%d..L%d" % (QR_LO, QR_HI, nh[0], nt[0]))
    if bad:
        raise SystemExit("[fatal] 有改动落在 QR 列循环外：%r" % (bad,))

    if "--check" in sys.argv:
        print("[check] 锚点与 diff 范围均 OK，未写盘")
        return 0
    with io.open(src_path, "w", encoding="utf-8") as f:
        f.write(new_text)
    print("[patch] 已写 %s" % src_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
