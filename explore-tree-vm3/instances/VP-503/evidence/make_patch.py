#!/usr/bin/env python3
"""VP-503 J3: build the minimal port patch draft against the W16-V70-normV kernel.

Produces diff_draft.patch (<=3 hunks) and self-verifies it with `patch --dry-run -p1`.
Does NOT touch submit/ or code/ in the real tree: everything happens in /tmp.
"""
import os
import shutil
import subprocess
import sys

SRC = "/home/wzh/go/cannjudge/lstsq/work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp"
ROOT = "/tmp/vm3-VP-503-lapack-order/patch"
REL = "work/W23-V503-lapack-order/code/op_kernel/linalg_lstsq.cpp"
OUT = "/home/wzh/go/verimode3/instances/VP-503/evidence/diff_draft.patch"

# ---------------------------------------------------------------- blocks
B1_OLD = """            const float a0 = ubCol.GetValue(j);
            float ss = 0.0f, ssC = 0.0f;
            for (uint32_t i = j; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                tsum_add(ss, ssC, v * v);
            }
            const float nrm = sqrt(ss + ssC);
            const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
            const float v0 = a0 - alpha;
            float vtv = 0.0f, vtvC = 0.0f;
            tsum_add(vtv, vtvC, v0 * v0);
            for (uint32_t i = j + 1; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                tsum_add(vtv, vtvC, v * v);
            }
            vtv += vtvC;

            if (vtv > 0.0f) {
                // W16-V70: Householder 单位化 v_hat，替代旧式的 2/vtv 系数。
                //   vtv 极小时（a0≈0）旧式系数会溢出，使 w 失真、C[n-1] 算错。
                //   H = I - 2*v_hat*v_hat^T, v_hat = v/||v||, w = 2*(v_hat^T x)
                const float nv = sqrt(vtv);
                const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
                ubV.SetValue(j, v0 * invv);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    ubV.SetValue(i, ubCol.GetValue(i) * invv);
                }
"""

B1_NEW = """            const float a0 = ubCol.GetValue(j);
            // VP-503 g03-lapack-order：LAPACK dlarfg 朴素式，对齐 sgeqrf 的运算顺序。
            //   ss = ||A[j+1..m-1][j]||^2，普通 f32 顺序累加（去掉 tsum_add 补偿）
            //   beta = -sign(a0)*||.||，tau = (beta-a0)/beta，v 不单位化（v[0] 隐含为 1）
            float ss = 0.0f;
            for (uint32_t i = j + 1; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                ss += v * v;
            }
            float alpha = a0;                     // dlarfg 的 beta：写入对角
            float tau = 0.0f;
            if (ss > 0.0f) {
                const float mag = sqrt(a0 * a0 + ss);
                alpha = (a0 >= 0.0f) ? (-mag) : mag;
                tau = (alpha - a0) / alpha;
                const float scal = 1.0f / (a0 - alpha);
                ubV.SetValue(j, 1.0f);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    ubV.SetValue(i, ubCol.GetValue(i) * scal);
                }
            }

            if (tau != 0.0f) {
"""

B2_OLD = """                    const uint64_t colC = atBase + (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    float w = 0.0f, wC = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
                    }
                    w = 2.0f * (w + wC);
                    for (uint32_t i = j; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);
                    }
"""

B2_NEW = """                    const uint64_t colC = atBase + (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    // sdot 顺序（普通 f32 累加）+ saxpy 逐列：w = tau * (v^T x)
                    float w = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        w += ubV.GetValue(i) * ubC.GetValue(i);
                    }
                    w = tau * w;
                    for (uint32_t i = j; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);
                    }
"""

B3_OLD = """                    const uint64_t colC = btBase + (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    float w = 0.0f, wC = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
                    }
                    w = 2.0f * (w + wC);
                    for (uint32_t i = j; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);
                    }
"""

B3_NEW = """                    const uint64_t colC = btBase + (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    // 同 3a：sdot 顺序 + saxpy 逐列
                    float w = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        w += ubV.GetValue(i) * ubC.GetValue(i);
                    }
                    w = tau * w;
                    for (uint32_t i = j; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);
                    }
"""

DIAG_OLD = """            // 3c) 对角写 alpha（列内 i>j 保留 v 分量）
            ubCol.SetValue(j, alpha);"""
DIAG_NEW = """            // 3c) 对角写 beta（列内 i>j 保留 v 分量）
            ubCol.SetValue(j, beta);"""


def main():
    src = open(SRC, "r", encoding="utf-8").read()
    new = src
    for old, replacement in ((B1_OLD, B1_NEW), (B2_OLD, B2_NEW), (B3_OLD, B3_NEW)):
        n = new.count(old)
        if n != 1:
            print(f"[fatal] block occurs {n} times, expected 1:\n{old[:120]}")
            return 2
        new = new.replace(old, replacement)

    if os.path.isdir(ROOT):
        shutil.rmtree(ROOT)
    os.makedirs(os.path.join(ROOT, "a", "work/W23-V503-lapack-order/code/op_kernel"))
    os.makedirs(os.path.join(ROOT, "b", "work/W23-V503-lapack-order/code/op_kernel"))
    a_path = os.path.join(ROOT, "a", REL)
    b_path = os.path.join(ROOT, "b", REL)
    open(a_path, "w", encoding="utf-8").write(src)
    open(b_path, "w", encoding="utf-8").write(new)

    r = subprocess.run(
        ["diff", "-u", "--label", "a/" + REL, "--label", "b/" + REL,
         os.path.join(ROOT, "a", REL), os.path.join(ROOT, "b", REL)],
        capture_output=True, text=True)
    patch = r.stdout
    open(OUT, "w", encoding="utf-8").write(patch)
    hunks = sum(1 for l in patch.splitlines() if l.startswith("@@"))
    print(f"[out] {OUT}")
    print(f"[stat] hunks={hunks} added={sum(1 for l in patch.splitlines() if l.startswith('+') and not l.startswith('+++'))} "
          f"removed={sum(1 for l in patch.splitlines() if l.startswith('-') and not l.startswith('---'))}")

    # verify the patch applies cleanly (dry run) on a pristine tree
    ver = os.path.join(ROOT, "verify")
    if os.path.isdir(ver):
        shutil.rmtree(ver)
    shutil.copytree(os.path.join(ROOT, "a"), ver)
    chk = subprocess.run(["patch", "-p1", "--dry-run", "-i", OUT], cwd=ver,
                         capture_output=True, text=True)
    print("[verify] patch -p1 --dry-run rc=%d\n%s%s" % (chk.returncode, chk.stdout, chk.stderr))
    if chk.returncode != 0:
        return 3
    # real apply, then count remaining tsum_add / 2.0f usages inside the QR loop
    apl = subprocess.run(["patch", "-p1", "-i", OUT], cwd=ver, capture_output=True, text=True)
    print("[verify] patch -p1 rc=%d %s" % (apl.returncode, apl.stdout.strip()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
