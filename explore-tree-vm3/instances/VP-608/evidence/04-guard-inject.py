#!/usr/bin/env python3
# [W33 / VP-608 / B3] kernel 级守卫注入自测：把已生成的变体再拷一份，在段0 后强制 ubS[0]=NaN，
# 并在段1b / 段4 打印守卫分支的结果，证明 AIV 代码里「位掩码判定 ⇒ 取 1.0f」不是空转（只在 /tmp 副本，产物不提交）。
# 用法： python3 04-guard-inject.py <已生成变体目录 /tmp/vm3-VP-608>  → 写 <dst>
import os
import shutil
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vm3-VP-608"
dst = "/tmp/vm3-VP-608-guardtest"
if os.path.isdir(dst):
    shutil.rmtree(dst)
shutil.copytree(src, dst)
p = os.path.join(dst, "code", "op_kernel", "linalg_lstsq.cpp")
t = open(p, encoding="utf-8").read()


def sub(old, new, tag):
    global t
    assert t.count(old) == 1, f"{tag}: {t.count(old)}"
    t = t.replace(old, new)
    print("[ok]", tag)


# 段 0 结束后注入 NaN，并打印守卫判定
sub(
    """        // ---------- 1) 转置 A -> AT ----------""",
    """        // [GUARD-TEST 仅 /tmp 副本] 段 0 后把 s_0 强行置 NaN，验证段 1b / 段 4 的位掩码守卫进入情况
        ubS.SetValue(0, __builtin_nanf(""));
        AscendC::PRINTF("[guardtest] injected s0=nan nonfinite=%d\\n", (int32_t)f32_nonfinite(ubS.GetValue(0)));
        // ---------- 1) 转置 A -> AT ----------""",
    "段0 注入 NaN",
)
# 段 1b：c==0 打印守卫后的 inv
sub(
    """            const uint64_t colA = atBase + (uint64_t)c * mMp;
            AscendC::DataCopyPad(ubCol, mWs[colA], cpColSc, pad0);""",
    """            if (c == 0u) {
                AscendC::PRINTF("[guardtest] seg1b c=0 sj=%d inv=%d invLo=%d\\n",
                                (int32_t)(sj * 1e6f), (int32_t)(inv * 1e6f), (int32_t)(invLo * 1e12f));
            }
            const uint64_t colA = atBase + (uint64_t)c * mMp;
            AscendC::DataCopyPad(ubCol, mWs[colA], cpColSc, pad0);""",
    "段1b 打印",
)
# 段 4：i==0 && c==0 打印
sub(
    """                const float xv = ubX.GetValue(i);
                ubSol.SetValue((uint64_t)i * mK + c, xv * invS + xv * invSLo);""",
    """                if (c == 0u && i == 0u) {
                    AscendC::PRINTF("[guardtest] seg4 c=0 i=0 si=%d invS=%d invSLo=%d\\n",
                                    (int32_t)(si * 1e6f), (int32_t)(invS * 1e6f), (int32_t)(invSLo * 1e12f));
                }
                const float xv = ubX.GetValue(i);
                ubSol.SetValue((uint64_t)i * mK + c, xv * invS + xv * invSLo);""",
    "段4 打印",
)
open(p, "w", encoding="utf-8").write(t)
print("[done]", p)
