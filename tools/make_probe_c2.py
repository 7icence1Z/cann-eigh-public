# -*- coding: utf-8 -*-
"""probe-c2：BRG-VEC + 给 GM 回溯函数增加一个 LocalTensor 引用参数（行为不变）。

用途：若 probe-c1 证明平台会重新编译被改动的 kernel，则本探针单独检验
「`LocalTensor<float>&` 作为下传参数」这一写法能否被平台编译器/运行期接受。
函数体仍完全走原 GM scratch 逻辑（XubProbe 只做 (void) 引用），所以：

  - n<=50 不进入该函数 ⇒ 理论上仍应 6/12
  - 返回 6/12 → 引用参数本身没问题，w32 的失败出在「把工作列真正读写到 UB」
  - 返回 12 个 `-` → 引用参数就是平台侧的禁区，w32/w31 的死因即此

这是 w32 与 BRG-VEC 差异中最小、最可独立检验的那一半。
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w28-brg-vec"
DST = ROOT / "probe-c2-refparam"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
raw = k.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
t = raw.replace("\r\n", "\n")


def rep(old, new, cnt=1):
    global t
    got = t.count(old)
    assert got == cnt, "count=%d (want %d) for %r" % (got, cnt, old[:80])
    t = t.replace(old, new, cnt)


# 1) 签名：加一个 LocalTensor 引用参数，放在 SC3 之前（SC3 有默认值，必须在最后）
rep(
    """__aicore__ inline void M1DBacktransformGm(const TfCtx& t, int64_t ZB, int64_t VB,
                                          int64_t TB, int64_t n, __gm__ float* QoutGm,
                                          int64_t SC3 = -1) {""",
    """__aicore__ inline void M1DBacktransformGm(const TfCtx& t, int64_t ZB, int64_t VB,
                                          int64_t TB, int64_t n, __gm__ float* QoutGm,
                                          LocalTensor<float>& XubProbe,
                                          int64_t SC3 = -1) {
    // [PROBE-C2] 仅验证 LocalTensor 引用参数能否过平台编译；函数体与原版完全一致。
    (void)XubProbe;""",
)

# 2) 调用点：把已有的 Qub 作为探针参数传入
rep(
    "        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);",
    "        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, Qub, SC3);",
)

k.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("OK ->", DST)
