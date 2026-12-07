#!/usr/bin/env python3
"""建 sizebug 工作区：拷贝 host / 变体，生成 var_FIXMA。只写 ref\research\sizebug\ 之下。"""
import hashlib, shutil, sys
from pathlib import Path

HERE = Path(r"D:\cann2026\ref\research\sizebug")
W571 = Path(r"D:\cann2026\ref\research\w571y_hostsim")
MTHOST = Path(r"D:\cann2026\ref\research\w571y_hostsim\.cache\b_e88e4f976228\hostmt571y.cpp")


def md5(b):
    return hashlib.md5(b).hexdigest()


HERE.mkdir(parents=True, exist_ok=True)
for d in ("cache", "scratch", "logs", "var_orig", "var_FIXM", "var_FIXMA"):
    (HERE / d).mkdir(exist_ok=True)

# ---- hosts ---------------------------------------------------------------
shutil.copyfile(W571 / "host571y.cpp", HERE / "host_st.cpp")
shutil.copyfile(MTHOST, HERE / "host_mt.cpp")
print("host_st.cpp", len((HERE / "host_st.cpp").read_bytes()), md5((HERE / "host_st.cpp").read_bytes()))
print("host_mt.cpp", len((HERE / "host_mt.cpp").read_bytes()), md5((HERE / "host_mt.cpp").read_bytes()))

# ---- variants ------------------------------------------------------------
SUF = ("linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h")
for name in ("var_orig", "var_FIXM"):
    for f in SUF:
        shutil.copyfile(W571 / name / f, HERE / name / f)

orig = (HERE / "var_orig" / "linalg_eigh.cpp").read_bytes()
print("var_orig   bytes", len(orig), "md5", md5(orig))

fixm = (HERE / "var_FIXM" / "linalg_eigh.cpp").read_bytes()
print("var_FIXM   bytes", len(fixm), "md5", md5(fixm))
d = [i for i in range(min(len(orig), len(fixm))) if orig[i] != fixm[i]]
print("  FIXM diff bytes:", len(d), "in lines:", sorted({orig[:i].count(b"\n") + 1 for i in d}))

# var_FIXMA = FIXM + (kmax>=3 -> >=2) + (e-s>=3 -> >=2)
P1_OLD, P1_NEW = b"if (kmax >= 3) {", b"if (kmax >= 2) {"
P2_OLD, P2_NEW = b"if (e - s >= 3) {", b"if (e - s >= 2) {"
assert fixm.count(P1_OLD) == 1, fixm.count(P1_OLD)
assert fixm.count(P2_OLD) == 1, fixm.count(P2_OLD)
fixma = fixm.replace(P1_OLD, P1_NEW).replace(P2_OLD, P2_NEW)
assert len(fixma) == len(fixm)
(HERE / "var_FIXMA" / "linalg_eigh.cpp").write_bytes(fixma)
for f in SUF[1:]:
    shutil.copyfile(W571 / "var_orig" / f, HERE / "var_FIXMA" / f)
print("var_FIXMA  bytes", len(fixma), "md5", md5(fixma))
d = [i for i in range(len(orig)) if orig[i] != fixma[i]]
print("  FIXMA vs orig diff bytes:", len(d), "in lines:",
      sorted({orig[:i].count(b"\n") + 1 for i in d}))

# 行号复核（用 python 数，不用 PowerShell）
for pat, tag in ((b"if (pad == n) {", "pad==n"),
                 (b"if (kmax >= 3) {", "kmax>=3"),
                 (b"if (e - s >= 3) {", "e-s>=3"),
                 (b"if (n > 256) {", "n>256")):
    hits = [orig[:i].count(b"\n") + 1 for i in range(len(orig) - len(pat) + 1)
            if orig[i:i + len(pat)] == pat]
    print("  %-9s count=%d lines=%s" % (tag, len(hits), hits))
print("lines:", orig.count(b"\n") + 1)
