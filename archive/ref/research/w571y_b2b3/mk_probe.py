#!/usr/bin/env python3
# [W571y-B2B3] 只读审计的探针构建脚本。
# 绝不修改 work\w607\pkg_vT 下的 kernel：只把源码**复制**到
# ref\research\w571y_b2b3\{base,probe}\ 再在副本里插入计数器。
# 三锁（本仓硬规则 9）：base/probe 的 kernel md5 都会打印并与底座对照。
import hashlib, shutil, sys
from pathlib import Path

SRC = Path(r"D:\cann2026\work\w607\pkg_vT\op_kernel")
HERE = Path(__file__).resolve().parent
BASE = HERE / "base"
PROBE = HERE / "probe"

FILES = ["linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def fresh(dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in FILES:
        shutil.copyfile(SRC / f, dst / f)


fresh(BASE)
fresh(PROBE)

src_md5 = md5(SRC / "linalg_eigh.cpp")
assert src_md5 == "58dcfc508c1def90dc5311b3d8998aef", src_md5
print(f"[lock1] source kernel md5 = {src_md5}")

s = (PROBE / "linalg_eigh.cpp").read_text(encoding="utf-8")
orig_len = len(s)

# ---------- A. 计数器 ----------
ANCHOR_A = "struct TwoFloat { float hi, lo; };"
assert s.count(ANCHOR_A) == 1
COUNTERS = r'''// [W571y-B2B3] hostsim-only instrumentation. This is a COPY of the audited kernel;
// the audited file work\w607\pkg_vT\op_kernel\linalg_eigh.cpp is never written.
#include <cstdio>
static unsigned long long gP_zero=0,gP_scan=0,gP_reread=0,gP_flipR=0,gP_flipW=0,gP_negCol=0;
static unsigned long long gP_vread=0,gP_flag=0,gP_mgs=0,gP_norm=0,gP_normR=0,gP_normW=0,gP_kahan=0;
static void gP_dump(const char* tag){
    std::fprintf(stderr,
      "[PROBE %s] zero=%llu scan=%llu reread=%llu flipR=%llu flipW=%llu negCol=%llu "
      "kahan=%llu mgs=%llu norm=%llu normR=%llu normW=%llu vread=%llu flag=%llu\n",
      tag,gP_zero,gP_scan,gP_reread,gP_flipR,gP_flipW,gP_negCol,
      gP_kahan,gP_mgs,gP_norm,gP_normR,gP_normW,gP_vread,gP_flag);
}
'''
s = s.replace(ANCHOR_A, COUNTERS + ANCHOR_A, 1)


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new, cnt)


# ---------- B. :7575 ZB 清零 ----------
OLD_B = "                for (int64_t z = 0; z < n * n; ++z) tf_set(tGm, ZB + z, tf_mk(0.0f));"
rep(OLD_B, "                { gP_zero += (unsigned long long)(n * n); for (int64_t z = 0; z < n * n; ++z) tf_set(tGm, ZB + z, tf_mk(0.0f)); }")

# ---------- C. :7606 argmax 扫描 ----------
rep("                    float x = gmQ[i * n + c];",
    "                    ++gP_scan; float x = gmQ[i * n + c];")

# ---------- D. :7610/:7611 符号翻转 ----------
OLD_D = """                if (gmQ[pick * n + c] < 0.0f)
                    for (int64_t i = 0; i < n; ++i) gmQ[i * n + c] = -gmQ[i * n + c];"""
NEW_D = """                ++gP_reread;
                if (gmQ[pick * n + c] < 0.0f) {
                    ++gP_negCol;
                    for (int64_t i = 0; i < n; ++i) { ++gP_flipR; ++gP_flipW; gmQ[i * n + c] = -gmQ[i * n + c]; }
                }"""
rep(OLD_D, NEW_D)

# ---------- E/F. :7625 逐元素读 + :7627-7631 flag 对 ----------
rep("                        Q.SetValue(c, gmQ[r * n + c]);",
    "                        ++gP_vread; Q.SetValue(c, gmQ[r * n + c]);")
rep("                    DataCopyPad(gV[r * n], Q, cpRow);",
    "                    gP_flag += 4; DataCopyPad(gV[r * n], Q, cpRow);")

# ---------- G. 每次 batch 迭代结束 dump ----------
rep("        firstIter = false;", '        gP_dump("iter");\n        firstIter = false;')

# ---------- H. PostMGSAndNormalizeColsGm 计数（只在该函数体内替换）----------
i0 = s.index("__aicore__ inline void PostMGSAndNormalizeColsGm")
head, tail = s[:i0], s[i0:]
OLD_H1 = "        float normSq = EighKahanNormSqGm(QoutGm, n, j);"
assert tail.count(OLD_H1) == 1
tail = tail.replace(OLD_H1, "        gP_kahan += (unsigned long long)n;\n" + OLD_H1, 1)
OLD_H2 = "        if (EighAbsF(normSq - 1.0f) > 5e-5f) {"
assert tail.count(OLD_H2) == 1
tail = tail.replace(OLD_H2, "        if (EighAbsF(normSq - 1.0f) > 5e-5f) { ++gP_mgs;", 1)
OLD_H3 = "        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {"
assert tail.count(OLD_H3) == 1
tail = tail.replace(OLD_H3, "        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) { ++gP_norm; gP_normR += (unsigned long long)n; gP_normW += (unsigned long long)n;", 1)
s = head + tail

(PROBE / "linalg_eigh.cpp").write_text(s, encoding="utf-8")

probe_md5 = md5(PROBE / "linalg_eigh.cpp")
base_md5 = md5(BASE / "linalg_eigh.cpp")
print(f"[lock2] base copy md5  = {base_md5}  (must equal source)")
print(f"[lock3] probe copy md5 = {probe_md5}  (+{len(s)-orig_len} chars of counters)")
assert base_md5 == src_md5
