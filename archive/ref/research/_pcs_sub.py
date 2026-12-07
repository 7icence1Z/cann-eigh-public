# -*- coding: utf-8 -*-
"""S2b 内部细分：GM 标量 + 向量语句，按源码行段。"""
import re, pathlib
SRC = pathlib.Path(r"D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp")
GM  = pathlib.Path(r"D:\cann2026\ref\research\_gmrun\gm_n256.txt")
FN  = pathlib.Path(r"D:\cann2026\ref\research\_fnprof_vT_n256.csv")
lines = SRC.read_bytes().decode("utf-8").split("\n")

gm = {}
for row in GM.read_text(encoding="utf-8").splitlines():
    p = row.split()
    if len(p) == 6 and p[0] == "LINE":
        gm[int(p[1])] = tuple(int(x) for x in p[2:])
vec = {}
for row in FN.read_text(encoding="utf-8").splitlines():
    p = row.split(",")
    if p and p[0].isdigit():
        vec[int(p[0])] = int(p[2])

SUB = [
 ("Dlaed0 分裂 iwork :3035-3045", 3035, 3045),
 ("Dlaed0 e 调整 :3049-3055",     3049, 3055),
 ("Dlaed0 叶子段 :3058-3127",     3058, 3127),
 ("Dlaed0 循环尾 :3128-3143",     3128, 3143),
 ("Dlaed0 gather :3146-3151",     3146, 3151),
 ("Dlaed0 scatter :3154-3160",    3154, 3160),
 ("Dlaed0 merge循环 :3162-3178",  3162, 3178),
 ("Dlaed0 末尾置换 :3179-3187",   3179, 3187),
 ("Dlaed1 :2948-3009",            2948, 3009),
 ("Dlaed2 :2705-2947",            2705, 2947),
 ("Idamax :2684-2694",            2684, 2694),
 ("Dlaed3 缓存 :2387-2440",       2387, 2440),
 ("Dlaed3 求根循环 :2442-2450",   2442, 2450),
 ("Dlaed3 w/归一 :2453-2511",     2453, 2511),
 ("Dlaed3 GEMM :2515-2640",       2515, 2640),
 ("Dlaed3 尾部 :2645-2683",       2645, 2683),
 ("WnormVec :2323-2360",          2323, 2360),
 ("Dlaed5 :568-658",              568, 658),
 ("Dlaed6 :962-1254",             962, 1254),
 ("vSubConst :1263-1304",         1263, 1304),
 ("secChunk3 :1362-1391",         1362, 1391),
 ("secChunk1 :1399-1410",         1399, 1410),
 ("secReduce :1442-1486",         1442, 1486),
 ("ZMirror/BuildIndex :1487-1511",1487, 1511),
 ("secSum3 :1512-1555",           1512, 1555),
 ("secSum1 :1556-1577",           1556, 1577),
 ("EvalILess/Call6 :1578-1669",   1578, 1669),
 ("Dlaed4 :1684-2317",            1684, 2317),
 ("Dlamrg :138-180",              138, 180),
]
print("%-32s %10s %10s %10s" % ("段", "GM float", "向量语句", "站点数"))
tg = tv = 0
for nm, a, b in SUB:
    g = sum((gm[l][0] + gm[l][1]) * 2 for l in range(a, b + 1) if l in gm)
    v = sum(vec[l] for l in range(a, b + 1) if l in vec)
    ns = sum(1 for l in range(a, b + 1) if gm.get(l, (0, 0, 0, 0))[0] + gm.get(l, (0, 0, 0, 0))[1])
    tg += g; tv += v
    print("%-32s %10d %10d %10d" % (nm, g, v, ns))
print("%-32s %10d %10d" % ("小计", tg, tv))

# 未覆盖的 gm 行
cov = set()
for nm, a, b in SUB:
    cov.update(range(a, b + 1))
print("\n== GM 中未被上面分段覆盖的行 ==")
for l in sorted(gm):
    if l not in cov and (gm[l][0] + gm[l][1]):
        print("%6d %-24s r=%d w=%d  %s" % (l, "", gm[l][0], gm[l][1], lines[l - 1].strip()[:70]))
print("\n== 向量语句 未被覆盖的站点 ==")
for l in sorted(vec):
    if l not in cov and vec[l]:
        print("%6d %8d  %s" % (l, vec[l], lines[l - 1].strip()[:70]))
