# -*- coding: utf-8 -*-
"""W571y S2b 复算：从 _gmrun/gm_n256.txt（运行时插桩实测，n=256 uplo=0 batch=1）
重新生成 M1DDlaed0 / M1DDlaed3 的逐行账、子块账、函数账。只读 kernel，不写 kernel。"""
import re, io, sys

KER = r'D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp'
DAT = r'D:\cann2026\ref\research\_gmrun\gm_n256.txt'
OUT = r'D:\cann2026\ref\research\_s2b_recount_out.txt'

src = open(KER, encoding='utf-8').read().split('\n')
if src and src[-1] == '':
    src.pop()
rows = {}
for ln in open(DAT, encoding='utf-8', errors='replace'):
    p = ln.split()
    if len(p) == 6 and p[0] == 'LINE':
        rows[int(p[1])] = tuple(int(x) for x in p[2:6])

o = io.StringIO()
def w(s=''):
    o.write(s + '\n')

w('kernel lines=%d  sites(with any activity)=%d' % (len(src), len(rows)))
gr = sum(v[0] for v in rows.values()); gw = sum(v[1] for v in rows.values())
ur = sum(v[2] for v in rows.values()); uw = sum(v[3] for v in rows.values())
w('SUM gm_r=%d gm_w=%d ub_r=%d ub_w=%d  -> GM float=%d  UB float=%d'
  % (gr, gw, ur, uw, 2*(gr+gw), 2*(ur+uw)))

# ---------- function map ----------
FUN = re.compile(r'^\s*(?:__aicore__\s+)?(?:inline\s+)?'
                 r'(?:void|int32_t|int64_t|bool|float|TwoFloat|Df)\s+([A-Za-z_]\w*)\s*\(')
defs = []
for i, ln in enumerate(src, 1):
    if ln.strip().startswith('//'):
        continue
    m = FUN.match(ln)
    if m:
        defs.append((i, m.group(1)))
defs.sort()
def segof(no):
    nm = '<prelude>'
    a0 = 0
    for a, nm2 in defs:
        if a <= no:
            nm, a0 = nm2, a
        else:
            break
    return nm, a0

# ---------- per-line table ----------
def table(lo, hi, title):
    w()
    w('== %s  (: %d-%d) ==' % (title, lo, hi))
    w('| line | gm_r(TF) | gm_w(TF) | GM float | ub_r | ub_w | share_of_S2b | src |')
    tot = 0
    for no in range(lo, hi + 1):
        if no not in rows:
            continue
        a, b, c, d = rows[no]
        if not (a or b):
            continue
        v = 2 * (a + b)
        tot += v
        w('| :%d | %d | %d | %d | %d | %d | %.3f%% | `%s` |'
          % (no, a, b, v, c, d, 100.0 * v / 4646698,
             src[no-1].strip().replace('|', '\\|')[:88]))
    w('| **合计** | | | **%d** | | | **%.3f%%** | |' % (tot, 100.0 * tot / 4646698))
    return tot

t0 = table(3017, 3188, 'M1DDlaed0')
t3 = table(2362, 2660, 'M1DDlaed3')

# ---------- block subtotals ----------
BLOCKS = [
    ('Dlaed0  e 调整 :3049-3055', 3049, 3055),
    ('Dlaed0  叶回写 :3058-3127 (S2a)', 3058, 3127),
    ('Dlaed0  合并循环 :3130-3165', 3130, 3165),
    ('Dlaed0  末尾置换 :3169-3187', 3169, 3187),
    ('Dlaed3  pole 缓存 :2393-2399', 2393, 2399),
    ('Dlaed3  求根循环 :2442-2450', 2442, 2450),
    ('Dlaed3  SB/W 保存 :2466-2472', 2466, 2472),
    ('Dlaed3  权重修 :2474-2485', 2474, 2485),
    ('Dlaed3  符号/开方 :2487-2490', 2487, 2490),
    ('Dlaed3  GEMM1 :2522-2591', 2522, 2591),
    ('Dlaed3  GEMM2 :2595-2659', 2595, 2659),
]
w()
w('== 子块账 ==')
w('| 块 | 行段 | GM float | 占 S2b 4 646 698 | 占全核 5 447 388 |')
w('|---|---|---|---|---|')
for nm, a, b in BLOCKS:
    s = sum(2*(rows[k][0]+rows[k][1]) for k in range(a, b+1) if k in rows)
    w('| %s | %d-%d | %d | %.2f%% | %.2f%% |' % (nm, a, b, s, 100.0*s/4646698, 100.0*s/5447388))

# ---------- per function ----------
S2B_FN = ['M1DDlaed0','M1DDlaed1','M1DDlaed2','M1DDlaed3','M1DWnormVec','Dlamrg',
          'M1DIdamax','M1DDlaed4','M1DDlaed4EvalILess','M1DDlaed4Call6','M1DDlaed6',
          'M1DDsecZMirror','dvInit','M1DDrotCols','M1DDlaed5']
agg = {}
for no, (a, b, c, d) in rows.items():
    nm, _ = segof(no)
    e = agg.setdefault(nm, [0, 0, 0, 0])
    e[0] += a; e[1] += b; e[2] += c; e[3] += d
w()
w('== 按函数（全 kernel 实测）==')
w('| 函数 | GM float | GM r | GM w | UB float | 占比(5 447 388 GM+bare) |')
w('|---|---|---|---|---|---|')
for nm in sorted(agg, key=lambda k: -(agg[k][0]+agg[k][1])):
    e = agg[nm]
    w('| `%s` | %d | %d | %d | %d | %.3f%% |'
      % (nm, 2*(e[0]+e[1]), 2*e[0], 2*e[1], 2*(e[2]+e[3]), 100.0*2*(e[0]+e[1])/5447388))
w()
w('== S2b 关心的条目（0 = 该函数本工况未被调用或无 GM 标量）==')
for nm in S2B_FN:
    if nm in agg:
        e = agg[nm]
        w('%-22s GM=%8d  UB=%8d' % (nm, 2*(e[0]+e[1]), 2*(e[2]+e[3])))
    else:
        w('%-22s <未出现在插桩输出里>' % nm)

# ---------- merge-level analytic ----------
w()
w('== 合并循环逐层（解析；与 :3148/:3157 实测 122 880 对齐）==')
subpbs, curlvl = 16, 1
tot = 0
w('| curlvl | subpbs | 合并次数 | matsiz | 每节点 matsiz^2 | Sum matsiz^2 | gather float | scatter float | 合计 float |')
w('|---|---|---|---|---|---|---|---|---|')
while subpbs > 1:
    nmerge = subpbs // 2
    mat = 256 // subpbs * 2
    els = nmerge * mat * mat
    tot += els
    w('| L%d | %d | %d | %d | %d | %d | %d | %d | %d |'
      % (curlvl, subpbs, nmerge, mat, mat*mat, els, els*4, els*4, els*8))
    subpbs //= 2
    curlvl += 1
w('| **合计** | | **15** | | | **%d** | **%d** | **%d** | **%d** |' % (tot, tot*4, tot*4, tot*8))

open(OUT, 'w', encoding='utf-8', newline='\n').write(o.getvalue())
print('wrote %s' % OUT)
print(o.getvalue()[-3000:])
