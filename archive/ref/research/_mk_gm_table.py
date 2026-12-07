# -*- coding: utf-8 -*-
"""Build the per-line GM-scalar table for W571y_SCALAR_GM_AUDIT.md (ASCII/UTF-8 out)."""
import re, sys, io, os

KER = r'D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp'
DAT = r'D:\cann2026\ref\research\_gmrun\gm_n256.txt'
OUT = r'D:\cann2026\ref\research\_gm_table.md'
OUT2 = r'D:\cann2026\ref\research\_gm_fn.csv'

src = open(KER, encoding='utf-8').read().splitlines()
# function map
FUN = re.compile(r'^\s*(?:__aicore__\s+)?(?:inline\s+)?(?:void|int32_t|int64_t|bool|float|TwoFloat|Df)\s+([A-Za-z_]\w*)\s*\(')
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
    for a, nm2 in defs:
        if a <= no:
            nm = nm2
        else:
            break
    return nm

rows = []
for ln in open(DAT, encoding='utf-8', errors='replace'):
    p = ln.split()
    if len(p) != 6 or p[0] != 'LINE':
        continue
    no = int(p[1]); gr, gw, ur, uw = map(int, p[2:6])
    rows.append((no, gr, gw, ur, uw))

tr = sum(r[1] for r in rows); tw = sum(r[2] for r in rows)
tur = sum(r[3] for r in rows); tuw = sum(r[4] for r in rows)
print('SUMS TwoFloat GMread %d GMwrite %d | UBread %d UBwrite %d' % (tr, tw, tur, tuw))
print('GM float accesses = %d  (R %d / W %d)' % (2*(tr+tw), 2*tr, 2*tw))
print('UB float accesses = %d' % (2*(tur+tuw)))
print('TOTAL scalar float = %d' % (2*(tr+tw+tur+tuw)))
print()

# per function
agg = {}
for no, gr, gw, ur, uw in rows:
    f = segof(no)
    a = agg.setdefault(f, [0,0,0,0])
    a[0]+=gr; a[1]+=gw; a[2]+=ur; a[3]+=uw
print('=== per function (float accesses) ===')
print('| function | GM_read | GM_write | GM_total | share | UB_total |')
print('|---|---|---|---|---|---|')
tot = 2*(tr+tw)
for f in sorted(agg, key=lambda k: -(agg[k][0]+agg[k][1])):
    a = agg[f]
    gmr, gmw = 2*a[0], 2*a[1]
    print('| `%s` | %d | %d | %d | %.2f%% | %d |' % (f, gmr, gmw, gmr+gmw, 100.0*(gmr+gmw)/tot, 2*(a[2]+a[3])))
print()
with open(OUT2, 'w', encoding='utf-8') as fh:
    fh.write('fn,gm_read,gm_write,gm_total\n')
    for f in sorted(agg, key=lambda k: -(agg[k][0]+agg[k][1])):
        a = agg[f]
        fh.write('%s,%d,%d,%d\n' % (f, 2*a[0], 2*a[1], 2*(a[0]+a[1])))

# per line table, GM only, sorted desc, with source text
gmrows = [r for r in rows if r[1] or r[2]]
gmrows.sort(key=lambda r: -(2*(r[1]+r[2])))
md = io.StringIO()
cum = 0
md.write('# GM scalar access sites, n=256, per core/matrix (measured, gmbuild.py+gman.py)\n\n')
md.write('Kernel: `D:\\cann2026\\work\\w607\\pkg_vT\\op_kernel\\linalg_eigh.cpp`\n')
md.write('md5 58DCFC508C1DEF90DC5311B3D8998AEF, 7655 lines, 367396 B\n\n')
md.write('Totals: GMread(TF) %d, GMwrite(TF) %d -> float R %d / W %d = **%d**\n'
         % (tr, tw, 2*tr, 2*tw, 2*(tr+tw)))
md.write('UB float = %d.  Sites with GM activity = %d.\n\n' % (2*(tur+tuw), len(gmrows)))
md.write('| # | line | function | GMr | GMw | total | cum | cum% | src |\n')
md.write('|---|---|---|---|---|---|---|---|---|\n')
print('=== per line (GM float accesses, sorted) ===')
print('| # | line | function | GMr | GMw | total | cum | cum% | src |')
print('|---|---|---|---|---|---|---|---|---|')
for i, (no, gr, gw, ur, uw) in enumerate(gmrows, 1):
    v = 2*(gr+gw); cum += v
    line = ('| %d | :%d | `%s` | %d | %d | %d | %d | %.1f%% | `%s` |' % (
        i, no, segof(no), 2*gr, 2*gw, v, cum, 100.0*cum/tot,
        src[no-1].strip().replace('|', '\\|')[:95]))
    print(line)
    md.write(line + '\n')
md.write('\n## UB-only scalar sites (GM path: these are UB, not GM)\n\n')
md.write('| line | function | UBr | UBw | src |\n|---|---|---|---|---|\n')
print()
print('sites with GM activity: %d' % len(gmrows))

# UB-only sites too (for completeness / top)
ubrows = [r for r in rows if (r[3] or r[4]) and not (r[1] or r[2])]
ubrows.sort(key=lambda r: -(r[3]+r[4]))
print()
print('=== top 15 UB-only scalar sites (not GM) ===')
for no, gr, gw, ur, uw in ubrows[:15]:
    print('| :%d | `%s` | %d | %d | `%s` |' % (no, segof(no), 2*ur, 2*uw, src[no-1].strip()[:80]))
for no, gr, gw, ur, uw in ubrows:
    md.write('| :%d | `%s` | %d | %d | `%s` |\n' % (no, segof(no), 2*ur, 2*uw,
             src[no-1].strip().replace('|', '\\|')[:90]))
with open(OUT, 'w', encoding='utf-8', newline='\n') as fh:
    fh.write(md.getvalue())
print('wrote %s (%d bytes)' % (OUT, len(md.getvalue())))
