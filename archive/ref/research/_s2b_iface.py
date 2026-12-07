# -*- coding: utf-8 -*-
"""S2b GM 标量站点 -> A2 搬运接口可表达性分类（纯计数，不含任何代价/单价）。
A1 = 常数条描述符可表达（连续 / 矩形 / 固定跨距，且块长 >= 32 B）
A2 = 需 O(n) 条描述符（逐列 8 B 小块，Normal 模式每块补齐到 32 B）
G  = 描述符表达不了，需 UB Gather（任意置换）或融合删除
C0 = A2 无接口（写整列）
"""
import io
DAT = r'D:\cann2026\ref\research\_gmrun\gm_n256.txt'
OUT = r'D:\cann2026\ref\research\_s2b_iface_out.txt'
rows = {}
for ln in open(DAT, encoding='utf-8', errors='replace'):
    p = ln.split()
    if len(p) == 6 and p[0] == 'LINE':
        rows[int(p[1])] = tuple(int(x) for x in p[2:6])

TAG = {}
def put(t, *ls):
    for l in ls:
        TAG[l] = t

put('A1', 3052, 3053, 3054, 3082, 3083, 3119, 3120, 3144, 3148, 3157)
put('G',  3115, 3173, 3180)
put('A1', 3176)
put('C0', 3184)
put('A1', 2396, 2397, 2446, 2467, 2471, 2488, 2489, 2536, 2546, 2616, 2562, 2632, 2606)
put('C0', 2448)
put('A2', 2476, 2477, 2478, 2481, 2482, 2483)
put('A2', 2544, 2545, 2614, 2615, 2552, 2556, 2622, 2626)
put('A1', 2332)
put('A2', 2335)
put('C0', 2357)
put('G',  2886, 2887, 2902, 2903, 2910, 2912, 2919, 2921)
put('A1', 2721, 2725, 2734, 2743, 2744, 2749, 2782, 2798, 2803, 2804, 2806,
          2843, 2844, 2853, 2854)
put('G',  152, 153)
put('A1', 2686, 2688, 2962, 2965)

# S2a 五行（在 M1DDlaed0 体内但父文档归 S2a）单独剥离
S2A = {3082, 3083, 3115, 3119, 3120}
FN_RANGE = {'M1DDlaed0': (3017, 3188), 'M1DDlaed1': (2948, 2985), 'M1DDlaed2': (2705, 2947),
            'M1DDlaed3': (2362, 2660), 'M1DWnormVec': (2323, 2360), 'Dlamrg': (138, 204),
            'M1DIdamax': (2684, 2692)}
def fnof(n):
    for k, (a, b) in FN_RANGE.items():
        if a <= n <= b:
            return k
    return None

o = io.StringIO()
def w(s=''): o.write(s + '\n')
agg, agg_strict, un, lines_by = {}, {}, [], {}
for n, v in rows.items():
    if fnof(n) is None:
        continue
    val = 2 * (v[0] + v[1])
    if val == 0:
        continue
    t = TAG.get(n)
    if t is None:
        un.append((n, val)); t = '?'
    agg[t] = agg.get(t, 0) + val
    lines_by.setdefault(t, []).append((n, val))
    if n not in S2A:
        agg_strict[t] = agg_strict.get(t, 0) + val
tot = sum(agg.values()); tot_s = sum(agg_strict.values())
NAME = {'A1': '常数条描述符可表达（连续 / 矩形 / 固定跨距，块 >= 32 B）',
        'A2': 'O(n) 条描述符（逐列 8 B，Normal 模式每块补到 32 B）',
        'G':  '描述符表达不了（任意置换）⇒ UB `Gather` 或融合删除',
        'C0': 'A2 无接口（写整列）',
        '?':  '未分类'}
w('宽松口径（含 M1DDlaed0 体内 5 行 S2a）= %d' % tot)
w('严格 S2b 口径（剥掉 5 行 S2a）= %d' % tot_s)
w()
w('| 类 | 含义 | GM float | 占 4 646 698 | 站点数 |')
w('|---|---|---|---|---|')
for t in ('A1', 'A2', 'G', 'C0', '?'):
    if t in agg_strict:
        w('| **%s** | %s | %d | %.2f%% | %d |'
          % (t, NAME[t], agg_strict[t], 100.0*agg_strict[t]/tot_s,
             len([x for x in lines_by[t] if x[0] not in S2A])))
w()
w('## 逐类站点（值降序）')
for t in ('A1', 'A2', 'G', 'C0'):
    if t not in lines_by:
        continue
    w()
    w('**%s**' % t)
    for n, v in sorted(lines_by[t], key=lambda x: -x[1]):
        mark = ' (S2a)' if n in S2A else ''
        w('  :%d = %d%s' % (n, v, mark))
w()
w('未分类: %s' % un)
open(OUT, 'w', encoding='utf-8', newline='\n').write(o.getvalue())
print('ok tot=%d strict=%d' % (tot, tot_s))
