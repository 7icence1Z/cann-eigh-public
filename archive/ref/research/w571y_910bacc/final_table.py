"""Final, deduped table over every real msopprof PipeUtilization.csv retrieved from
chiro2001/deepseek-v4.1-flash-ascend910B.  Times printed in cycles (us x op clock)."""
import csv, glob, os, hashlib, statistics

ROOT = os.path.dirname(os.path.abspath(__file__))
CH = os.path.join(ROOT, 'chiro')

F5 = [('aiv_scalar_wait_time(us)',            'V_S wait'),
      ('aiv_scalar_vector_stall_time(us)',    'V_S vector_stall'),
      ('aiv_scalar_wait_ib_time(us)',         'V_S wait_ib'),
      ('aiv_scalar_single_time(us)',          'V_S single'),
      ('aiv_scalar_dual_time(us)',            'V_S dual')]
EXTRA = [('aiv_time(us)', 'AIV wall'), ('aiv_vec_time(us)', 'VEC busy'), ('aiv_scalar_time(us)', 'V_S total')]

def num(x):
    if x in (None, '', 'NA'):
        return None
    try:
        return float(x)
    except ValueError:
        return None

seen = {}
rows_out = []
for p in sorted(glob.glob(os.path.join(CH, '*PipeUtilization.csv'))):
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    if h in seen:
        continue
    seen[h] = p
    with open(p, newline='') as f:
        rows = list(csv.DictReader(f))
    aiv = [r for r in rows if num(r.get('aiv_time(us)')) is not None]
    if not aiv:
        continue
    clk = statistics.median([num(r['aiv_total_cycles']) / num(r['aiv_time(us)'])
                             for r in aiv if num(r['aiv_total_cycles']) and num(r['aiv_time(us)'])])
    name = os.path.basename(p).replace('PipeUtilization.csv', '').rstrip('_')
    rec = {'name': name, 'file': os.path.basename(p), 'clk': round(clk, 1),
           'n_aiv': len(aiv), 'n_all': len(rows),
           'aic_rows': sum(1 for r in rows if num(r.get('aic_time(us)')) is not None)}
    for col, label in F5 + EXTRA:
        vals = [num(r.get(col)) for r in aiv]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        rec[label] = (m * clk, (min(vals) * clk), (max(vals) * clk))
    rows_out.append(rec)

hdr = ['name', 'n_all', 'aic_rows', 'n_aiv', 'clk', 'AIV wall', 'V_S total', 'V_S wait',
       'V_S vector_stall', 'V_S wait_ib', 'V_S single', 'V_S dual', 'VEC busy']
print('| run (OPPROF/dir) | rows | AIC | AIV | clock | ' + ' | '.join(hdr[5:]) + ' |')
print('|' + '---|' * (len(hdr)))
for r in rows_out:
    cells = [r['name'], str(r['n_all']), str(r['aic_rows']), str(r['n_aiv']), '%d MHz' % r['clk']]
    for k in hdr[5:]:
        v = r.get(k)
        cells.append('—' if v is None else '%d' % round(v[0]))
    print('| ' + ' | '.join(cells) + ' |')

print()
print('### per-run min..max (cycles) for the 5 fields')
for r in rows_out:
    print('\n**%s**  (%d AIV rows, %d AIC rows, %d MHz)' % (r['name'], r['n_aiv'], r['aic_rows'], r['clk']))
    for _, label in F5 + EXTRA:
        v = r.get(label)
        if v:
            print('  - %-16s mean %8d   min %8d   max %8d' % (label, round(v[0]), round(v[1]), round(v[2])))
