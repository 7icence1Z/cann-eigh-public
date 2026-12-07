# -*- coding: utf-8 -*-
import json, glob, os, io, sys

d = r'D:\cann2026\ref\research\_comp'
rows_by_sub = {}
tbest = {}
for f in glob.glob(os.path.join(d, 'eigh_p*.json')):
    with io.open(f, 'r', encoding='utf-8-sig') as fh:
        j = json.load(fh)
    for r in j.get('rows', []):
        rows_by_sub[r['submission_id']] = r
    for tc in j.get('testcases', []) or []:
        tbest[tc['id']] = tc

print('unique submissions:', len(rows_by_sub))
print('tbest entries:', len(tbest))

# testcase canonical order by ID int
tc_ids = [tc['id'] for tc in sorted(tbest.values(), key=lambda x: x['ID'])]
short = {t: 'c%d' % (i+1) for i, t in enumerate(tc_ids)}
print('tbest order:')
for i, t in enumerate(tc_ids):
    print('  c%-2d id=%s tbest=%s' % (i+1, t[-3:], tbest[t]['tbest']))

valid = [r for r in rows_by_sub.values() if r.get('status') == 'Pass']
valid.sort(key=lambda r: -r.get('score') or 0)
print('\nPASS teams:', len(valid))
hdr = 'rk  %-26s %7s  ' % ('team', 'score') + ' '.join('%-8s' % short[t] for t in tc_ids)
print(hdr)
for r in valid:
    tm = {x['testcase_id']: x['time'] for x in r.get('result', [])}
    line = '%2d  %-26s %7.2f  ' % (r['rank'], r['team']['team_name'], r['score'])
    line += ' '.join('%-8s' % ('%.1f' % tm[t] if t in tm else '-') for t in tc_ids)
    print(line)

# ratios vs tbest
print('\n=== ratio to tbest (time / tbest) ===')
print('%-26s %7s  ' % ('team', 'score') + ' '.join('%-6s' % short[t] for t in tc_ids) + '  GEO')
import math
for r in valid:
    tm = {x['testcase_id']: x['time'] for x in r.get('result', [])}
    rs = []
    out = []
    for t in tc_ids:
        if t in tm and tbest[t]['tbest']:
            v = tm[t] / tbest[t]['tbest']
            rs.append(v); out.append('%-6.2f' % v)
        else:
            out.append('%-6s' % '-')
    g = math.exp(sum(math.log(x) for x in rs) / len(rs)) if rs else float('nan')
    print('%-26s %7.2f  ' % (r['team']['team_name'], r['score']) + ' '.join(out) + '  %.2f' % g)
