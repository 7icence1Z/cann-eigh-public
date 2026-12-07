#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""summ_tables.py -- turn all_tables.txt (probe2_variants output) into the
markdown rows used by W571y_STURM_FIX_PROBE.md section 6.

Aggregation over the four trigger problems (toeplitz50/64, pathlap50/64):
worst dev_max, worst maxdlam, total o1bad, total zerorows, and the statements
per row each (method, floor) pair costs.

Usage: py -3 summ_tables.py [all_tables.txt]
"""
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRIG = ('toeplitz50', 'toeplitz64', 'pathlap50', 'pathlap64')


def read_text(path):
    raw = open(path, 'rb').read()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return raw.decode('utf-16')
    return raw.decode('utf-8', 'replace')


def parse(txt):
    probs = {}
    cur = None
    for line in txt.split('\n'):
        m = re.match(r'=== (\S+)\s+n=(\d+)', line)
        if m:
            cur = m.group(1)
            probs[cur] = dict(n=int(m.group(2)), rows={}, ex3=[], ex4=None)
            continue
        if cur is None:
            continue
        p = line.split()
        if len(p) >= 12 and p[0] in ('PM<0', 'signbit', 'FOLD_LEGACY', 'FOLD_EXACT'):
            probs[cur]['rows'][(p[0], p[1])] = dict(
                dev=int(p[2]), nbad=int(p[3]), maxd=float(p[4]), o1=int(p[5]),
                zr=int(p[6]), minpm=float(p[7]), check=p[8], stmt=int(p[9]),
                ninf=int(p[10]), nnan=int(p[11]))
        elif 'EX3' in line:
            probs[cur]['ex3'].append(line.strip())
        elif 'EX4' in line:
            probs[cur]['ex4'] = line.strip()
    return probs


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'all_tables.txt')
    probs = parse(read_text(path))
    keys = sorted({k for p in probs.values() for k in p['rows']},
                  key=lambda k: (('PM<0', 'signbit', 'FOLD_LEGACY', 'FOLD_EXACT').index(k[0]), k[1]))
    print('| method | floor | dev_max | maxdlam | o1bad | zerorows | ninf+nnan | stmts/row |')
    print('|---|---|---|---|---|---|---|---|')
    for k in keys:
        agg = [probs[t]['rows'][k] for t in TRIG if t in probs and k in probs[t]['rows']]
        if not agg:
            continue
        print('| %s | %s | %d | %.2e | %d | %d | %d | %d |' % (
            k[0], k[1],
            max(a['dev'] for a in agg), max(a['maxd'] for a in agg),
            sum(a['o1'] for a in agg), sum(a['zr'] for a in agg),
            sum(a['ninf'] + a['nnan'] for a in agg), agg[0]['stmt']))
    print()
    print('### per-problem: does the bug fire at all? (FOLD_LEGACY, no floor)')
    print('| problem | n | zerorows | dev_max | maxdlam | o1bad | fixed: dev_max | fixed: maxdlam | fixed: o1bad |')
    print('|---|---|---|---|---|---|---|---|---|')
    for name in sorted(probs, key=lambda s: (s.startswith('g_'), s)):
        p = probs[name]
        a = p['rows'].get(('FOLD_LEGACY', 'none'))
        b = p['rows'].get(('FOLD_EXACT', 'none'))
        c = p['rows'].get(('FOLD_LEGACY', '+1e-30'))
        if not a or not b:
            continue
        print('| %s | %d | %d | %d | %.2e | %d | %d | %.2e | %d |' % (
            name, p['n'], a['zr'], a['dev'], a['maxd'], a['o1'],
            b['dev'], b['maxd'], b['o1']))
    print()
    print('### experiment 3/4 per problem')
    for name in sorted(probs, key=lambda s: (s.startswith('g_'), s)):
        p = probs[name]
        for l in p['ex3']:
            print('%s : %s' % (name, l.split(':', 1)[1].strip()))
        if p['ex4']:
            print('%s : %s' % (name, p['ex4']))


if __name__ == '__main__':
    main()
