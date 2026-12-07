"""Aggregate every real 910B msopprof PipeUtilization.csv we could retrieve.

Emits, per profiling run: per-block rows for the 5 V_S-relevant fields,
converted to cycles at the op's own reported Current Freq (from OpBasicInfo.csv),
plus mean/min/max over blocks.
Times in the CSV are 'us'; we print BOTH the raw us field value and cycles.
"""
import csv, glob, os, json, statistics

ROOT = os.path.dirname(os.path.abspath(__file__))
CH = os.path.join(ROOT, 'chiro')

FIELDS = [
    'aiv_scalar_wait_time(us)',
    'aiv_scalar_vector_stall_time(us)',
    'aiv_scalar_wait_ib_time(us)',
    'aiv_scalar_single_time(us)',
    'aiv_scalar_dual_time(us)',
    'aiv_scalar_time(us)',
    'aiv_vec_time(us)',
    'aiv_time(us)',
    'aiv_total_cycles',
]

def freq_of(dirname):
    """Find the OpBasicInfo.csv belonging to the same OPPROF dir."""
    cands = glob.glob(os.path.join(CH, '*' + dirname + '*OpBasicInfo.csv'))
    if not cands:
        return None, None
    with open(cands[0], newline='') as f:
        r = list(csv.DictReader(f))[0]
    return r.get('Op Name'), (r.get('Current Freq'), r.get('Rated Freq'), r.get('Task Duration(us)'), r.get('Block Dim'))

def num(x):
    if x in (None, '', 'NA'):
        return None
    try:
        return float(x)
    except ValueError:
        return None

def main():
    files = sorted(glob.glob(os.path.join(CH, '*PipeUtilization.csv')))
    out = {}
    for p in files:
        base = os.path.basename(p)
        # recover OPPROF dir name if present
        opdir = ''
        for tok in base.split('__'):
            if tok.startswith('OPPROF_'):
                opdir = tok
        tag = base.replace('PipeUtilization.csv', '').rstrip('_') or 'unknown'
        with open(p, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        opname, freq = (None, None)
        if opdir:
            opname, freq = freq_of(opdir)
        # Derive the clock from the CSV itself: aiv_total_cycles / aiv_time(us) == MHz.
        derived = []
        for r in rows:
            c, t = num(r.get('aiv_total_cycles')), num(r.get('aiv_time(us)'))
            if c and t:
                derived.append(c / t)
        cur = None
        if derived:
            cur = round(statistics.median(derived), 3)
        if freq and freq[0]:
            cur = float(freq[0])  # prefer OpBasicInfo when present
        # keep only AIV rows that actually measured (aiv_time not NA)
        aiv = [r for r in rows if num(r.get('aiv_time(us)')) is not None]
        rec = {
            'file': base,
            'opdir': opdir,
            'op_name': opname,
            'freq_mhz': cur,
            'task_duration_us': freq[2] if freq else None,
            'block_dim': freq[3] if freq else None,
            'n_rows_total': len(rows),
            'n_rows_aiv': len(aiv),
            'agg': {},
            'blocks': [],
        }
        for fld in FIELDS:
            vals = [num(r.get(fld)) for r in aiv]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            d = {'mean_us': sum(vals) / len(vals), 'min_us': min(vals), 'max_us': max(vals), 'n': len(vals)}
            if cur:
                d['mean_cycles'] = d['mean_us'] * cur
            rec['agg'][fld] = d
        for r in aiv:
            b = {'block': r.get('block_id'), 'sub': r.get('sub_block_id')}
            for fld in FIELDS:
                v = num(r.get(fld))
                if v is not None:
                    b[fld.split('(')[0]] = v
                    if cur:
                        b[fld.split('(')[0] + '_cyc'] = v * cur
            rec['blocks'].append(b)
        out[tag] = rec

    with open(os.path.join(ROOT, 'agg.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    for tag, rec in out.items():
        print('=' * 100)
        print('TAG      %s' % tag)
        print('OP       %s   freq=%s MHz   task_dur_us=%s  block_dim=%s  rows=%d (AIV-measured %d)'
              % (rec['op_name'], rec['freq_mhz'], rec['task_duration_us'], rec['block_dim'],
                 rec['n_rows_total'], rec['n_rows_aiv']))
        for fld, d in rec['agg'].items():
            extra = ('   mean %10.1f cycles' % d['mean_cycles']) if 'mean_cycles' in d else ''
            print('  %-38s mean %9.6f us  min %9.6f  max %9.6f  n=%d%s'
                  % (fld, d['mean_us'], d['min_us'], d['max_us'], d['n'], extra))


if __name__ == '__main__':
    main()
