import json, statistics

def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0

out = {}
for tag, fn in [('n64', 'c64.json'), ('n128', 'c128.json'), ('n64c1e6', 'c64c.json')]:
    d = json.load(open(fn))
    n = d['shape']['n']
    steps = d['steps']
    rows = d['final_row_errors']
    rowerr = [r['e_colnorm'] for r in rows]
    dupd = [abs(s['d_upd_err']) for s in steps]
    resid = [s['resid_err'] for s in steps]
    e = [s['e_colnorm'] for s in steps]
    # per-row prediction: error of row j ~ |d_upd_err[j]| (injected at its freezing step)
    r_dupd = pearson(rowerr, dupd)
    # alternative: row error ~ resid_err[j] (state error just before freezing)
    r_resid = pearson(rowerr, resid)
    # uniform-ness: max step delta vs mean step delta
    deltas = [e[0]] + [e[j] - e[j - 1] for j in range(1, n)]
    ad = [abs(x) for x in deltas]
    mean_delta = sum(ad) / n
    out[tag] = {
        'n': n,
        'corr_rowerr_vs_d_upd_err': r_dupd,
        'corr_rowerr_vs_resid_err': r_resid,
        'max_abs_delta': max(ad),
        'max_abs_delta_j': ad.index(max(ad)),
        'mean_abs_delta': mean_delta,
        'max_over_mean_delta': max(ad) / mean_delta,
        'median_abs_delta': statistics.median(ad),
        'max_over_median_delta': max(ad) / statistics.median(ad),
        'steps_above_2x_mean': sum(1 for x in ad if x > 2 * mean_delta),
        'steps_above_5x_mean': sum(1 for x in ad if x > 5 * mean_delta),
        'd_upd_err_mean': sum(dupd) / n,
        'd_upd_err_max': max(dupd),
        'd_upd_err_max_j': dupd.index(max(dupd)),
        'resid_err_last': resid[-1],
        'resid_err_mean': sum(resid) / n,
        'rowerr_max': max(rowerr), 'rowerr_max_row': rowerr.index(max(rowerr)),
        'rowerr_median': statistics.median(rowerr),
    }
    # detailed points around j* of the colnorm curve and the row argmax
    js = d['max_jump']['j_star']
    out[tag]['at_j_star'] = {k: steps[js][k] for k in
        ('j', 'e_colnorm', 'delta_e_colnorm', 'e_n1_colnorm', 'd_upd_err', 'coupling_bound',
         'resid_err', 'vrest_frac', 'f32_Vj', 'f32_v0', 'f32_nrm', 'f32_nv', 'f32_w_last',
         'w_over_colnorm', 'c32_norm', 'c64_norm')}
    jr = rowerr.index(max(rowerr))
    out[tag]['at_row_argmax'] = {k: steps[jr][k] for k in
        ('j', 'e_colnorm', 'delta_e_colnorm', 'e_n1_colnorm', 'd_upd_err', 'coupling_bound',
         'resid_err', 'vrest_frac', 'f32_Vj', 'f32_v0', 'f32_nrm', 'f32_nv', 'f32_w_last',
         'w_over_colnorm')}
    out[tag]['row_argmax'] = jr

json.dump(out, open('j3.json', 'w'), indent=1)
for tag, v in out.items():
    print('==', tag, 'n=', v['n'])
    for k in ('corr_rowerr_vs_d_upd_err', 'corr_rowerr_vs_resid_err', 'max_abs_delta',
              'max_abs_delta_j', 'mean_abs_delta', 'max_over_mean_delta', 'max_over_median_delta',
              'steps_above_2x_mean', 'steps_above_5x_mean', 'd_upd_err_mean', 'd_upd_err_max',
              'd_upd_err_max_j', 'resid_err_last', 'resid_err_mean', 'rowerr_max',
              'rowerr_max_row', 'rowerr_median'):
        print(f'  {k} = {v[k]}')
    print('  at_j_star:', {k: (round(x, 6) if isinstance(x, float) else x) for k, x in v['at_j_star'].items()})
    print('  at_row_argmax:', {k: (round(x, 6) if isinstance(x, float) else x) for k, x in v['at_row_argmax'].items()})
