import json, statistics, os

FILES = [
    ('n64_m128_cond100', 'c64.json'),
    ('n128_m256_cond100', 'c128.json'),
    ('n64_m128_cond1e6', 'c64c.json'),
]

def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else 0.0
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 1.0
    return a, b, r2

summary = {}
for tag, fn in FILES:
    d = json.load(open(fn))
    n = d['shape']['n']
    steps = d['steps']
    e = [s['e_colnorm'] for s in steps]
    a, b, r2 = linfit(list(range(n)), e)
    inj = [x['e_n1_colnorm'] for x in d['single_step_injection']]
    prot = d['single_step_protection']['steps']
    pv = [x['e_n1_colnorm'] for x in prot]
    base = d['single_step_protection']['baseline_e_n1_colnorm']
    inj_sorted = sorted(range(n), key=lambda j: -inj[j])
    pt_sorted = sorted(range(n), key=lambda j: pv[j])
    summary[tag] = {
        'shape': d['shape'], 'n': n,
        'f32_fidelity': d['f32_fidelity'],
        'reference_checks': d['reference_checks'],
        'e_colnorm': {'j0': e[0], 'jmid': e[n // 2], 'jlast': e[-1],
                      'max': max(e), 'growth_ratio_last_over_first': e[-1] / e[0],
                      'linfit_slope_per_step': b, 'linfit_intercept': a, 'linfit_r2': r2},
        'max_jump': d['max_jump'],
        'top_jumps': d['top_jumps'],
        'final_last_elem': d['final_last_elem'],
        'inject': {'max': max(inj), 'max_j': inj_sorted[0], 'second': inj[inj_sorted[1]],
                   'second_j': inj_sorted[1], 'median': statistics.median(inj),
                   'sum': sum(inj), 'max_over_sum': max(inj) / sum(inj),
                   'top5_j': inj_sorted[:5], 'top5': [inj[j] for j in inj_sorted[:5]]},
        'protect': {'baseline': base, 'best': min(pv), 'best_j': pt_sorted[0],
                    'second_best': pv[pt_sorted[1]], 'second_j': pt_sorted[1],
                    'median': statistics.median(pv), 'worst': max(pv),
                    'reduction_best': 1.0 - min(pv) / base if base else 0.0,
                    'reduction_median': 1.0 - statistics.median(pv) / base if base else 0.0,
                    'top5_j': pt_sorted[:5], 'top5': [pv[j] for j in pt_sorted[:5]],
                    'distinct_values': sorted(set(round(v, 12) for v in pv))[:10]},
        'last_step_mechanism': {
            'j': n - 1,
            'd_upd_err': steps[-1].get('d_upd_err'),
            'coupling_bound': steps[-1].get('coupling_bound'),
            'resid_err_before': steps[-2].get('resid_err'),
            'resid_err_after': steps[-1].get('resid_err'),
            'vrest_frac': steps[-1].get('vrest_frac'),
            'f32_Vj': steps[-1].get('f32_Vj'), 'f64_Vj': steps[-1].get('f64_Vj'),
            'f32_v0': steps[-1].get('f32_v0'), 'f64_v0': steps[-1].get('f64_v0'),
            'f32_nrm': steps[-1].get('f32_nrm'), 'f32_nv': steps[-1].get('f32_nv'),
            'f32_w_last': steps[-1].get('f32_w_last'), 'f64_w_last': steps[-1].get('f64_w_last'),
            'w_over_colnorm': steps[-1].get('w_over_colnorm'),
            'e_n1_before': steps[-2]['e_n1_colnorm'], 'e_n1_after': steps[-1]['e_n1_colnorm'],
            'e_n1_jump_ratio': steps[-1]['e_n1_colnorm'] / steps[-2]['e_n1_colnorm'] if steps[-2]['e_n1_colnorm'] else None,
        },
        'row_errors_top5': sorted(d['final_row_errors'], key=lambda r: -r['e_colnorm'])[:5],
        'd_upd_err_stats': {
            'max': max(abs(s.get('d_upd_err', 0.0)) for s in steps),
            'max_j': max(range(n), key=lambda j: abs(steps[j].get('d_upd_err', 0.0))),
            'median_abs': statistics.median([abs(s.get('d_upd_err', 0.0)) for s in steps]),
        },
    }

json.dump(summary, open('summary.json', 'w'), indent=1)

with open('summary.txt', 'w') as f:
    for tag, s in summary.items():
        f.write(f"== {tag}  m={s['shape']['m']} n={s['n']} k={s['shape']['k']}\n")
        f.write(f"  fidelity: bit_mismatch={s['f32_fidelity']['bit_mismatch_x']}/{s['f32_fidelity']['sol_elems']} max_abs={s['f32_fidelity']['max_abs_x']:.3e}\n")
        rc = s['reference_checks']
        f.write(f"  refs: f64-vs-f80(n-1)={rc['f64_vs_f80_n1_colnorm']:.3e} harness-f64-vs-normalized-f64={rc['harness_f64_vs_normalized_f64_colmax_colnorm']:.3e}\n")
        e = s['e_colnorm']
        f.write(f"  curve: e_colnorm j0={e['j0']:.3e} jmid={e['jmid']:.3e} jlast={e['jlast']:.3e} growth={e['growth_ratio_last_over_first']:.2f}x\n")
        f.write(f"  linear fit: slope={e['linfit_slope_per_step']:.3e}/step R2={e['linfit_r2']:.4f}\n")
        mj = s['max_jump']
        f.write(f"  max jump: j*={mj['j_star']} delta={mj['delta']:.3e} ratio_to_median={mj['ratio_to_median']:.2f}\n")
        f.write(f"  top jumps: {[(q['j'], round(q['delta'], 12)) for q in s['top_jumps']]}\n")
        fe = s['final_last_elem']
        f.write(f"  C[n-1][k-1]: f32={fe['c32_n1']:.9e} f64={fe['c64_n1']:.9e} e_abs={fe['e_abs_vs_f64']:.3e} e_rel={fe['e_rel_vs_f64']:.3e} e_colnorm={fe['e_colnorm_vs_f64']:.3e}\n")
        ij = s['inject']
        f.write(f"  inject: max={ij['max']:.3e}@j{ij['max_j']} 2nd={ij['second']:.3e}@j{ij['second_j']} median={ij['median']:.3e} sum={ij['sum']:.3e} max/sum={ij['max_over_sum']:.3f}\n")
        f.write(f"    top5={[(j, round(ij['top5'][q], 12)) for q, j in enumerate(ij['top5_j'])]}\n")
        pr = s['protect']
        f.write(f"  protect: baseline={pr['baseline']:.3e} best={pr['best']:.3e}@j{pr['best_j']} 2nd={pr['second_best']:.3e}@j{pr['second_j']} median={pr['median']:.3e} worst={pr['worst']:.3e}\n")
        f.write(f"    reduction best={pr['reduction_best']*100:.1f}% median={pr['reduction_median']*100:.1f}% distinct={pr['distinct_values']}\n")
        lm = s['last_step_mechanism']
        f.write(f"  last step j={lm['j']}: d_upd_err={lm['d_upd_err']:.3e} coupling_bound={lm['coupling_bound']:.3e} resid_before={lm['resid_err_before']:.3e} vrest={lm['vrest_frac']:.3f}\n")
        f.write(f"    Vj f32={lm['f32_Vj']:.6f} f64={lm['f64_Vj']:.6f} v0 f32={lm['f32_v0']:.6f} f64={lm['f64_v0']:.6f} nrm={lm['f32_nrm']:.3e} nv={lm['f32_nv']:.3e}\n")
        f.write(f"    w f32={lm['f32_w_last']:.6f} f64={lm['f64_w_last']:.6f} e_n1 {lm['e_n1_before']:.3e} -> {lm['e_n1_after']:.3e} jump={lm['e_n1_jump_ratio']:.1f}x\n")
        f.write(f"  d_upd_err: max={s['d_upd_err_stats']['max']:.3e}@j{s['d_upd_err_stats']['max_j']} median_abs={s['d_upd_err_stats']['median_abs']:.3e}\n")
        f.write(f"  row errors top5: {[(r['row'], round(r['e_colnorm'], 12)) for r in s['row_errors_top5']]}\n\n")
print(open('summary.txt').read())
