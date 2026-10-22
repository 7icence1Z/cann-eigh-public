import json, sys
p = sys.argv[1] if len(sys.argv) > 1 else 'c64.json'
d = json.load(open(p))
print('shape', d['shape'])
print('fidelity', d['f32_fidelity'])
print('ref', d['reference_checks'])
print('final', d['final_last_elem'])
print('max_jump', d['max_jump'])
print('top_jumps', d['top_jumps'])
print()
keys = ['j', 'e_colnorm', 'delta_e_colnorm', 'e_n1_colnorm', 'e_n1_rel', 'e_abs_n1',
        'c32_n1', 'c64_n1', 'c32_norm', 'c64_norm', 'f32_v0', 'f64_v0', 'f32_nrm', 'f64_nrm',
        'f32_nv', 'f64_nv', 'f32_Vj', 'f64_Vj', 'vrest_frac', 'f64_vrest_frac',
        'f32_w_last', 'f64_w_last', 'w_over_colnorm', 'resid_err']
lo = int(sys.argv[2]) if len(sys.argv) > 2 else max(0, d['shape']['n'] - 8)
hi = int(sys.argv[3]) if len(sys.argv) > 3 else d['shape']['n']
for st in d['steps'][lo:hi]:
    print(' '.join(f'{k}={st[k]:.4g}' if isinstance(st[k], float) else f'{k}={st[k]}' for k in keys))
