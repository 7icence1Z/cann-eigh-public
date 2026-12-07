from pathlib import Path

src = Path(r'D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512\linalg_eigh.cpp')
d = Path(r'D:\cann2026\tools\hostsim\_probeETA')
d.mkdir(exist_ok=True)
for f in ['linalg_eigh_tiling.h', 'tiling_key_linalg_eigh.h']:
    (d / f).write_text((src.parent / f).read_text(encoding='utf-8'), encoding='utf-8')
t = src.read_text(encoding='utf-8')

old_eta = ('        if (etainfo != 0) {                                   // ETA is None\n'
           '            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);\n'
           '            infoOut = 1;\n'
           '            return;\n'
           '        }\n'
           '        eta = tf_get(t, unitTmp + 7);')
new_eta = ('        if (etainfo != 0) {                                   // ETA is None\n'
           '            eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)\n'
           '                                : tf_mul_f(tf_sub(dltlb, tau), 0.5f);\n'
           '        } else {\n'
           '            eta = tf_get(t, unitTmp + 7);\n'
           '        }')
assert t.count(old_eta) == 1, t.count(old_eta)
t = t.replace(old_eta, new_eta)

old_eta2 = ('            if (etainfo != 0) {\n'
            '                dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);\n'
            '                infoOut = 1;\n'
            '                return;\n'
            '            }\n'
            '            eta = tf_get(t, unitTmp + 7);')
new_eta2 = ('            if (etainfo != 0) {\n'
            '                eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)\n'
            '                                    : tf_mul_f(tf_sub(dltlb, tau), 0.5f);\n'
            '            } else {\n'
            '                eta = tf_get(t, unitTmp + 7);\n'
            '            }')
assert t.count(old_eta2) == 1, t.count(old_eta2)
t = t.replace(old_eta2, new_eta2)
(d / 'linalg_eigh.cpp').write_text(t, encoding='utf-8')
print('ETA probe written')
