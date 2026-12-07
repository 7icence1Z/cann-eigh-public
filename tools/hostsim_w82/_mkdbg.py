from pathlib import Path

src = Path(r'D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512\linalg_eigh.cpp')
d = Path(r'D:\cann2026\tools\hostsim\_probeDBG')
d.mkdir(exist_ok=True)
for f in ['linalg_eigh_tiling.h', 'tiling_key_linalg_eigh.h']:
    (d / f).write_text((src.parent / f).read_text(encoding='utf-8'), encoding='utf-8')
t = src.read_text(encoding='utf-8')
t = t.replace('#include "linalg_eigh_tiling.h"', '#include "linalg_eigh_tiling.h"\n#include <cstdio>', 1)

old_eta = ('            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);\n'
           '            infoOut = 1;\n'
           '            return;')
new_eta = ('            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);\n'
           '            infoOut = 1;\n'
           '            fprintf(stderr, "[D4-ETAFAIL] n=%ld i=%ld orgati=%d niter=%ld rhoinv=%g\\n",'
           ' (long)n, (long)i, (int)orgati, (long)niter, (double)rhoinv.hi);\n'
           '            return;')
assert t.count(old_eta) == 1, t.count(old_eta)
t = t.replace(old_eta, new_eta)
old_eta2 = ('                dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);\n'
            '                infoOut = 1;\n'
            '                return;')
new_eta2 = ('                dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);\n'
            '                infoOut = 1;\n'
            '                fprintf(stderr, "[D4-ETAFAIL2] n=%ld i=%ld orgati=%d niter=%ld rhoinv=%g\\n",'
            ' (long)n, (long)i, (int)orgati, (long)niter2, (double)rhoinv.hi);\n'
            '                return;')
assert t.count(old_eta2) == 1, t.count(old_eta2)
t = t.replace(old_eta2, new_eta2)

old_nc = ('    info = 1;                                                 // 蓝本 678\u2013680\uff1a\u672a\u6536\u655b\n'
          '    dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);\n'
          '    infoOut = info;\n')
new_nc = old_nc + ('    fprintf(stderr, "[D4-NOCONV] n=%ld i=%ld orgati=%d niter=%ld tau=%g w=%g\\n",'
                   ' (long)n, (long)i, (int)orgati, (long)niter, (double)tau.hi, (double)w.hi);\n')
assert t.count(old_nc) == 1, t.count(old_nc)
t = t.replace(old_nc, new_nc)
(d / 'linalg_eigh.cpp').write_text(t, encoding='utf-8')
print('patched ok')
