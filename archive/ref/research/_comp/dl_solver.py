# -*- coding: utf-8 -*-
import urllib.request, os, io

OUT = r'D:\cann2026\ref\research\_solver'
os.makedirs(OUT, exist_ok=True)
BASE = 'https://raw.gitcode.com/cann/ops-solver/raw/master/'
FILES = [
    'docs/zh/cheevj.md',
    'docs/zh/ascendc_ub_primitive_alignment_arch35.md',
    'docs/zh/complex_solver_migration.md',
    'src/cheevj/cheevj_workspace.hpp',
    'src/cheevj/cheevj_host.cpp',
    'src/cheevj/cheevj_kernel.cpp',
    'src/cheevj/kernel/cheevj_block_jacobi.hpp',
    'src/cheevj/kernel/jacobi.hpp',
    'src/cheevj/cheevj_fixed_host.inc',
]
for f in FILES:
    try:
        req = urllib.request.Request(BASE + f, headers={'User-Agent': 'Mozilla/5.0'})
        data = urllib.request.urlopen(req, timeout=60).read()
        local = os.path.join(OUT, f.replace('/', '__'))
        with open(local, 'wb') as fh:
            fh.write(data)
        print('OK   %-56s %8d bytes -> %s' % (f, len(data), os.path.basename(local)))
    except Exception as e:
        print('FAIL %-56s %s' % (f, e))
