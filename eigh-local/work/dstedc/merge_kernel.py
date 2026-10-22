#!/usr/bin/env python3
"""把 work/dstedc/kernel_parts/*.cpp 按 ORDER 插入 kernel 锚点（dlasr 注释前）。

BASE 为不含 parts 的 kernel（work/dstedc/kernel_base_vSMLSIZ25.cpp，含 dlaed5）。
每次从 BASE 重建 ⇒ 幂等，可反复运行。
"""
import sys

ROOT = '/home/wzh/go/cannjudge/eigh'
BASE = f'{ROOT}/work/dstedc/kernel_base_vSMLSIZ25.cpp'
PDIR = f'{ROOT}/work/dstedc/kernel_parts'
TARGET = f'{ROOT}/submit/code/op_kernel/linalg_eigh.cpp'
ORDER = ['M1DDlaed6.cpp', 'M1DDlaed4.cpp', 'M1DDlaed3.cpp', 'M1DDlaed2.cpp', 'M1DDlaed1.cpp', 'M1DDlaed0.cpp']
ANCHOR = '// ============================================================================\n// LAPACK dlasr('


def main():
    base = open(BASE).read()
    n = base.count(ANCHOR)
    if n != 1:
        print(f'ANCHOR 计数异常: {n}')
        return 1
    parts = []
    for p in ORDER:
        parts.append(open(f'{PDIR}/{p}').read().rstrip() + '\n\n')
    out = base.replace(ANCHOR, ''.join(parts) + ANCHOR)
    open(TARGET, 'w').write(out)
    print(f'merged {len(ORDER)} parts -> {TARGET} ({len(out.splitlines())} lines)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
