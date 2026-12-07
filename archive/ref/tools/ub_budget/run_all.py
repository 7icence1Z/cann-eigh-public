# -*- coding: utf-8 -*-
"""Run every UB-budget script in order.  The output of this file is the
machine-checked basis of D:\\cann2026\\ref\\research\\W571y_UB_BUDGET_N256.md.

    py -3 run_all.py
"""
import runpy
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

STEPS = [
    ('lapack_ws.py', 'LAPACK declared workspace (LWORK / LIWORK) per routine'),
    ('ub_budget.py', 'UB working set: leaf / merge / accumulate, routes R1-R6, replication'),
    ('gm_traffic.py', 'GM traffic and time: back-transformation, D&C tree, end-to-end bill'),
]


def main():
    for fname, desc in STEPS:
        print('\n' + '#' * 78)
        print('# %s   ---  %s' % (fname, desc))
        print('#' * 78)
        runpy.run_path(os.path.join(HERE, fname), run_name='__main__')


if __name__ == '__main__':
    main()
