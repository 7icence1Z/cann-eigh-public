# -*- coding: utf-8 -*-
"""把 pr（precision ratio）还原成分数，推定分母 = 该 case 的输出元素总数。"""
import json
import pathlib
from fractions import Fraction

SEM = [
    ("W29-V703-fullff-nozero", {"c0": 1.0, "c1": 0.0, "c2": 0.7516276041666666, "c3": 0.0,
                                "c4": 0.0, "c5": 0.0, "c6": 0.0, "c7": 0.0, "c8": 0.0}),
    ("W29-V705-c0c2-probe", {"c0": 0.984375, "c1": 0.998046875, "c2": 0.7496744791666667,
                             "c3": 0.9777777777777777, "c4": 0.9966666666666667,
                             "c5": 0.9995833333333334, "c6": 0.984375}),
    ("W29-V706-c0-cond", {"c0": 1.0, "c1": 0.998046875, "c2": 0.990234375,
                          "c3": 0.9777777777777777, "c4": 0.9966666666666667,
                          "c5": 0.9995833333333334, "c6": 0.0}),
    ("W29-V708-tau-nozero", {"c0": 1.0, "c1": 0.0, "c2": 0.994141, "c3": 0.0,
                             "c4": 0.0, "c5": 0.0, "c6": 0.0}),
]

CAND = [16, 32, 45, 60, 64, 100, 128, 256, 300, 512, 1024, 1536, 2048, 2400, 3072, 4096, 6144, 12288]


def denoms(v, tol=2e-9):
    out = []
    for d in CAND:
        x = v * d
        if abs(x - round(x)) < tol * max(1.0, d):
            out.append((d, int(round(x))))
    # 也试最大 65536 的任意分母
    if not out:
        for d in range(1, 65537):
            if abs(v * d - round(v * d)) < 1e-9:
                out.append((d, int(round(v * d))))
                break
    return out


print("=== pr → 分数还原 ===")
for name, cases in SEM:
    print(f"\n{name}")
    for c, v in cases.items():
        if v in (0.0, 1.0):
            print(f"  {c:<4} {v}")
            continue
        f = Fraction(v).limit_denominator(65536)
        cands = denoms(v)
        s = ", ".join(f"{n}/{d}" for d, n in cands[:4])
        print(f"  {c:<4} {v:<22} = {f.numerator}/{f.denominator:<6} 候补分母: {s}")

print("\n=== 分母假设：n·k·batch，k=4 ===")
for n in (16, 25, 32, 45, 64, 100, 128, 256):
    for b in (1, 2, 3):
        for k in (1, 3, 4, 5, 8, 12):
            t = n * k * b
            if t in (64, 45, 300, 512, 2400, 3072):
                print(f"  total={t:<5} n={n:<4} k={k:<3} batch={b}")
