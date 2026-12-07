# -*- coding: utf-8 -*-
import math
L15 = math.log(1.5)
def cs(r):
    return 100.0 / (1.0 + math.log(r) / L15)
# floor curve: 官方 A2 Mix 口径空 kernel 地板（p -> 榜面原始时间单位）
FLOOR = {1: 2.72, 2: 4.16, 3: 5.96, 4: 7.42, 6: 9.20, 20: 11.84, 24: 12.66}
CELLS = [
    ("c1",  16, 1, 30.83, 51.01),
    ("c7",  16, 1, 30.71, 52.41),
    ("c4",  15, 1, 29.70, 48.57),
    ("c10", 15, 1, 29.74, 47.94),
    ("c5",  50, 3, 108.08, 153.15),
    ("c11", 50, 3, 108.30, 153.58),
    ("c8",  64, 4, 141.95, 198.89),
    ("c2",  64, 4, 145.95, 185.05),
]
def newp(n, batch):
    return min(batch, 20)
print(f"{'cell':5}{'n':>4}{'bt':>3}{'p':>3}{'floor':>7}{'save':>7}"
      f"{'t_old':>9}{'t_new':>9}{'r_old':>7}{'r_new':>7}{'cs_o':>7}{'cs_n':>7}{'dcs':>7}")
tot = 0.0
tot_h = 0.0
for name, n, b, tb, t in CELLS:
    p = newp(n, b)
    f_old, f_new = FLOOR[20], FLOOR[p]
    save = f_old - f_new
    tn = t - save
    ro, rn = t / tb, tn / tb
    co, cn = cs(ro), cs(rn)
    tot += cn - co
    tot_h += cs(t - 0.5 * save) - co
    print(f"{name:5}{n:>4}{b:>3}{p:>3}{f_new:>7.2f}{save:>7.2f}"
          f"{t:>9.2f}{tn:>9.2f}{ro:>7.4f}{rn:>7.4f}{co:>7.2f}{cn:>7.2f}{cn-co:>7.2f}")
print(f"\n总分增益（全额地板, /12）= {tot/12:+.4f}")
print(f"总分增益（地板打折 50%, /12）= {tot_h/12:+.4f}")
# 仅 n=15/16 四格
sub = [c for c in CELLS if c[1] <= 16]
d4 = sum(cs(c[4] - (FLOOR[20] - FLOOR[1])) - cs(c[4] / c[3]) for c in sub)
print(f"仅 n<=16 四格、p->1：ΣΔcs = {d4:+.2f}  ⇒ 总分 {d4/12:+.4f}")
d4b = sum(cs(c[4] - (FLOOR[20] - FLOOR[4])) - cs(c[4] / c[3]) for c in sub)
print(f"仅 n<=16 四格、p->4：ΣΔcs = {d4b:+.2f}  ⇒ 总分 {d4b/12:+.4f}")
# 只做 p=4 全部八格
tot4 = sum(cs(c[4] - (FLOOR[20] - FLOOR[4])) - cs(c[4] / c[3]) for c in CELLS)
print(f"全八格统一 p=4：{tot4/12:+.4f}")
# 到 r=1.4 / r=1.2 的阈值
print("\n=== 阈值 ===")
for name, n, b, tb, t in CELLS:
    print(f"{name:5} t@r1.4={1.4*tb:8.2f}  t@r1.2={1.2*tb:8.2f}  t_now={t:8.2f}  "
          f"需砍(至1.2)={t-1.2*tb:7.2f}  砍后(p->{newp(n,b)})={t-(FLOOR[20]-FLOOR[newp(n,b)]):8.2f}")
