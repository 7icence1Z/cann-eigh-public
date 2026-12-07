# -*- coding: utf-8 -*-
"""v3: 杠杆灵敏度 + 追平 rank3 所需的"超额关闭比例"求解"""
import json, io, sys, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
L15 = math.log(1.5)
def cs(r): return 100.0/(1.0+math.log(r)/L15)
board = json.load(open("_tmp_board47.json", encoding="utf-8"))
TB=[t["tbest"] for t in board["testcases"]]
NB=[(16,1),(64,4),(256,4),(15,1),(50,3),(200,3),(16,1),(64,4),(256,4),(15,1),(50,3),(200,3)]
T=[51.87,185.56,189155.68,49.71,153.78,13044.63,53.13,199.17,187579.48,48.77,153.33,13234.21]
R=[t/b for t,b in zip(T,TB)]; S=[cs(r) for r in R]; BASE=sum(S)/12
SC4=[0,3,6,9]; SC8=[0,1,3,4,6,7,9,10]; BIG4=[2,5,8,11]

def total(ts):
    return sum(cs(t/b) for t,b in zip(ts,TB))/12.0
def apply(base_ts, cells, abs_save=None, mul=None, target_r=None):
    ts=list(base_ts)
    for c in cells:
        if target_r is not None: ts[c]=min(ts[c], target_r*TB[c])
        if abs_save is not None: ts[c]=max(ts[c]-abs_save, TB[c])
        if mul is not None:      ts[c]=max(ts[c]*mul, TB[c])
    return ts

print("基线总分 = %.4f   rank3 = 43.97 (需 +%.2f)"%(BASE,43.97-BASE))
print("Σ(8小格)=%.2f (%.1f%%)   Σ(4大格)=%.2f (%.1f%%)"%(sum(S[c] for c in SC8),
      100*sum(S[c] for c in SC8)/sum(S), sum(S[c] for c in BIG4), 100*sum(S[c] for c in BIG4)/sum(S)))
print()
print("="*100); print("J. 四小格 blockDim 20->1~4 的绝对节省（官方空 kernel 地板曲线 p=1:2.72 / p=4:~4.9 / p=20:11.84）"); print("="*100)
for save in (6.9, 8.0, 9.1):
    ts=apply(T,SC4,abs_save=save)
    print("  四小格各减 %.1f 榜面单位 => %.4f (%+.4f) ; t(16)=%.2f 得 %.2f, t(15)=%.2f 得 %.2f"%(
      save,total(ts),total(ts)-BASE,ts[0],T[0]-save,ts[3],T[3]-save))
print()
print("="*100); print("K. 逐杠杆独立收益（单杠杆，与其它杠杆不叠加）"); print("="*100)
lev=[
 ("四小格 blockDim 20->1 (省 9.1)",        apply(T,SC4,abs_save=9.1)),
 ("四小格 blockDim 20->4 (省 6.9)",        apply(T,SC4,abs_save=6.9)),
 ("八小格各提速 1.05x",                    apply(T,SC8,mul=1/1.05)),
 ("八小格各提速 1.10x",                    apply(T,SC8,mul=1/1.10)),
 ("八小格各提速 1.20x",                    apply(T,SC8,mul=1/1.20)),
 ("八小格 -> r=1.2",                       apply(T,SC8,target_r=1.2)),
 ("八小格 -> 榜面可见最优(r=1.02~1.03)",     apply(T,SC8,target_r=1.03)),
 ("四小格 -> 榜面可见最优",                 apply(T,SC4,target_r=1.03)),
 ("四小格 -> tbest",                       apply(T,SC4,target_r=1.0)),
 ("八小格 -> tbest",                       apply(T,SC8,target_r=1.0)),
 ("格2(n=64) 修复到 176.9 且判对",          apply(T,[1],mul=176.9/185.56)),
 ("格2+格8(n=64) 都提到 rank1 水平",        apply(T,[1,7],target_r=1.008)),
 ("n=50 两格 -> r=1.2",                    apply(T,[4,10],target_r=1.2)),
 ("n=50 两格 -> tbest",                    apply(T,[4,10],target_r=1.0)),
 ("n=200 两格各提速 1.48x",                apply(T,[5,11],mul=1/1.48)),
 ("n=256 两格各提速 1.48x",                apply(T,[2,8],mul=1/1.48)),
 ("n=256 两格 -> 10x",                     apply(T,[2,8],mul=1/10.0)),
]
for name,ts in lev:
    print("  %-42s => %8.4f (%+.4f)"%(name,total(ts),total(ts)-BASE))
print()
print("="*100); print("L. 组合路径"); print("="*100)
A=apply(T,SC4,abs_save=9.1)                         # 降核
B=apply(A,[1],mul=176.9/185.56)                     # 格2 修复
C=apply(A,SC8,mul=1/1.05)
D=apply(apply(T,SC4,abs_save=9.1),SC8,mul=1/1.10)
E=apply(T,SC8,mul=1/1.10)
for nm,ts in [("A: 四小格降核(-9.1)",A),("B: A + 格2 按 176.9 修复",B),
              ("C: A + 八小格各再提速 5%",C),("D: 四小格-9.1 且 八小格各提速 10%",D),
              ("E: 只做 八小格各提速 10%（不动 tiling）",E),
              ("F: B + n=50 两格 -> r=1.2",apply(apply(B,[1],mul=176.9/185.56),[4,10],target_r=1.2))]:
    print("  %-46s => %8.4f (%+.4f)  %s"%(nm,total(ts),total(ts)-BASE,"✅过 rank3" if total(ts)>=43.97 else "❌"))
print()
print("="*100); print("M. 追平 rank3 所需：把四小格的「超额 (t-tbest)」关掉多少比例 f"); print("="*100)
def solve(cells, goal=43.97):
    lo,hi=0.0,1.0
    for _ in range(80):
        f=(lo+hi)/2
        ts=list(T)
        for c in cells: ts[c]=TB[c]+(1-f)*(T[c]-TB[c])
        if total(ts)<goal: lo=f
        else: hi=f
    return (lo+hi)/2
for nm,cells in [("只四小格 i=1,4,7,10",SC4),("只八小格 n<=64",SC8),
                 ("只 n=64 两格 i=2,8",[1,7]),("只 n=15/16 四格+格2",[0,1,3,6,9])]:
    f=solve(cells)
    ts=list(T)
    for c in cells: ts[c]=TB[c]+(1-f)*(T[c]-TB[c])
    print("  %-28s f = %.3f  (即把超额砍掉 %.1f%%)"% (nm,f,100*f))
    for c in cells[:4]:
        print("      i=%2d n=%3d  t: %.2f -> %.2f  (r: %.4f -> %.4f)"%(c+1,NB[c][0],T[c],ts[c],R[c],ts[c]/TB[c]))
print()
print("="*100); print("N. 若我方 n<=16 的四格达到冠军/可见最优，分数上限") ; print("="*100)
vis={0:31.85,3:30.61,6:31.59,9:30.41}   # 22 队逐格可见最小
ts=list(T)
for c,v in vis.items(): ts[c]=v
print("  四小格取「榜面可见最小」=> %.4f (%+.4f)"%(total(ts),total(ts)-BASE))
print("  四小格取 tbest           => %.4f (%+.4f)"%(total(apply(T,SC4,target_r=1.0)),total(apply(T,SC4,target_r=1.0))-BASE))
print("  八小格取 tbest, 四格不动   => %.4f (%+.4f)"%(total(apply(T,SC8,target_r=1.0)),total(apply(T,SC8,target_r=1.0))-BASE))
print()
print("="*100); print("O. 逐格「我们 vs 22 队 r 分布」的位次 + 该格满格 100 分的距离"); print("="*100)
passers=[r for r in board["rows"] if all(x["testcase_status"]=="Pass" for x in r["result"])]
print("%3s %4s %9s %10s %8s %10s %10s"%("i","n","r_ours","rank_of_ours","/22","cell","到100还差"))
for c in range(12):
    rs=sorted(r["result"][c]["time"]/TB[c] for r in passers)
    pos=sum(1 for x in rs if x<R[c])+1
    print("%3d %4d %9.4f %10s %8s %10.4f %10.2f"%(c+1,NB[c][0],R[c],"%d/22"%pos,"",S[c],100-S[c]))
