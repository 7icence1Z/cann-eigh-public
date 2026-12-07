# -*- coding: utf-8 -*-
"""W571y_CELL_TIMES.md 的算术后端 v2（修 0-based 索引 bug）。
分数公式: score = (1/12) * sum_{i=1..12} 100/(1+log_1.5(t_i/tbest_i))
索引约定: 本文件一律用 0-based 内部索引 c = 0..11；打印时格号 = c+1。
"""
import json, io, sys, math

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
L15 = math.log(1.5)

def cs(r):            # cell score
    return 100.0 / (1.0 + math.log(r) / L15)

def dL(r):            # d(cell score)/d(ln r)
    L = math.log(r) / L15
    return -100.0 / (L15 * (1.0 + L) ** 2)

board = json.load(open("_tmp_board47.json", encoding="utf-8"))
fresh = json.load(open("_score_board47_raw.json", encoding="utf-8"))
TB = [t["tbest"] for t in board["testcases"]]
assert TB == [t["tbest"] for t in fresh["testcases"]]
NB = [(16,1),(64,4),(256,4),(15,1),(50,3),(200,3),(16,1),(64,4),(256,4),(15,1),(50,3),(200,3)]
WORK = [b*n**3 for n,b in NB]

# ---- 我方三次实测（同一 kernel 家族的不同提交）----
OURS = {
 "36.29@00:26 榜面": [52.95,186.14,190045.94,50.06,154.12,12750.09,53.95,200.41,185623.09,49.37,154.45,13122.65],
 "36.61@02:30 榜面": [51.87,185.56,189155.68,49.71,153.78,13044.63,53.13,199.17,187579.48,48.77,153.33,13234.21],
 "0@02:54 榜面(WA)": [51.97,176.90,0,0,0,0,0,0,0,0,0,0],
}
T = OURS["36.61@02:30 榜面"]
R = [t/b for t,b in zip(T,TB)]
S = [cs(r) for r in R]
BASE = sum(S)/12.0

print("="*118)
print("A. 公式校验：02:30 榜上 22 个 12/12 Pass 行，用 tbest 与逐格 time 重算 score")
print("="*118)
errs=[]
for row in board["rows"]:
    if any(x["testcase_status"]!="Pass" for x in row["result"]): continue
    calc = sum(cs(x["time"]/b) for x,b in zip(row["result"],TB))/12.0
    errs.append((abs(calc-row["score"]), row["rank"], row["score"], calc))
errs.sort(reverse=True)
print("n=%d 行；最大误差 %.6f (rank %d: 榜面 %.2f / 复算 %.4f)；>0.01 的行数 = %d"
      % (len(errs), errs[0][0], errs[0][1], errs[0][2], errs[0][3], sum(1 for e in errs if e[0]>0.01)))

print()
print("="*118)
print("B. 12 格完整表（基线 = 36.61 那次提交；榜面单位）")
print("="*118)
print("%3s %4s %5s %10s %9s %13s %8s %9s %9s %8s %8s %10s %8s %9s"%(
 "i","n","btch","W=B·n^3","tbest","t","r","L","cell","/12","slope","t@r=1.2","gain12","x_need"))
for c in range(12):
    n,b = NB[c]
    print("%3d %4d %5d %10d %9.2f %13.2f %8.4f %9.4f %9.4f %8.4f %8.3f %10.2f %8.4f %9.2f"%(
      c+1,n,b,WORK[c],TB[c],T[c],R[c],math.log(R[c])/L15,S[c],S[c]/12,dL(R[c]),1.2*TB[c],
      (cs(1.2)-S[c])/12, T[c]/(1.2*TB[c])))
print("-"*118)
print("Σcell=%.4f  /12=%.4f  (榜面 36.61)"%(sum(S),BASE))

print()
print("="*118)
print("C. 表格 1：字面「r -> 1.2」阶梯（按 gain 降序）—— ⚠ 含不可达格，见 x_need 列")
print("="*118)
for c in sorted(range(12), key=lambda c:-(cs(1.2)-S[c])):
    print("i=%2d n=%3d r=%9.4f  gain=%+7.4f  需提速 %7.2fx  (t %12.2f -> %9.2f)  可达性=%s"%(
      c+1,NB[c][0],R[c],(cs(1.2)-S[c])/12,T[c]/(1.2*TB[c]),T[c],1.2*TB[c],
      "不可达" if T[c]/(1.2*TB[c])>1.5 else "可达"))

print()
print("="*118)
print("D. 表格 2：单位工程量回报 —— 每格「自身提速 1.2 倍」(t->t/1.2) 与「提速 1.5 倍」的分数增益")
print("="*118)
print("%3s %4s %9s %9s %11s %11s %9s %9s"%("i","n","r","slope","gain@x1.2","gain@x1.5","gain@x2","gain@x3"))
tot12_1_2=tot12_1_5=0.0
for c in sorted(range(12), key=lambda c:-(cs(R[c]/1.2)-S[c])):
    g12=(cs(R[c]/1.2)-S[c])/12; g15=(cs(R[c]/1.5)-S[c])/12
    g2=(cs(R[c]/2.0)-S[c])/12;  g3=(cs(R[c]/3.0)-S[c])/12
    tot12_1_2+=g12; tot12_1_5+=g15
    print("%3d %4d %9.4f %9.3f %+11.4f %+11.4f %+9.4f %+9.4f"%(c+1,NB[c][0],R[c],dL(R[c]),g12,g15,g2,g3))
print("-"*118)
print("全部 12 格同时提速 1.2 倍 => 总分 +%.4f" % tot12_1_2)
print("全部 12 格同时提速 1.5 倍 => 总分 +%.4f" % tot12_1_5)

print()
print("="*118)
print("E. 情景表（0-based 已修正）")
print("="*118)
def scen(name, tgt):
    """tgt: c -> 目标 r（None 表示不动）"""
    s=0.0
    for c in range(12):
        r_new = R[c] if tgt.get(c) is None else min(tgt[c], R[c])
        s+=cs(r_new)
    print("%-52s => %8.4f  (%+.4f)"%(name, s/12.0, s/12.0-BASE))
SC4=[0,3,6,9]; SC8=[0,1,3,4,6,7,9,10]
scen("基线（不动）", {})
scen("四小格 i=1,4,7,10 -> r=1.2", {c:1.2 for c in SC4})
scen("四小格 i=1,4,7,10 -> r=1.0 (tbest)", {c:1.0 for c in SC4})
scen("n=16 两格 i=1,7 -> r=1.0 (tbest)", {0:1.0,6:1.0})
scen("n=16 两格 i=1,7 -> r=1.2", {0:1.2,6:1.2})
scen("n=15 两格 i=4,10 -> r=1.0 (tbest)", {3:1.0,9:1.0})
scen("八个小格(n<=64) -> r=1.2", {c:1.2 for c in SC8})
scen("八个小格(n<=64) -> r=1.05", {c:1.05 for c in SC8})
scen("n=50 两格 i=5,11 -> r=1.0", {4:1.0,10:1.0})
scen("n=50 两格 i=5,11 -> r=1.2", {4:1.2,10:1.2})
scen("n=64 两格 i=2,8 -> r=1.007/1.010(=rank1)", {1:146.92/TB[1],7:143.34/TB[7]})
scen("n=64 两格 i=2,8 -> r=1.2", {1:1.2,7:1.2})
scen("n=200 两格 i=6,12 -> r=1.2", {5:1.2,11:1.2})
scen("n=256 两格 i=3,9 -> r=1.2", {2:1.2,8:1.2})
scen("n=256 两格 i=3,9 -> 提速 1.48 倍", {2:R[2]/1.48,8:R[8]/1.48})
scen("n=200 两格 i=6,12 -> 提速 1.48 倍", {5:R[5]/1.48,11:R[11]/1.48})
R1=[34.3,146.92,1438.07,32.59,108.08,809.66,34.63,143.34,1439.93,32.48,108.3,806.59]
R2=[31.85,184.28,1046.13,30.61,146.66,793.63,31.59,185.95,1047.99,30.41,144.23,783.58]
scen("追平 rank1 尼古（12 格时间全抄）", {c:R1[c]/TB[c] for c in range(12)})
scen("追平 rank2 只想放假（12 格时间全抄）", {c:R2[c]/TB[c] for c in range(12)})
scen("查可达上限：八小格 -> rank2 的小格时间", {c:R2[c]/TB[c] for c in SC8})

print()
print("="*118)
print("F. 我方 4 小格的「超额」是否恒定?(t - tbest)")
print("="*118)
for c in SC4:
    print("i=%2d n=%2d  tbest=%8.2f  t=%8.2f  t-tbest=%+8.2f  (t-tbest)/tbest=%+7.3f"%(c+1,NB[c][0],TB[c],T[c],T[c]-TB[c],T[c]/TB[c]-1))
d4=[T[c]-TB[c] for c in SC4]
print("四小格 (t-tbest): mean %.2f  min %.2f  max %.2f  spread %.1f%%"%(
  sum(d4)/4, min(d4), max(d4), 100*(max(d4)-min(d4))/(sum(d4)/4)))
for c in [1,4,7,10,5,11]:
    print("i=%2d n=%3d  t-tbest=%+10.2f"%(c+1,NB[c][0],T[c]-TB[c]))

print()
print("="*118)
print("G. 拟合 t = F + c*W^gamma（W=batch*n^3）——分离固定开销 F")
print("="*118)
def fit(pts):
    best=None
    for gi in range(200, 30001):
        g=gi/10000.0
        xs=[w**g for w,_ in pts]; ys=[t for _,t in pts]
        k=len(xs); mx=sum(xs)/k; my=sum(ys)/k
        den=sum((x-mx)**2 for x in xs)
        if den==0: continue
        b=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/den
        a=my-b*mx
        sse=sum((a+b*x-y)**2 for x,y in zip(xs,ys))
        if best is None or sse<best[0]: best=(sse,g,a,b)
    return best
print("-- 冠军 tbest 的 6 个点（n=15/16/50/64/200/256）--")
ptsA=[(WORK[c], (TB[c]+TB[c+ (3 if c in(0,1,2) else 0)])/2) for c in (0,1,2,3,4,5)]
ptsA=[(WORK[3],(TB[3]+TB[9])/2),(WORK[0],(TB[0]+TB[6])/2),(WORK[4],(TB[4]+TB[10])/2),
      (WORK[1],(TB[1]+TB[7])/2),(WORK[5],(TB[5]+TB[11])/2),(WORK[2],(TB[2]+TB[8])/2)]
sse,g,a,b=fit(ptsA)
print("  t = %.3f + %.6e * W^%.3f   (SSE=%.2f, rms=%.3f)"%(a,b,g,sse,math.sqrt(sse/6)))
for w,t in sorted(ptsA):
    print("    W=%9d  tbest=%8.2f  fit=%8.2f  resid=%+7.2f"%(w,t,a+b*w**g,t-a-b*w**g))
print("-- 纯幂律 t = b*W^gamma（无截距）--")
g2=math.exp(sum(math.log(t) for _,t in ptsA)/6)
import statistics
lx=[math.log(w) for w,_ in ptsA]; ly=[math.log(t) for _,t in ptsA]
mx=sum(lx)/6; my=sum(ly)/6
gm=sum((x-mx)*(y-my) for x,y in zip(lx,ly))/sum((x-mx)**2 for x in lx)
lb=my-gm*mx
print("  t = %.4f * W^%.4f"%(math.exp(lb),gm))
for w,t in sorted(ptsA):
    f=math.exp(lb)*w**gm
    print("    W=%9d  tbest=%8.2f  fit=%8.2f  resid=%+7.2f (%+.2f%%)"%(w,t,f,t-f,100*(t-f)/t))
print()
print("-- 我方 aLine 路径 4 个点（n=15,16,50,64 —— 同一路径）--")
ptsB=[(WORK[c],(T[c]+T[c2])/2) for c,c2 in ((3,9),(0,6),(4,10),(1,7))]
sse,g,a,b=fit(ptsB)
print("  t = %.3f + %.6e * W^%.3f   (SSE=%.2f)"%(a,b,g,sse))
for w,t in sorted(ptsB):
    print("    W=%9d  t_ours=%8.2f  fit=%8.2f  resid=%+7.2f"%(w,t,a+b*w**g,t-a-b*w**g))
print("  => 我方固定开销 F ≈ %.2f 榜面单位" % a)

print()
print("="*118)
print("H. 我方同一 kernel 3 次提交的逐格抖动（噪声地板）")
print("="*118)
k=list(OURS.keys())
print("%3s %4s %12s %12s %12s %10s"%("i","n",k[0][:11],k[1][:11],k[2][:11],"极差%"))
for c in range(12):
    v=[OURS[kk][c] for kk in k]
    vv=[x for x in v if x>0]
    rng=100*(max(vv)-min(vv))/min(vv) if len(vv)>1 else float('nan')
    print("%3d %4d %12.2f %12.2f %12.2f %10.2f"%(c+1,NB[c][0],v[0],v[1],v[2],rng))

print()
print("="*118)
print("I. 复核任务书里的两个数")
print("="*118)
print("任务书: 四小格统一 1.2x => +9.85 ; 本复算 = %+.4f" % sum((cs(1.2)-S[c])/12 for c in SC4))
print("任务书: n=16 单独打到 tbest => +9.55 ; 本复算(n=16 两格) = %+.4f" % sum((100-S[c])/12 for c in (0,6)))
print("任务书: n=256 两格打到 1.48x => +0.09 ; 本复算 = %+.4f" %
      sum((cs(R[c]/1.48)-S[c])/12 for c in (2,8)))
