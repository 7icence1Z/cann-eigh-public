import math
LN15=math.log(1.5)
def cs(r): return 100.0/(1.0+math.log(r)/LN15)
CURVE={1:2.72,2:4.16,8:5.96,10:7.42,16:9.20,20:11.84,24:12.66}
def floor(p):
    ks=sorted(CURVE)
    if p<=ks[0]: return CURVE[ks[0]]*p/ks[0]
    for a,b in zip(ks,ks[1:]):
        if a<=p<=b: return CURVE[a]+(CURVE[b]-CURVE[a])*(p-a)/(b-a)
    return CURVE[ks[-1]]
CEL=[(1,16,30.83,51.01,1),(2,64,145.95,185.05,4),(4,15,29.70,48.57,1),(5,50,108.08,153.15,3),
     (7,16,30.71,52.41,1),(8,64,141.95,198.89,4),(10,15,29.74,47.94,1),(11,50,108.30,153.58,3)]
other=[(3,256,1046.13,192802.72),(6,200,752.51,12499.16),(9,256,1047.99,188021.82),(12,200,757.99,12926.98)]
o=sum(cs(t/tb) for i,n,tb,t in other)
base=sum(cs(t/tb) for i,n,tb,t,p in CEL)/12+o/12
print(f"base={base:.4f}")
print(f"{'兑现率':>8} {'八小格新分':>12} {'总分':>9} {'Δ':>8} {'r≤1.4格数':>10} {'r≤1.2格数':>10}")
for f in (0,0.25,0.5,0.75,1.0):
    rs=[];n14=0;n12=0
    for i,n,tb,t,p in CEL:
        t2=t-f*(CURVE[20]-floor(p)); r2=t2/tb; rs.append(r2)
        if r2<=1.4: n14+=1
        if r2<=1.2: n12+=1
    tot=(sum(cs(x) for x in rs)+o)/12
    print(f"{f:>8.0%} {sum(cs(x) for x in rs)/12:>12.4f} {tot:>9.4f} {tot-base:>+8.4f} {n14:>10} {n12:>10}")
print()
print("若冠军的地板是 0（tbest 的拟合地板），而对抗尺子 0.04/核(0.8) 成立，则兑现率只有 0.8/9.12=8.8%:")
for f in (0.088,):
    rs=[t*(1)/tb for i,n,tb,t,p in CEL]
    rs=[(t-f*(CURVE[20]-floor(p)))/tb for i,n,tb,t,p in CEL]
    tot=(sum(cs(x) for x in rs)+o)/12
    print(f"  兑现率 8.8% -> 总分 {tot:.4f}  Δ={tot-base:+.4f}")
