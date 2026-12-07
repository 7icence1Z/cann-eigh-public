import math
LN15=math.log(1.5)
def cs(r): return 100.0/(1.0+math.log(r)/LN15)
# official A2 Mix empty-kernel curve (board original time units)
CURVE={1:2.72,2:4.16,8:5.96,10:7.42,16:9.20,20:11.84,24:12.66}
def floor(p):
    ks=sorted(CURVE)
    if p<=ks[0]: return CURVE[ks[0]]*p/ks[0]
    for a,b in zip(ks,ks[1:]):
        if a<=p<=b: return CURVE[a]+(CURVE[b]-CURVE[a])*(p-a)/(b-a)
    return CURVE[ks[-1]]
CEL=[(1,16,30.83,51.01,1),(2,64,145.95,185.05,4),(4,15,29.70,48.57,1),(5,50,108.08,153.15,3),
     (7,16,30.71,52.41,1),(8,64,141.95,198.89,4),(10,15,29.74,47.94,1),(11,50,108.30,153.58,3)]
base=[t/tb for i,n,tb,t,p in CEL]
cur=sum(cs(x) for x in base)/12
print("blockDim = min(batch,20) alone, official A2 floor ruler:")
print(f"{'i':>3} {'n':>4} {'t':>8} {'新t':>8} {'新r':>8} {'目标@1.2':>9} {'仍差':>7} {'该格得分->':>12}")
rr=[]
for i,n,tb,t,b in CEL:
    save=CURVE[20]-floor(b)
    t2=t-save; r2=t2/tb; rr.append(r2)
    print(f"{i:>3} {n:>4} {t:>8.2f} {t2:>8.2f} {r2:>8.4f} {1.2*tb:>9.2f} {t2-1.2*tb:>7.2f} {cs(r2):>12.2f}")
s=sum(cs(x) for x in rr)/12
other=[t/tb for i,n,tb,t,p in [(3,256,1046.13,192802.72,20),(6,200,752.51,12499.16,40),(9,256,1047.99,188021.82,20),(12,200,757.99,12926.98,40)]]
tot=(sum(cs(x) for x in rr)+sum(cs(x) for x in other))/12
print(f"\n八小格得分和/12 部分 -> 总分 = {tot:.4f}  (现状 36.9655, 增益 {tot-36.9655:+.4f})")
print(f"官方尺子 p=40 外推地板 = {floor(40):.2f}  (n=200 现 blockDim=40 不变)")
print(f"本仓 fit 扫程模型的地板 10.8 ; 官方 p=20 = 11.84 ; 第三方 0.04/核 -> {0.04*20:.2f}")
