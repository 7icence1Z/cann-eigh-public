import math
L=math.log(1.5)
cs=lambda r:100.0/(1.0+math.log(r)/L)
FLOOR={1:2.72,2:4.16,3:5.96,4:7.42,6:9.20,20:11.84,24:12.66}
C=[("c1",16,1,30.83,51.01),("c7",16,1,30.71,52.41),("c4",15,1,29.70,48.57),("c10",15,1,29.74,47.94),
   ("c5",50,3,108.08,153.15),("c11",50,3,108.30,153.58),("c8",64,4,141.95,198.89),("c2",64,4,145.95,185.05)]
def gain(cells,pick,frac=1.0):
    s=0.0
    for name,n,b,tb,t in cells:
        p=pick(b)
        s+=cs((t-frac*(FLOOR[20]-FLOOR[p]))/tb)-cs(t/tb)
    return s
sm=[c for c in C if c[1]<=16]
print("n<=16 四格 p->1  : sum=%.2f  总分=%+.4f"%(gain(sm,lambda b:1),gain(sm,lambda b:1)/12))
print("n<=16 四格 p->4  : sum=%.2f  总分=%+.4f"%(gain(sm,lambda b:4),gain(sm,lambda b:4)/12))
print("全八格  p=min(b,20): sum=%.2f  总分=%+.4f"%(gain(C,lambda b:min(b,20)),gain(C,lambda b:min(b,20))/12))
print("全八格  统一p=4    : sum=%.2f  总分=%+.4f"%(gain(C,lambda b:4),gain(C,lambda b:4)/12))
for f in (0.25,0.5,0.75,1.0):
    print("地板兑现 %.0f%%: n<=16 p->1 总分=%+.4f | 全八格=%+.4f"%(f*100,gain(sm,lambda b:1,f)/12,gain(C,lambda b:min(b,20),f)/12))
print()
for name,n,b,tb,t in sm:
    for L2,tag in ((1.4,"1.4"),(1.2,"1.2")):
        print("%s r=%.3f -> p=1 后 r=%.4f  (阈值 %s: %s)"%(name,t/tb,(t-9.12)/tb,tag,"达标" if (t-9.12)/tb<=L2 else "差 %.2f"%(t-9.12-L2*tb)))
