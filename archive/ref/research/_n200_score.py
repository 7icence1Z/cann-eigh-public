import math
L=math.log(1.5)
def sc(r):
    if r<=1.0: return 100.0
    return 100.0/(1.0+math.log(r)/L)
tb=[752.51,757.99]; t=[12499.16,12746.56]
cur=[sc(t[i]/tb[i]) for i in range(2)]
print("cur r=",[round(t[i]/tb[i],3) for i in range(2)],"score=",[round(x,4) for x in cur],"sum=",round(sum(cur),4),"total=",round(sum(cur)/12,4))
base=sum(cur)
rows=[("现状",None),("r=8",8),("r=4",4),("r=2",2),("r=1.5",1.5),("r=1.375",1.375),("r=1.076",1.076),("r=1",1.0)]
for name,r in rows:
    if r is None:
        print(f"| 现状 r=16.61/16.82 | - | {cur[0]:.2f} | {cur[1]:.2f} | {base:.2f} | +0 | +0 |")
        continue
    s=sc(r); d=2*s-base
    print(f"| {name} | {16.610/r:.2f}x | {s:.2f} | {s:.2f} | {2*s:.2f} | +{d:.2f} | +{d/12:.4f} |")
print()
# 需要的倍数
for r in (8,4,2,1.5,1.0):
    print(f"r={r}: 需要 {16.610/r:.2f}x 提速 (t -> {r*752.51:.1f} 单位)")
print()
# 峰值与可达性
lane=64; f=1.8e9; cores=40
peak_mac=cores*lane*f
print(f"40核峰值 = {peak_mac/1e12:.4f} T MAC/s = {2*peak_mac/1e12:.4f} TFLOP/s")
mac_txt=5.33*200**3; mac_ins=5.75e7
print(f"教科书 MAC/矩阵 = 5.33n^3 = {mac_txt:.3e}; 我方静态计数 = {mac_ins:.3e} (膨胀 {mac_ins/mac_txt:.2f}x)")
for unit in (1800,1983):
    tb_cyc=752.51*unit
    need=3*mac_txt/tb_cyc*1e9
    print(f"[unit={unit}] tbest={tb_cyc:.3e} cyc -> 需要 {need/1e9:.1f} GMAC/s = {need/peak_mac*100:.2f}% of 40核峰值; 单核需 {need/3/peak_mac*40*100:.0f}% of 单核峰值")
ours=12499.16*1800
print(f"我方: 3核 x {mac_ins/ (ours/f*1e0) /1e9:.2f} GMAC/s ...")
per=mac_ins/(ours/f)
print(f"我方每核吞吐 = {per/1e9:.3f} GMAC/s = {per/(peak_mac/40)*100:.3f}% of 单核峰值")
print(f"我方 ALU 下限(同指令数,4拍/条) = {287900*4:.3e} cyc = {287900*4/1800:.0f} 单位 => r={287900*4/1800/752.51:.2f}")
print(f"  8拍/条 => {287900*8/1800:.0f} 单位 => r={287900*8/1800/752.51:.2f}")
