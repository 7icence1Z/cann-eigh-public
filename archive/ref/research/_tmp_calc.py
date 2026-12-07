n=256; B=4; n3=n**3
W1=16.78e6+22.37e6+33.55e6          # components sum
W1b=4.67*n3                          # brief's figure
Wb=B*W1; Wbb=B*W1b
print(f"n^3={n3/1e6:.2f}M  4/3n^3={4/3*n3/1e6:.2f}M  2n^3={2*n3/1e6:.2f}M")
print(f"W1(sum comp)={W1/1e6:.2f}M ({W1/n3:.3f}n3)  brief 4.67n3={W1b/1e6:.2f}M")
print(f"batch FLOP: {Wb/1e6:.1f}M (comp) / {Wbb/1e6:.1f}M (brief)\n")

AIV=40*230.4e9; AIV165=40*211.2e9; CUBE=73.7e12
HBM=800e9; HBM16=1.6e12; L2BW=7.86e12; CORE_BW=109e9
print("== Q1 arithmetic floors ==")
for lbl,w in [("comp72.7",W1),("brief79.0",W1b)]:
    print(f" {lbl}: 1 mat @40AIV={w/AIV*1e6:7.2f}us  batch4={B*w/AIV*1e6:7.2f}us | cube1={w/CUBE*1e6:6.2f} batch={B*w/CUBE*1e6:6.2f}us")
print(f" 910B4@1.65GHz: 1mat={W1/AIV165*1e6:.2f}us batch={B*W1/AIV165*1e6:.2f}us")
print(f" 4-core floor (one mat/core): batch={Wb/(4*230.4e9)*1e6:.1f}us")
print(f" cube w/ 4/20 occupancy (n=256 -> four 128x128 tiles): {B*W1/(CUBE*0.2)*1e6:.1f}us\n")

MiB=1048576; KiB=1024
print("== Q2 traffic ==")
compuls = B*(256*KiB+256*KiB+1*KiB)
print(f" compulsory (read A + write V + w): {compuls/KiB:.0f} KiB = {compuls/MiB:.2f} MiB")
for bw,l in [(HBM,"HBM800"),(HBM16,"HBM1.6T"),(L2BW,"L2_7.86T")]:
    print(f"   {l:9s} {compuls/bw*1e6:7.3f} us")
print()
# tridiag tiled trailing traffic
for p in (32,48,64,128):
    k=n//p; s=sum((n-i*p)**2 for i in range(k))
    print(f" tridiag p={p:3d} k={k}: trailing R+W = {4*2*s/KiB:7.1f} KiB = {4*2*s/MiB:5.2f} MiB")
print()
# D&C
lv=8; Vw=sum((n*n/(2**L)) for L in range(1,lv+1))
print(f" D&C V materialized all levels: {4*Vw/KiB:.0f} KiB = {4*Vw/MiB:.2f} MiB")
Qchain=lv*2*n*n*4
print(f" D&C Q read+write per level x{lv}: {Qchain/KiB:.0f} KiB = {Qchain/MiB:.2f} MiB")
dctot=Qchain+2*4*Vw
print(f" D&C total (naive, V materialized): {dctot/MiB:.2f} MiB/matrix -> batch {B*dctot/MiB:.2f} MiB")
full=compuls+B*(dctot+0.25*MiB)
print(f" full algo naive total (batch): {full/MiB:.2f} MiB")
for bw,l in [(HBM,"HBM800"),(L2BW,"L2_7.86T"),(4*CORE_BW,"4core x109"),(40*CORE_BW,"40core x109")]:
    print(f"   {l:11s} {full/bw*1e6:8.2f} us")
print()
print("== Q3 ratios vs 193 ms ==")
for lbl,t in [("T_arith 1mat@40AIV(8.57)",W1/AIV),("T_arith batch@40AIV",Wb/AIV),
              ("T_arith_cube batch",Wb/CUBE),("T_mem compulsory HBM",compuls/HBM),
              ("T_mem comp L2",compuls/L2BW),("T_mem full-naive HBM",full/HBM),
              ("T_mem full-naive L2",full/L2BW),("T_mem 4core naive",full/(4*CORE_BW)),
              ("tbest 1046.65us",1046.65e-6),("4core arith floor",Wb/(4*230.4e9))]:
    print(f"  193ms / {lbl:24s}({t*1e6:9.2f}us) = {193e-3/t:9.2f}x")
print()
print("== merge layer anomaly ==")
for lbl,fl,per in [("root only 4/3n^3",4/3*n3,4/3*n3),("n^3/layer(brief)",n3,n3)]:
    print(f" {lbl}: {fl/1e6:.2f}MFLOP /19.5ms = {fl/19.5e-3/1e9:.3f} GFLOP/s = {fl/19.5e-3/230.4e9*100:.3f}% of 1 AIV")
lay=2*n*n*4
print(f" per-layer Q traffic {lay/KiB:.0f}KiB /19.5ms = {lay/19.5e-3/1e6:.2f} MB/s = {lay/19.5e-3/HBM*100:.4f}% HBM, {lay/19.5e-3/CORE_BW*100:.3f}% of 1-core DMA")
print()
print("== Q4: 43 us ==")
t=43e-6
print(f" required aggregate = {Wb/t/1e12:.2f} TFLOP/s = {Wb/t/AIV*100:.1f}% of 40-AIV peak")
print(f" (brief framing 1 mat/40 core: {W1/t/1e12:.2f} TFLOP/s = {W1/t/AIV*100:.1f}%)")
print(f" bw needed if full-naive {full/MiB:.1f}MiB: {full/t/1e9:.0f} GB/s (HBM800 -> {full/t/HBM*100:.0f}% of peak; L2 -> {full/t/L2BW*100:.1f}%)")
print(f" per-core if 40 cores: {full/40/t/1e9:.1f} GB/s vs 109 GB/s measured")
print(f" realistic @50% eff: {Wb/(AIV*0.5)*1e6:.1f}us ; @40%: {Wb/(AIV*0.4)*1e6:.1f}us ; @20%: {Wb/(AIV*0.2)*1e6:.1f}us")
print()
print("== Q5 sync ==")
for tau in (0.05,0.14,0.5):
    for nb in (8,16,24):
        print(f"  tau={tau}us x{nb:2d} = {tau*nb:6.2f}us", end="")
    print()