# -*- coding: utf-8 -*-
# 冗余拓扑 / UB 布局 / bank / 成本模型 计算器（只读计算，不碰 kernel 源码）
import math

DB = 32                     # DataBlock = 32 B
UB_TOTAL = 188416           # 每 AIV 核可用 UB（题给）
f = 1.65e9                  # 910B4 实测主频
N_AIV, N_AIC = 40, 20
LANE = 64                   # AIV fp32 FMA/cycle/core
AIV_MAC = N_AIV * LANE * f  # 4.224e12 MAC/s
AIC_MAC = 73.73e12 / 2 / 1.8e9 * 1.65e9 / 2 * N_AIC  # 见下注释
BW_CORE = 109e9             # 单 AIV GM->UB 实测
BW_L2 = 7.86e12
BW_HBM = 800e9

n, b = 256, 32
NX = 32
npanel = (n - NX) // b      # 7

print("=" * 78)
print("0. 基本量")
print("=" * 78)
print(f"AIV 单核 MAC/s        = {LANE*f/1e9:.2f} G-MAC/s")
print(f"40 AIV 合计 MAC/s     = {AIV_MAC/1e12:.3f} T-MAC/s  ({2*AIV_MAC/1e12:.2f} TFLOP/s)")
# 910B3: 73.73 TFLOP/s @20 AIC @1.8GHz -> 每 AIC 3.6865 TFLOP/s; @1.65GHz 折算
aic_flops_18 = 73.73e12 / N_AIC
aic_flops_165 = aic_flops_18 * (1.65 / 1.8)
print(f"AIC 单核 TFLOP/s      = {aic_flops_18/1e12:.3f} @1.8GHz -> {aic_flops_165/1e12:.3f} @1.65GHz")
print(f"20 AIC 合计 TFLOP/s   = {aic_flops_165*N_AIC/1e12:.2f}  (fp32 原生 Cube)")
AIC_MAC = aic_flops_165 * N_AIC / 2
print(f"20 AIC 合计 T-MAC/s   = {AIC_MAC/1e12:.2f}")
print(f"面板数 (n-{NX})/{b}     = {npanel}   尾巴 = {n-((n-NX)//b)*b-NX}")

print()
print("=" * 78)
print("1. 每核 UB 布局（n=256, b=32, 行带 m=7；行距补到 33 DataBlock）")
print("=" * 78)
ROWPAD = 33 * DB            # 256 fp32 = 1024 B = 32 DB -> 补 1 DB = 1056 B


def align512(x):
    return (x + 511) // 512 * 512


def gcd_pace(blkstride):
    return max(1, math.gcd(blkstride, 16) // 2)


bufs = [
    # name, bytes_unpadded, rowbytes, blkStride(DB) for hot access, 说明
    ("V  (b x n, 反射子为主)", b * n * 4, ROWPAD, 1, "行内连续 axpy：blkStride=1"),
    ("W  (b x n, WY 的 W)", b * n * 4, ROWPAD, 1, "行内连续 axpy：blkStride=1"),
    ("T  (b x b)", b * b * 4, 5 * DB, 5, "列访问 (T^T)：步长 5 DB"),
    ("S1 (秩-2k 中间量 b x m 的一份)", 0, 0, 1, "复用 W，不单独占"),
    ("A tile (band 7 x n, 双缓冲 2 份)", 7 * n * 4 * 2, ROWPAD, 1, "行内连续"),
    ("p / 临时向量 (2 x n)", 2 * n * 4, ROWPAD, 1, "行内连续"),
]
off = 0
rows = []
for name, raw, rowb, bs, note in bufs:
    if name.startswith("S1"):
        rows.append((name, 0, 0, 0, note, "-"))
        continue
    # 行距补齐后的实际占用
    if name.startswith("A tile"):
        nrow = 14
        real = nrow * ROWPAD
    elif name.startswith("p /"):
        nrow = 2
        real = nrow * ROWPAD
    elif name.startswith("T"):
        nrow = b
        real = nrow * rowb
    else:
        nrow = b
        real = nrow * ROWPAD
    start = align512(off)
    rows.append((name, nrow, real, start, note, f"{gcd_pace(bs)} 拍"))
    off = start + real
    off = align512(off)

print(f"{'buffer':34s}{'行数':>4s}{'实占B':>9s}{'起始(512B对齐)':>15s}{'冲突拍':>7s}")
for name, nrow, real, start, note, pace in rows:
    if start == "-":
        print(f"{name:34s}{'-':>4s}{'-':>9s}{'-':>15s}{'-':>7s}")
    else:
        print(f"{name:34s}{nrow:>4d}{real:>9d}{start:>15d}{pace:>7s}")
print(f"{'合计':34s}{'':>4s}{off:>9d}{'  / 188416 = ' + f'{off/UB_TOTAL*100:.1f}%':>15s}")
print(f"未补行距的口径（题给 85 KB 那张表）: {(b*n*4*2 + b*b*4 + 7*n*4*2 + 2*n*4)} B = "
      f"{(b*n*4*2 + b*b*4 + 7*n*4*2 + 2*n*4)/1024:.1f} KB "
      f"({(b*n*4*2 + b*b*4 + 7*n*4*2 + 2*n*4)/UB_TOTAL*100:.0f}%)")
print(f"b=64 情形 V+W 已 = {2*64*n*4} B = {2*64*n*4/1024:.0f} KB -> 占 {2*64*n*4/UB_TOTAL*100:.0f}%")

print()
print("=" * 78)
print("2. bank 判据表：单 Repeat 拍数 = max(1, gcd(blkStride,16)/2)")
print("=" * 78)
for bs in [1, 2, 4, 5, 8, 16, 17, 32, 33]:
    g = math.gcd(bs, 16)
    print(f"  blkStride={bs:>3d} DB ({bs*DB:>5d} B)  组号跨度={bs%16:>2d}  -> {gcd_pace(bs)} 拍")
print("  组号 = (addr>>5) & 0xF ; 2201: 48 bank x 128 row x 32 B, 16 group x 3 bank")

print()
print("=" * 78)
print("3. 每核数据依赖与冗余量（行带 m=7）")
print("=" * 78)
panel_B = n * b * 4                      # 单个面板 m x b（m≈n）
print(f"单个面板 (n x b)      = {panel_B} B = {panel_B/1024:.0f} KB")
tot = sum((n - k * b) * b * 4 for k in range(npanel))
print(f"7 个面板合计每核要读   = {tot} B = {tot/1024:.0f} KB  (V+W 则 x2 = {2*tot/1024:.0f} KB)")
print(f"每核自己的行带 A22    = {7*n*4} B = {7*n*4/1024:.1f} KB")
# 面板 QR 的 MAC：SUM 2*m*b^2 /2  ≈ m*b^2
qr = sum((n - k * b) * b * b for k in range(npanel))
print(f"面板 QR (Householder) MAC per 面板合计 = {qr/1e6:.2f} M MAC")
print(f"  在 1 个 AIV 核上(100% eff) = {qr/(LANE*f)*1e6:.1f} us")
print(f"  在 40 核冗余(每核都算)     = {qr/(LANE*f)*1e6:.1f} us (墙钟不变)")
print(f"  在 1 个 AIC 核上(100% eff) = {qr/(AIC_MAC/N_AIC)*1e6:.2f} us")
# 尾块更新 SYR2K
syr2k = sum(3 * b * (n - k * b - b) ** 2 for k in range(npanel))   # raw MAC (SY2SB 全形)
print(f"尾块 SY2SB 3b*m^2      = {syr2k/1e6:.2f} M MAC (n^3/3={n**3/3/1e6:.2f})")
print(f"  40 AIV 100% = {syr2k/AIV_MAC*1e6:.2f} us ; 20 AIC 100% = {syr2k/AIC_MAC*1e6:.2f} us")

print()
print("=" * 78)
print("4. 面板传输：冗余(读1份面板) vs 广播(读V+W)")
print("=" * 78)
for label, ncopy in [("冗余：只读面板 A(:,jj)", 1), ("广播：读 V 和 W", 2)]:
    per_core = tot * ncopy
    t_core = per_core / BW_CORE * 1e6
    t_agg_l2 = per_core * N_AIV / BW_L2 * 1e6
    t_agg_hbm = per_core * N_AIV / BW_HBM * 1e6
    print(f"{label:24s} 每核 {per_core/1024:5.0f} KB | @109GB/s {t_core:6.2f} us | "
          f"聚合@L2 {t_agg_l2:5.2f} us | 聚合@HBM {t_agg_hbm:6.2f} us")
print(f"  8n^2*N_core 口径 (题给 10.5 MB, 20 核) = {8*n*n*20/1e6:.1f} MB / 1.6TB/s = "
      f"{8*n*n*20/1.6e12*1e6:.2f} us")
print(f"  同式按 40 核 = {8*n*n*40/1e6:.1f} MB -> @800GB/s {8*n*n*40/800e9*1e6:.1f} us, "
      f"@7.86TB/s {8*n*n*40/7.86e12*1e6:.2f} us, 每核@109GB/s {8*n*n*40/N_AIV/BW_CORE*1e6:.2f} us")

print()
print("=" * 78)
print("5. 4.5us 的四项拆分 + 补上漏项")
print("=" * 78)
terms = [
    ("算术: 面板冗余重算 (Cube 口径)", 2.60, "题给表 B"),
    ("算术: 尾块 SYR2K + A.V", 0.41, "题给 0.41"),
    ("搬数: A 三角 读+写 0.80 MB @1.6TB/s", 0.50, "题给表 B"),
    ("屏障: 7 x 0.14 us", 0.98, "题给表 B (tau=0.14)"),
]
s = sum(t[1] for t in terms)
for name, v, src in terms:
    print(f"  {name:42s} {v:6.2f} us   [{src}]")
print(f"  {'小计':42s} {s:6.2f} us   <- 这就是 4.5")
print("  漏项（题给表 B 里没有）：")
missing = [
    ("面板读 (每核 144 KB @109GB/s)", tot / BW_CORE * 1e6),
    ("屏障改成 7 x tau_中心=2.5", 7 * 2.5),
    ("DMA 每条固定开销 x 24 条 @0.16", 24 * 0.16),
    ("DMA 每条固定开销 x 24 条 @0.35", 24 * 0.35),
]
for name, v in missing:
    print(f"    + {name:40s} {v:6.2f} us")
print(f"  行情区间（含漏项，tau 0.5~2.5）: "
      f"{s + tot/BW_CORE*1e6 + 7*0.5 + 24*0.16:.1f} ~ {s + tot/BW_CORE*1e6 + 7*2.5 + 24*0.35:.1f} us")

print()
print("=" * 78)
print("6. 盈亏平衡")
print("=" * 78)
t_panel_aiv_us = qr / (LANE * f) * 1e6          # 全部面板在 1 核上的总时间 (us)
t_pp = t_panel_aiv_us / npanel                   # 每面板
print("[BE-1] 冗余 vs 广播：逐项墙钟（每面板，单位 us，BW=109GB/s/coren）")
one_read = panel_B / BW_CORE * 1e6   # 1 份面板读
two_read = 2 * panel_B / BW_CORE * 1e6
one_write = panel_B / BW_CORE * 1e6
print(f"  份量：1 份面板读 = {one_read:.2f} ; 2 份(V+W) = {two_read:.2f} ; 1 份写 = {one_write:.2f}")
print(f"  广播: 面板串行 {t_pp:.2f}(1核,39核空转) + 写V/W {2*one_write:.2f} + tau + 读V/W {two_read:.2f}"
      f" = {t_pp+2*one_write+two_read:.2f} + tau")
print(f"  冗余: 读面板 {one_read:.2f} + 重算 {t_pp:.2f}(40核并行,墙钟同) + 0 + 0"
      f" = {t_pp+one_read:.2f} + tau")
print(f"  => 冗余净胜 = {two_read+2*one_write-one_read:.2f} us/面板 x {npanel} = "
      f"{(two_read+2*one_write-one_read)*npanel:.1f} us，**tau 完全抵消**")
print(f"  => 不存在 tau 阈值；tau 只影响'屏障次数'这个正交决策（见 BE-2）")
print(f"  冗余变亏的两个真实机制：")
print(f"   (i) 40 核同地址读被串行（官方 512B 同址串行）：面板读从 {one_read:.2f} 涨到最大 "
      f"{one_read*N_AIV:.1f} us/面板 => 冗余最多亏 {(one_read*N_AIV-one_read)*npanel:.1f} us")
print(f"   (ii) 单核带宽高于 BW* = nb*4/t_panel = {panel_B/(t_pp*1e-6)/1e9:.0f} GB/s 时才轮到'传输更便宜'；"
      f"实测 109 GB/s 远低于它 => 冗余一侧安全 5.0 倍")
print()
print(f"[BE-2] tau 阈值的真正位置：'冗余重算 panel' vs '每核独立算完整 factorization（0 屏障）'")
print(f"  判据（W571_SYNC_COST §3.2）: L > t_p*(1-1/P) = {t_pp:.2f}*{1-1/N_AIV:.3f} = "
      f"{t_pp*(1-1/N_AIV):.2f} us 才轮到把 panel 也冗余掉")
print(f"  若 panel 按语句延迟口径（3.4 us/面板）: L > {3.4*(1-1/N_AIV):.2f} us")
print(f"  当前 tau 区间 [0.5, 5]，中心 2.5 => 与上面两个阈值同量级，**这条才是 tau 敏感的**")
print(f"  屏障预算表：")
for tau in [0.14, 0.5, 1.0, 1.6, 2.5, 5.0]:
    print(f"    tau={tau:4.2f} us -> 7 次 {7*tau:5.2f} us ; 14 次(含 W/Y allgather) {14*tau:6.2f} us")
print()
print(f"[BE-3] AIV-only vs AIV+Cube")
tot_mac = qr + syr2k                      # 单位 M MAC
print(f"  全 WY MAC = {tot_mac/1e6:.2f} M ; 40AIV@100% = {tot_mac/AIV_MAC*1e6:.2f} us ; "
      f"20AIC@100% = {tot_mac/AIC_MAC*1e6:.2f} us")
print(f"  校核：题给 0.41 us = 0.41*33.79 T-MAC/s = {0.41*33.79:.1f} M MAC "
      f"(= SY2SB 全形 3b*m^2 = {syr2k/1e6:.2f} M)；若吃对称三角形只要 n^3/3={n**3/3/1e6:.2f} M")
for eff in [0.05, 0.10, 0.20, 0.30, 0.50]:
    aiv = tot_mac / (AIV_MAC * eff) * 1e6
    aic = tot_mac / (AIC_MAC * 0.5) * 1e6
    print(f"   AIV 效率 {eff*100:4.0f}% -> T_AIV={aiv:7.1f} us ; 全给 Cube(50% eff)={aic:5.2f} us ; "
          f"省 {aiv-aic:7.1f} us ; Cube 值不值(税45~75): "
          f"{'值' if (aiv-aic) > 75 else ('临界' if (aiv-aic) > 45 else '不值')}")
print(f"  Cube 的固定税：MIX 起手 45~75 us（本项目实测）+ 每面板 2 次 mode-2 同步"
      f"（2201 上阻塞全部流水）")
print(f"  => 判据：T_AIV_only - T_cube > 45~75 + 14*tau_cross + DMA 往返")
print(f"     以 T_cube~1 us、tau_cross~0.2 us 估：需要 T_AIV_only > ~50 us")
