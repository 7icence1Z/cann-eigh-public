L-11 代数对账（host workspace 分配 vs kernel mOffEnd）
========================================================
源码坐标（均取 /tmp/vm3-L-11/lstsq = /home/wzh/go/cannjudge/lstsq 的副本）：
  host  : submit/code/op_host/linalg_lstsq.cpp:52-54
  kernel: submit/code/op_kernel/linalg_lstsq.cpp:35,43-48（写入点 :125,:126,:152,:153,:210,:233,:244）
  tiling: submit/code/op_kernel/linalg_lstsq_tiling.h（m/n/k/batch 均为 uint32_t）

记：
  m = tiling->m, n = tiling->n, k = tiling->k, b = tiling->batch
  mp = alignUp8(m) = (m + 7) & ~7 = 8*ceil(m/8)

1) kernel 侧（元素单位，uint64 累加）
   mOffAT  = 0
   mOffAT0 = n*mp*b
   mOffBT  = mOffAT0 + n*mp*b      = 2*n*mp*b
   mOffBT0 = mOffBT  + k*mp*b      = 2*n*mp*b + k*mp*b
   mOffEnd = mOffBT0 + k*mp*b      = 2*n*mp*b + 2*k*mp*b
           = 2*(n+k)*mp*b                                   [元素]
   kernel 需要字节 = 4 * mOffEnd = 8*(n+k)*mp*b              [B]

   实际写偏移上界（题面域穷举 maxWriteEx，见 ws_domain.out）：
     AT  / AT0 : atBase  + (n-1)*mp + mp = mOffAT0
     BT  / BT0 : btBase  + (k-1)*mp + mp = mOffEnd
   故 maxWriteEx（exclusive）= mOffEnd，mOffEnd 就是精确的写边界，不是估计值。

2) host 侧（元素数 × sizeof(float) + 1024）
   mp_host = ((size_t)tiling->m + 7) & ~(size_t)7      == kernel 的 alignUp8(m)（题面域 0 例不等）
   hostBytes = (2*n*mp + 2*k*mp) * b * 4 + 1024
             = 4 * 2*(n+k)*mp*b + 1024
             = 4 * mOffEnd + 1024                        [B]

3) 字节差
   Δ = hostBytes - kernelNeededBytes
     = (4*mOffEnd + 1024) - 4*mOffEnd
     = +1024 B                                           （恒定，与 m/n/k/b 无关）
   +1024 B = 256 float = 32 个 32B sector；host 侧多给，不存在"host 少给"。

   数值例（ws_reconcile.out）：
     m=512 n=256 k=8 b=1  mp=512 : host=1,082,368 B / kernel=1,081,344 B / Δ=+1024 B
     m=512 n=256 k=8 b=32 mp=512 : host=34,604,032 B / kernel=34,603,008 B / Δ=+1024 B
     m=513 n=256 k=8 b=1  mp=520 : host=1,099,264 B / kernel=1,098,240 B / Δ=+1024 B
     m=1   n=1   k=1   b=1 mp=8  : host=1,152 B / kernel=128 B / Δ=+1024 B

4) alignUp8 的影响（两侧共用同一 mp，故 pad 同时计入两侧，不产生差）
   pad 量 = mp - m ∈ [0,7] float（0~28 B/列）
   每 batch 的 pad 总量 = 2*(n+k)*(mp-m) float
   若只有一侧用 mp（反事实）：
     m=513,n=256,k=8,b=1 : (2*256+2*8)*(520-513)=3696 float = 14,784 B > 1024 B
       → 这种"host 用 m、kernel 用 mp"的错误会真实越界 14,784 B；
       但 host:53 确实乘了 mp（const size_t mp = alignUp8(tiling->m)），故反事实不成立。
     m=512,n=256,k=8 : mp-m=0 → 差 0 B（对齐域本身不产生 pad）

5) 题面域穷举（notes/启动与testcase探测-20261017.md:26：m∈[1,1024], n∈[1,min(m,512)], k∈[1,64], batch∈[1,32]）
   24,293,376 组：distinct Δ = {1024}；slack(hostBytes - maxWriteEx*4) min=max=1024 B；
   overrun_cases=0；mp_mismatch=0；maxWriteEx != mOffEnd 的例数 = 0。

6) 唯一理论不等点（题面域外，且不是越界方向）
   kernel 的 alignUp8 是 uint32 运算，m ≥ 0xFFFFFFF9 时 (m+7) 回绕 → mp_kernel=0；
   host 用 size_t → mp_host=2^32。此时 kernel 需求 0 B，host 分配 ~9 TB，仍然 host ≥ kernel，
   表现为数值全错而非越界写。题面 m ≤ 1024 不可能触发。
   修法（若要把该理论口子也堵死）：kernel alignUp8 参数/返回改 uint64_t，
   或 host 侧把 (uint64_t)m 写进 tiling 并在 kernel 用 uint64_t mMp。

结论：待验证假设"host 的 (2*n*mp+2*k*mp)*batch*4+1024 与 kernel mOffEnd 不等，越界写"不成立；
两侧元素数严格相等，host 恒比 kernel 写边界多 1024 B。
