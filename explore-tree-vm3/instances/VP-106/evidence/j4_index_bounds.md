# J4 · UB / workspace 索引上界核对（变体 W13-V141-printP0only）

变体只删除 6 行 PRINTF（diff 见 j1_diff.txt，0 新增行、0 索引表达式改动），
因此下面按现状逐项核对「索引上界 ≤ 对应 buffer 容量」，核对源文件：
`work/W13-V141-printP0only/code/op_kernel/linalg_lstsq.cpp`（345 行）。

记号：n=mN, k=mK, m=mA, mp=mMp=alignUp8(m), R=8, Rt=alignUp8(Re)≤8。

| # | 访问点（行号） | 索引表达式的最大值 | 容量 | 结论 |
|---|---|---|---|---|
| 1 | ubRow.GetValue(r*mN+c) L132 | 7*n+(n-1)=8n-1 | rowAlloc=max(R*n,8*k) ≥ 8n（L62-65） | OK |
| 2 | ubRow.GetValue(r*mK+c) L156 | 7*k+(k-1)=8k-1 | rowAlloc ≥ 8k | OK |
| 3 | DataCopyPad→ubRow（L126/L150）写 Re*n / Re*k 元素 | 8n-1 / 8k-1 | 同 #1/#2 | OK |
| 4 | ubT.SetValue(c*Rt+r) L132/L156 | (n-1)*8+7=8n-1 / (k-1)*8+7=8k-1 | tAlloc=max(8n,8k)（L67-70） | OK |
| 5 | ubT 源 DataCopyPad(ubT[c*Rt], Re) L139-140/L163-164 | c*Rt+Re-1 ≤ 8(n-1)+7 | 同 #4 | OK |
| 6 | ubCol/ubC/ubV/ubX Get/SetValue(i)（L174-315） | i ≤ m-1 < mp | InitBuffer mMp*4+32（L71-74） | OK |
| 7 | 列 DMA cpCol=mMp 元素（L173/L256/L288） | 拷 mp 个 float = 容量上限 | mMp*4+32 | OK |
| 8 | ubSol.SetValue(i*mK+c) L272；GetValue(j*mK+c) L301 | (n-1)*k+(k-1)=n*k-1 | InitBuffer ceil(n*k/8)*32B ≥ 4*n*k（L75） | OK |
| 9 | DataCopyPad→mSolGm[solBase] L280 写 n*k | solBase=(b*n*k)，末元素 (b+1)nk-1 < nk*batch | host GmAlloc n*k*batch floats（cpu_sim_main.cpp L244） | OK |
| 10 | DataCopyPad→mWs[atBase+c*mp+i0] L139 / at0Base L140 | (b*n*mp)+(n-1)*mp+(i0+Re-1)，i0+Re≤m≤mp ⇒ < (b+1)*n*mp | mOffAT0-b 段尾（L45-49） | OK |
| 11 | mWs[btBase+c*mp+i0] L163 / bt0Base L164 | 同理 (b+1)*k*mp 以内 | mOffEnd 段尾（L47-49） | OK |
| 12 | mWs[colJ/colC/colR/bCol] 读 cpCol（L174/205/226/262/298/307） | 列起点+(mp-1) < 所在段末尾 | AT/AT0/BT/BT0 各 n*mp 或 k*mp | OK |
| 13 | mWs 总量 | mOffEnd = 2n*mp*batch + 2k*mp*batch floats | host tiling: 同式*4 + 1024 B（op_host/linalg_lstsq.cpp L52-54）；cpu_sim_main.cpp L241 相同 | OK |
| 14 | mAinGm[aInBase+i0*n] 读 Re*n（L126） | b*m*n+(m-Re)*n+Re*n-1=(b+1)mn-1 < mn*batch | GmAlloc m*n*batch（cpu_sim_main.cpp L242） | OK |
| 15 | mBinGm[bInBase+i0*k] 读 Re*k（L150） | (b+1)mk-1 < mk*batch | GmAlloc m*k*batch（L242） | OK |
| 16 | mResGm[b*mK+c] 写 1 float（L319） | (batch-1)k+(k-1)=k*batch-1 | GmAlloc (batch*k+8) floats（L245） | OK |

结论：16 个访问点全部满足「索引上界 ≤ buffer 容量」；删除 PRINTF 未引入任何新的
SetValue/DataCopyPad 索引，故**无新增 UB 越界风险**（J4 通过）。
残留观察（非本变体引入，且不越界）：#3 的 ubRow 写满 Re*n（≤8n）后 #4 的 ubT 写 8n，
两者共享同一 TBuffer 空间但分别 InitBuffer 独立分配，无重叠问题。
