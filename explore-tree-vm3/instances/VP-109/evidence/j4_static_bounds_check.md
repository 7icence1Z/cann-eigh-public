# J4 静态核对：W13-V95-allbarrier 的 SetValue / DataCopyPad 索引上界

变体：`/home/wzh/go/cannjudge/lstsq/work/W13-V95-allbarrier/code/op_kernel/linalg_lstsq.cpp`
基线：`submit/code/op_kernel/linalg_lstsq.cpp`
范围：只核对 23 处 `SetFlag/WaitFlag -> PipeBarrier<PIPE_ALL>` 替换是否引入新越界；替换本身不改变任何索引表达式（diff 已确认只有 flag 行与注释变化，见 diff_submit_vs_W13-V95.txt 除 hunk#1 外）。

通用符号：m=mA, n=mN, k=mK, batch=mBatch, mp=alignUp8(m), R=8, Rt=alignUp8(Re)<=8

| buffer | 分配容量(float) | 写入/读取索引上界 | 结论 |
|---|---|---|---|
| tRow/ubRow | rowAlloc=max(8n,8k)+8 | DataCopyPad 长度 Re*n<=8n / Re*k<=8k；GetValue(r*n+c)<8n, r<Re | OK |
| tT/ubT | tAlloc=max(8n,8k)+8 | SetValue(c*Rt+r) <= (n-1)*8+7 < 8n（B 同理 <8k）；切片 ubT[c*Rt] 长 Re，c*Rt+Re<=n*8 | OK |
| tCol/ubCol | mp+8 | 索引 j,i < m <= mp；cpCol 长度 mp | OK |
| tC/ubC | mp+8 | 索引 i < m <= mp | OK |
| tV/ubV | mp+8 | SetValue(j)/(i) < m；SetValue(0) | OK |
| tX/ubX | mp+8 | 索引 i,jj < n <= m <= mp | OK |
| tSol/ubSol | align8(n*k)+8 | SetValue(i*k+c) <= n*k-1；cpS=n*k*sizeof(float) | OK |
| mWs (workspace GM) | mOffEnd = 2*n*mp*batch + 2*k*mp*batch | atBase+..+i0 <= (batch-1)*n*mp + (n-1)*mp + m < n*mp*batch；bt 区同理；两类 4 区互不重叠 | OK |
| mSolGm | n*k*batch | solBase + n*k <= n*k*batch | OK |
| mResGm | k*batch | b*k+c <= k*batch-1 | OK |

具体实例（m=32,n=16,k=4,batch=4）：mp=32,rowAlloc=tAlloc=128, mWs=5120 floats, tSol=256B/64 floats —— 实测运行无 npuchk 越界报告（见 j3 日志）。

结论：J4 满足（无新增 UB 越界风险）。注意 hunk#1 的 blk 改写不属于“新增越界”，但属于非预期第二变量（见 result.json J1）。
