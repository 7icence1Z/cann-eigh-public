# J4 边界核对（m=32 n=16 k=4 batch<=4, mp=alignUp8(32)=32）

来源：work/W13-V161-templateB/code/op_kernel/linalg_lstsq.cpp（行号按该文件）

## UB buffer 容量 vs 最大索引
| buffer | 分配（行 76-89） | 容量(float) | 最大索引（行号） | 判定 |
|---|---|---|---|---|
| ubRow | rowAlloc=max(8*mN, alignUp8(8)*mK)=max(128,32)=128 → +32B（L75-76） | 136 | A: (Re-1)*mN+mN-1 = 8*16-1=127（L135）；B: Re*mK-1=31（L160） | OK |
| ubT | tAlloc=max(8*mN,8*mK)=128 → +32B（L79-81） | 136 | c*Rt+r ≤ 15*8+7=127（L135/160；Rt=alignUp8(Re)≤8） | OK |
| ubCol/ubC/ubV/ubX | mMp=32 → +32B（L82-85） | 40 | i,j < mA=32（L183-274，全部 < mA 或 < mN） | OK |
| ubSol | (mN*mK+7)/8*32+32 = 288B（L86） | 72 | i*mK+c = 15*4+3=63（L278） | OK |

## GM 区域
- workspace: mOffEnd = 2*mN*mp*batch + 2*mK*mp*batch = 5120 float（L44-51）；harness wsBytes=5120*4+1024（cpu_sim_main.cpp:240）→ OK
- AT 写：atBase + c*mp + i0，末端 ≤ (b+1)*mN*mp（c≤mN-1, i0+Re≤m≤mp）（L142-143）
- BT 写：btBase + c*mp + i0，末端 ≤ mOffBT0 + (b+1)*mK*mp（L167-168）
- mSolGm: solBase=b*n*k + cpS(≤n*k) ≤ n*k*batch（L286）；mResGm: b*k+c ≤ k*batch-1（L326）

## 关键：模板参数 b 的上界（本次改动唯一引入的新变量）
- 调用点 L91-97：`mBatch > B` 才调 `SolveOneT<B>`，B∈{0,1,2,3} ⇒ b ≤ mBatch-1，恒在 per-batch 区域内
- `mBatch > 4` 时重复调 `SolveOneT<3u>`（b=3 再算一次），仍然 b ≤ mBatch-1 ⇒ 无越界；代价是 batch 4 起永不写入
- `mBatch == 0` 时 5 个 if 全不成立 ⇒ 无调用（与原 for 循环等价）

## npuchk 实测（CANN 自带越界/风险检查，非人工推断）
- 变体 b=1 c=1，KEEP_NPUCHK=1：ErrorRead2=365, ErrorWrite2=344
- submit/code 基线 b=1 c=1，KEEP_NPUCHK=1：ErrorRead2=365, ErrorWrite2=344（完全一致）
- 两份 log 中不存在任何 RANGE / OUT_OF_BOUND / OVERSTEP / out of range 类关键字（grep 计数为 0）
  ⇒ 上述 ErrorRead2/ErrorWrite2 是同步 hazard 类提示（继承自基线同一指令序列），非新增越界
