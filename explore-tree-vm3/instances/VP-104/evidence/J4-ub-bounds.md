# J4 · UB / GM 索引上界核对（W13-V91-repeat0）

变体文件：`/home/wzh/go/cannjudge/lstsq/work/W13-V91-repeat0/code/op_kernel/linalg_lstsq.cpp`
基线文件：`/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp`

## 0. 变体改动不引入新索引
diff 唯一 hunk 在 `Process()`（L87-96 附近）：
- 删除 `if (blk >= mUsed) return;` 与 `for (b = blk; b < mBatch; b += mUsed)` 循环，改为 `if (blk != 0u) return;`
- 新增 `SolveOne(0u, ...)` 连续两次。
⇒ 实际执行的索引集合是基线的**子集**（基线的 b=0 迭代重复 2 次），没有任何新索引表达式。

## 1. buffer 容量（m=32, n=16, k=4, mMp=alignUp8(32)=32）
| buffer | 分配式（L65-75） | 容量 |
|---|---|---|
| tRow | max((8n+7)&~7=128, alignUp8(8)*k=32)=128 floats +32B | 128 |
| tT | max(alignUp8(8)*n=128, alignUp8(8)*k=32)=128 floats +32B | 128 |
| tCol/tC/tV/tX | mMp floats +32B | 32 each |
| tSol | (n*k+7)/8*32 B = 8*32 B | 64 floats |

## 2. 逐点上界（全部 <= 容量）
| 位置 | 行 | 索引/长度上界 | 容量 | 判定 |
|---|---|---|---|---|
| DataCopyPad(ubRow, A) | L126 | 块长 Re*mN <= 8*16 = 128 | 128 | OK |
| ubRow.GetValue(r*mN+c) | L132 | 7*16+15 = 127 | 128 | OK |
| ubT.SetValue(c*Rt+r) [A] | L132 | 15*8+7 = 127 | 128 | OK |
| DataCopyPad(mWs, ubT[c*Rt]) [A] 读 | L139-140 | 15*8+Re(<=8) = 128 | 128 | OK（贴边不越界） |
| DataCopyPad(ubRow, B) | L151 | Re*mK <= 8*4 = 32 | 128 | OK |
| ubRow.GetValue(r*mK+c) | L157 | 7*4+3 = 31 | 128 | OK |
| ubT.SetValue(c*Rt+r) [B] | L157 | 3*8+7 = 31 | 128 | OK |
| DataCopyPad(ubT[c*Rt]) [B] 读 | L164-165 | 3*8+8 = 32 | 128 | OK |
| DataCopyPad(ubCol/ubC, 整列) | L176/207/228/250/260/265/302/311 | blockLen = mMp*4 B = 32 floats | 32 | OK |
| ubCol.GetValue(i) / ubC / ubV / ubX | L180-271 | i <= mA-1 = 31 | 32 | OK |
| ubV.SetValue(j/i) | L199-201 | 下标 <= 31 | 32 | OK |
| ubX.SetValue(jj/i) | L268-271 | 下标 <= 15 | 32 | OK |
| ubSol.SetValue(i*mK+c) | L275 | 15*4+3 = 63 | 64 | OK |
| DataCopyPad(mSolGm[solBase], ubSol) | L283 | 写 mN*mK = 64 floats | ubSol 64 / mSolGm n*k*batch | OK |
| ubV.SetValue(0, ...) + DataCopyPad(mResGm[b*k+c], 1 float) | L319-323 | 1 float | ubV 32 / mResGm k*batch(+8) | OK |
| mWs 偏移 atBase/at0Base/btBase/bt0Base | L112-121 | 最远 mOffEnd = (2n*mp+2k*mp)*batch | mWs 同尺寸 | OK |

通用性：`m>=n ⇒ mMp=alignUp8(m) >= n`；列缓冲只用 mMp，与 k 无关；tRow/tT 已按 A/B 两种用途取 max；ubSol 按 n*k 分配。⇒ 上界结论不依赖具体 m/n/k。

## 3. 重复调用的状态复用检查
- `SolveOne` 每次进入都从 GM 输入 `mAinGm/mBinGm` 重新转置并**覆盖写** `mOffAT/mOffAT0/mOffBT/mOffBT0`（L126/L151），因此第二次不会读到第一次 QR 就地修改后的 AT。
- 回代阶段 `ubSol.SetValue(i*mK+c)` 覆盖全部 n*k 个元素（L275），第二次重写整块。
- `SetFlag` / `WaitFlag` 计数 23/23（变体与基线相同），成对出现，无遗留等待。
- UB buffer 只在 `Process()` 内 `InitBuffer` 一次，`SolveOne` 不再 InitBuffer ⇒ 重复调用不增加 UB 占用（正是基线 L55 注释点名的 507035 风险点）。

## 4. npuchk 实测对照（batch=1, cores=1, KEEP_NPUCHK=1）
| 条目 | 变体(2 次 SolveOne) | 基线(1 次) | 比值 |
|---|---|---|---|
| ErrorWrite2 | 688 | 344 | 2.00 |
| ErrorRead2 | 730 | 365 | 2.00 |
| ErrorRead3 | 418 | 209 | 2.00 |
| ErrorBuffer3 | 176 | 88 | 2.00 |
| ErrorLeak (TBuf leaks 7) | 1 | 1 | 1.00 |
| 日志行数 | 127809 | 63683 | 2.01 |
| 运行结果 | PASS bad_sol=0 bad_res=0 | PASS bad_sol=0 bad_res=0 | — |

结论：所有 npuchk 条目精确随 SolveOne 调用次数线性翻倍（ErrorLeak 例外，为进程级 TBuf 统计，两份都=1），
**没有出现任何只在变体侧出现的新错误类别或非线性放大**；这些条目是基线固有的 DMA/TBUF 边界告警噪声（基线同样的地址模式），
程序不 abort、结果 PASS。⇒ 变体**无新增** UB 越界风险。
