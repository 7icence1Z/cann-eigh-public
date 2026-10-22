# VP-110 J4：UB/GM 索引上界核查（变体 W13-V172-noinline）

## 结论
变体相对 `submit/code` 只改 1 行（`inline` → `__attribute__((noinline))`，见 `J1-diff.txt`），
**不新增、不修改任何 SetValue/GetValue/DataCopyPad 调用或索引表达式**。
对 kernel 现存全部访存调用按源码公式做参数化上界枚举：10120 项检查、0 违规（`J4-bounds.txt`）。
运行时 CPU 仿真（batch=4, 全 4 核）npuchk 15MB、日志无越界/异常（`J3-fullrun.log` 中无 error/exception 行）。

## buffer 容量（kernel 行号）
| buffer | 分配（float 元素，另 +32B 垫） | 行号 |
|---|---|---|
| tRow | rowAlloc = max(8*n, 8*k) | L63-65 |
| tT | tAlloc = max(8*n, 8*k) | L68-70 |
| tCol/tC/tV/tX | mMp = alignUp8(m) | L71-74 |
| tSol | ceil(n*k/8)*8 | L75 |
| mWs | 2*n*mp + 2*k*mp per batch | L42-43, L48 |

## 索引上界（示例 m=32,n=16,k=4,batch=4 ⇒ mp=32,rowAlloc=128,tAlloc=128,tSol=64）
- `ubRow.GetValue(r*mN+c)`：max = 7*16+15 = 127 < 128（L134）
- `ubRow.GetValue(r*mK+c)`：max = 7*4+3 = 31 < 128（L159）
- `ubT.SetValue(c*Rt+r)`，Rt=alignUp8(Re)≤8：max = 15*8+7 = 127 < 128（L134/159）
- `DataCopyPad(..., ubT[c*Rt], Re*4B)`：末端 = 15*8+8 = 128 ≤ 128（L141/142/166/167）
- `ubCol/ubC/ubV/ubX` 标量索引 i ≤ m-1 = 31 < mp=32（L182-318）；`colBytes = mp*4`（L178 等）
- `ubSol.SetValue(i*mK+c)`：max = 15*4+3 = 63 < 64（L277/307）；DMA n*k*4B = 256B ≤ 64*4+32B（L285）
- `mWs[atBase+c*mp+i0]`：c*mp+i0+Re ≤ 15*32+24+8 = 512 = n*mp（L141）；BT/BT0 同理 ≤ 2*n*mp+k*mp
- 输出 `mSolGm[solBase]` + n*k*batch ≤ n*k*batch（L285）；`mResGm[b*k+c]` ≤ batch*k（L325）

## 复现
```
python3 /home/wzh/go/verimode3/instances/VP-110/evidence/J4-bounds_check.py
# [J4] shape combos=6x5x5x4, index checks=10120, violations=0
```

# VP-110 J5：真机判读规则

基线（W13 波次基线提交，引用 VP-108 已记录的真机观测）：12 case 中 pass=1/12，
c0 pr=1.0、c2 pr=0.7516276、其余 10 case pr=0。若本轮平台基线有变，以下比较均以「同轮实测基线」为准。

- **若真机 pr 显著优于基线**（失败 case 出现 pr>0，或 pass 数增加，且 c0/c2 不退化）：
  因 J1 已证本变体只改 `SolveOne` 的内联属性这一处，唯一的跨批调用边界被强制为真实调用 ⇒
  说明**内联导致的寄存器/UB 跨批复用（编译器把多个 batch 的 SolveOne 合并后复用同一组 UB/寄存器槽位）是根因**，
  noinline 是有效修复方向。
- **若真机 pr 与基线逐 case 完全一致**（仍 1/12、c2≈0.7516、其余 0）：
  ⇒ 内联与寄存器/UB 复用**不是**根因，该假设被排除，应转向其它方向（tiling/精度/同步）。
- **若真机 pr 劣于基线或出现编译失败/运行错误/507035**：
  ⇒ noinline 引入额外风险（调用开销、栈/标量寄存器压力），不能作为根因判据，应回退；
  本变体不满足「只改一处即可回答假设」的可判读性。
