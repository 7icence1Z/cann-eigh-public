# J4 静态上界核对（W13-V180-nores）

结论：本变体仅在 residuals 段外侧插入 `#if 0`（L293）与 `#endif`（L332），
**未新增任何 SetValue / DataCopyPad**；被屏蔽段的所有索引均 ≤ 对应 buffer/GM 容量，
屏蔽后写操作只减不增 ⇒ 无新增 UB/越界风险。

## 1. UB buffer 容量（op_kernel/linalg_lstsq.cpp L59-78）

| buffer | 容量（float） | 实际分配 |
|---|---|---|
| `ubCol`(tCol) / `ubC`(tC) / `ubV`(tV) / `ubX`(tX) | `mMp` | `mMp*4+32` 字节（+8 float 余量），`mMp=alignUp8(m)` |
| `ubT`(tT) | `max(alignUp8(8)*mN, alignUp8(8)*mK)` = `max(8n,8k)` | 同值 `*4+32` 字节 |
| `ubRow`(tRow) | `max(8n,8k)` | `*4+32` 字节 |
| `ubSol`(tSol) | `alignUp8(mN*mK)` | `(mN*mK+7)/8*32+32` 字节 |

## 2. 逐点索引上界（变体保留的写路径）

| 位置 | 索引/长度 | 上界 | 容量 | 判定 |
|---|---|---|---|---|
| L182/185/194 `ubCol.GetValue(i)` | `i < mN <= mMp` | `mMp-1` | `mMp` | OK |
| L201/203 `ubV.SetValue(j/i)` | `j,i < mN` | `mMp-1` | `mMp` | OK |
| L209/218/222 `ubC` 读写 | `i < mN` | `mMp-1` | `mMp` | OK |
| L249 `ubCol.SetValue(j)` | `j < mN` | `mMp-1` | `mMp` | OK |
| L262/267/270-273 `ubX/ubCol` | `jj < mN`, `i < jj` | `mMp-1` | `mMp` | OK |
| L277 `ubSol.SetValue(i*mK+c)` | `(mN-1)*mK+(mK-1)` | `mN*mK-1` | `alignUp8(mN*mK)` | OK |
| L285 `DataCopyPad(mSolGm[solBase], ubSol, mN*mK*4)` | 源 `mN*mK`；目标 `b*n*k + n*k` | `n*k*batch` | `mSolGm = n*k*batchU` | OK |
| L141/142/166/167 转置写 `mWs[base + c*mMp + i0]`，长度 `Re` | `i0+Re <= mA <= mMp` | `< n*mMp`(AT/AT0) / `< k*mMp`(BT/BT0) | `mOffEnd = 2n*mp*batch + 2k*mp*batch` | OK |
| L252 `mWs[colJ]` + `colBytes=mMp*4` | `colJ = atBase + j*mMp`，`j<mN` | `< n*mMp*(b+1)` | 同上 | OK |
| L127 `ubT.SetValue(c*Rt+r)`，`Rt=alignUp8(Re)<=8` | `(mN-1)*8+7` | `8n-1` | `max(8n,8k)` | OK |

## 3. 被 `#if 0` 屏蔽段（L294-331）自身的上界（证明屏蔽不引入风险，反而移除写）

- `ubC.SetValue/GetValue(i)`，`i ∈ [mN, mA)`，`mA <= mMp` ⇒ `<= mMp-1` OK
- `ubSol.GetValue(j*mK+c)`，`j<mN, c<mK` ⇒ `<= mN*mK-1` OK
- `ubV.SetValue(0,…)` 容量 `mMp >= 8` OK
- `DataCopyPad(mResGm[b*mK+c], ubV, 4)`，`b<batch, c<k` ⇒ `<= batch*k-1`，`mResGm` 容量 `k*batchU` OK

## 4. 编译侧

`#if 0` 段内的局部量（`cpCol`/`ss`/`r` 等）随之失效，但段外未引用；`mA/mN/mK/mMp`
在段外（L112-118、L277-285）仍被使用，无 unused/未定义引用。J2 编译 rc=0 佐证。
