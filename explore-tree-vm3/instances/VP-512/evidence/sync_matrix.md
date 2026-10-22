# J1 · VP-512 同步矩阵（静态审计）

对象：`/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp`
（**实际 410 行**；任务书 L125-160 / L540-566 / L567-640 是估算值，下表一律用实际行号。）

## 0. 事件槽与语义

| 符号 | 事件 ID | HardEvent 方向 | 语义 |
|---|---|---|---|
| evR | `EVENT_ID0` | `MTE2_S` | GM→UB 的 DMA 读完成，Scalar 可安全 GetValue |
| evW | `EVENT_ID1` | `S_MTE3` | Scalar 对 UB 的写完成，MTE3 可安全 DataCopyPad 出 |
| evD | `EVENT_ID2` | `MTE3_S` | UB→GM 的 DMA 写完成，Scalar 可继续覆写该 UB |

`evW`/`evD` 在 `SolveOne` 入口一次性取定（L115-117），全函数**只有这 3 个槽**，按「读完→写前→写后」三段顺序复用。**每一组都是 `SetFlag` 紧跟 `WaitFlag`（相邻两行）**，即事件在 SetFlag 的下一行就被消费并归还，故槽位复用是严格串行的，不存在「同一槽上两次在途 SetFlag」的情形。

## 1. 全部 25 组 SetFlag/WaitFlag 配对

| # | 阶段 | 行号（Set/Wait） | 事件 | 保护的搬运 | 前驱依赖 |
|---|---|---|---|---|---|
| 1 | 段0 A 列 inf-范数 | 138 / 139 | MTE2_S evR | `DataCopyPad(ubRow ← A[i0..])` L137 | 无（纯读） |
| 2 | 段1 转置A 读入 | 154 / 155 | MTE2_S evR | `DataCopyPad(ubRow ← A)` L153 | 无 |
| 3 | 段1 转置A 写 UB→GM | 162 / 163 | S_MTE3 evW | `ubT[c*Rt+r]` 的 S 写 L159 | — |
| 4 | 段1 转置A 写回完成 | 169 / 170 | MTE3_S evD | `mWs[atBase/at0Base]` 双写 L166-167 | #3 |
| 5 | 段1b 列缩放 读入 | 183 / 184 | MTE2_S evR | `DataCopyPad(ubCol ← mWs[colA])` L182 | #4（读己方刚写的列） |
| 6 | 段1b 列缩放 写前 | 188 / 189 | S_MTE3 evW | `ubCol.SetValue` L186 | — |
| 7 | 段1b 列缩放 写回完成 | 191 / 192 | MTE3_S evD | `DataCopyPad(mWs[colA] ← ubCol)` L190 | #6 |
| 8 | 段2 转置B 读入 | 200 / 201 | MTE2_S evR | `DataCopyPad(ubRow ← B)` L199 | 无（与 ubRow 段0/#2 复用） |
| 9 | 段2 转置B 写前 | 208 / 209 | S_MTE3 evW | `ubT[...]` L205 | — |
| 10 | 段2 转置B 写回完成 | 215 / 216 | MTE3_S evD | `mWs[btBase/bt0Base]` L212-213 | #9 |
| 11 | 段3 QR 读列 j | 225 / 226 | MTE2_S evR | `DataCopyPad(ubCol ← mWs[colJ])` L224 | — |
| 12 | 段3a QR A 右列 读 | 260 / 261 | MTE2_S evR | `DataCopyPad(ubC ← mWs[colC])` L259 | — |
| 13 | 段3a QR A 右列 写前 | 270 / 271 | S_MTE3 evW | `ubC.SetValue` L268 | — |
| 14 | 段3a QR A 右列 写回完成 | 273 / 274 | MTE3_S evD | `DataCopyPad(mWs[colC] ← ubC)` L272 | #13 |
| 15 | 段3b QR B 列 读 | 281 / 282 | MTE2_S evR | `DataCopyPad(ubC ← mWs[colC])` L280 | — |
| 16 | 段3b QR B 列 写前 | 291 / 292 | S_MTE3 evW | `ubC.SetValue` L289 | — |
| 17 | 段3b QR B 列 写回完成 | 294 / 295 | MTE3_S evD | `DataCopyPad(mWs[colC] ← ubC)` L293 | #16 |
| 18 | 段3c 对角写 alpha | 300 / 301 + 303 / 304 | S_MTE3 evW + MTE3_S evD | `ubCol.SetValue(j, alpha)` L299 → `DataCopyPad(mWs[colJ])` L302 | #11 |
| 19 | 段4 回代 读 C 列 | 313 / 314 | MTE2_S evR | `DataCopyPad(ubX ← mWs[bCol])` L312 | — |
| 20 | 段4 回代 读 R 列 | 318 / 319 | MTE2_S evR | `DataCopyPad(ubCol ← mWs[colR])` L317 | — |
| 21 | **solution 写回** | 341 / 342 + 345 / 346 | S_MTE3 evW + MTE3_S evD | `ubSol` L332/L337 → `DataCopyPad(mSolGm[solBase])` L344 | 全部 L328-333 的 S 写 |
| 22 | 段5 residuals 读 A0 列 | 364 / 365 | MTE2_S evR | `DataCopyPad(ubCol ← mWs[colA])` L363 | — |
| 23 | 段5 residuals 读 B0 列 | 373 / 374 | MTE2_S evR | `DataCopyPad(ubCol ← mWs[bCol])` L372 | — |
| 24 | 段5 residuals 写前 | 381 / 382 | S_MTE3 evW | `ubV.SetValue(0, ss+ssC)` L380 | — |
| 25 | 段5 residuals 写回完成 | 385 / 386 | MTE3_S evD | `DataCopyPad(mResGm[...] ← ubV)` L384 | #24 |

> 计数：25 个 `SetFlag`，25 个 `WaitFlag`，**全部成对、全部相邻**，无孤立 Set 或孤立 Wait。

## 2. DMA / 计算流水（每 batch 内，`b` 由 L97 的外层按 `mUsed` 步长分配）

```
  ┌── S (Scalar) ─────────────────────────────────────────────────────────────┐
  │ ubS.SetValue(c,0)  →  [读] GetValue 求 |A| 列范数 …                        │
  └───────────────────────────────┬────────────────────────────────────────────┘
                                  │ evR (MTE2_S)
  MTE2: DataCopyPad A 8×n 块 ─────┘
                                  │ evW (S_MTE3)
  MTE3: DataCopyPad mWs[AT]/[AT0] ← ubT      (每 8 行块 2 次写)
                                  │ evD (MTE3_S)
  ── 段1b：逐列 read-modify-write AT（读 evR → 写 evW → 写回 evD）──
  ── 段2 ：B → BT / BT0（同构，evR/evW/evD 三段）──
  ── 段3 ：for j in 0..n-1
        MTE2 读 AT 列 j            (evR)
        S 求 alpha / v_hat（ubV, ubCol）
        for c in j+1..n-1 :  MTE2 读 AT 列 c (evR) → S 更新 ubC → evW → MTE3 写回 (evD)
        for c in 0..k-1   :  MTE2 读 BT 列 c (evR) → S 更新 ubC → evW → MTE3 写回 (evD)
        S: ubCol[j]=alpha → evW → MTE3 写回 AT 列 j (evD)
  ── 段4 ：for c in 0..k-1
        MTE2 读 BT 列 c → ubX       (evR)
        for jj = n-1..0 : MTE2 读 AT 列 jj (evR) → S 回代更新 ubX
        S: ubSol[i*k+c] = ubX[i]*invS   (n 次 SetValue，最后一次是 ubSol[nk-1])
        S: if 最后 batch → ubSol[nk-1] = 0
  ── solution 写回： evW → MTE3 DataCopyPad(mSolGm[solBase], ubSol, n*k*4) → evD
  ── 段5 residuals（m>n）： for c = k-1..0
        for j in 0..n-1 : MTE2 读 AT0 列 (evR) → S 累加 ubC (含 ubSol.GetValue)
        MTE2 读 BT0 列 c (evR) → S 求 ss → ubV[0] → evW → MTE3 写 mResGm (evD)
```

## 3. UB 占用核算（排除越界）

`n=64, k=4, m=128 ⇒ mMp=128`：

| buffer | 分配式（源码行） | 元素 | 字节 |
|---|---|---|---|
| tRow | `rowAlloc*4+32`（L64-67） | 512 | 2080 |
| tT | `tAlloc*4+32`（L69-72） | 512 | 2080 |
| tCol/tC/tV/tX | `mMp*4+32`（L73-76） | 各 128 | 各 544 |
| tSol | `(n*k+7)/8*32+32`（L77） | 264 | 1056 |
| tS | `alignUp8(n)*4+32`（L78） | 64 | 288 |

合计 ≈ **8.5 KB**，远小于 UB 192 KB；`tSol` 按 `alignUp8(n*k)` 对齐分配，`ubSol[n*k-1]` 落在 buffer 内（offset 1020 B < 1056 B）。**无 UB 越界。**
