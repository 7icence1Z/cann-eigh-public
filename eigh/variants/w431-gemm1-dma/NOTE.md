# W431 — dlaed3 GEMM 暂存改 DMA（去 SB 中转 + hi/lo 交织整块搬）

基线：`w428-n64-bulk`（真机 12/12，tc 用时 1146 / 51147 / 563433 / 965 / 67240 /
354890 / 1183 / 54216 / 543336 / 988 / 62312 / 368002 µs）。

## 动机（宿主 profiler 计数，n=256 单矩阵）

```
totG=1956286  totS=1263xxx        ← 3.22M 次 GM 标量访问，按 170ns/次 ≈ 563ms
  1_tridiag      0G + 98940S
  2a_g1_btfill   1657351G + 907150S   ← 87% 在这一步
  2b_g1_rows      100803G + 58956S
  2c_dac_rest     197876G + 197493S
  5_canon            256G
```

`2a` 里其实是两笔纯开销：

1. **SB 中转**：`SB[(c-1)*n12+r] = Qb[(r-1)*n+c]`——把 Q 的 hi/lo 逐元素拷到 GM 的 SB，
   全量拷完后 GEMM 再从 SB 逐元素标量 gather 进 UB 的 `bt`。SB 只被「精确行」
   （`r==1` / `r==n2`）用到，等于为了 1 行付了 n12*k 次读写。
2. **bt 标量填充**：`bt.SetValue(tt*kcS+cc, tf_get(t, SB+(c0+cc)*n12+tt).hi)`——
   每元素一次 GM 标量读。

## 改法

* 删掉两处 SB 填充（n23 块 / n12 块）。n>50 的 UB 路径**完全不碰 SB**。
* `bt` 改成对 `Qb` 直接 DMA：Q 是 interleaved 存储（`hi=gm[2i]`、`lo=gm[2i+1]`），
  不拆平面，而是把 hi/lo 两半一起搬进来，让 `Axpy` 跑满 `2*kk`——
  **偶 lane 就是原来的 hi 累加，奇 lane 算出的 lo 直接丢弃**，因此与旧版逐位相同。
  为此 `kcS` 取一半（`min(rootN,128)/2`，n=64 时 32、n≥128 时 64），
  `2*kcS` 正好等于旧 `bt` 的行宽，UB 不涨。
* 首行乘法 `ac.SetValue(cc, a1*bt.GetValue(cc))` → `AscendC::Muls(ac, bt, a1, 2*kk)`，
  顺带省掉一对 S_V 等待。
* 精确行（`r==1`/`r==n2`）改从 UB 里已 DMA 进来的 `bt` 取 hi/lo，不再读 SB。
* 回写取偶 lane：`tf_mk(ac.GetValue(2*cc))`。
* n≤50 走不到 UB 路径（`gtile==nullptr`），SB 快照原样搬进 `else` 回退分支，
  语义与旧版一致。

### 同步（真机必须）

旧代码只需 S→V；现在 DMA 是 MTE2 读 `Qb`，而世俗方程阶段刚用**标量**写过 `Qb`
（scale 那一段），所以每个 chunk 的 DMA 之前补
`SetFlag<HardEvent::S_MTE2>` / `WaitFlag<HardEvent::S_MTE2>`；DMA 之后
`MTE2_V`（向量读 bt）+ `MTE2_S`（精确行标量读 bt）+ `S_V`（回退路径标量填充）；
chunk 末尾 `V_MTE2`（下次 DMA 覆盖 bt 之前等向量读完）。事件用 `EVENT_ID7`（evD）。

### 真机踩到的两个坑

* `svFloats = min(n,128)`，n=64 只有 64 float，按 128 写 `ac` 会越界
  ⇒ `kcS = min(rootN,128)/2` 自适应。
* 多块 `DataCopyPad`（blockCount=n12、srcStride 按字节、dstStride 按 32B）
  在真机上网状步长搬 hi/lo 交织行**不可靠**（hostsim 用 memcpy 模拟，看不出问题，
  真机 tc02 n=64 直接 WA ratio=9/64）。改成**逐行单块** `DataCopyPad`
  （`blockCount=1`、`blockLen=2*kk*4`、无步长），这是本仓库已跑通 12/12 的用法。

## 本地验证

* `work\w431\verify.py`：与 w428 逐位对比，n=256/200/128/64/50/16 + n=256 b=4
  全部 **IDENTICAL**（V 与 λ 每一位相同）。
* `work\w95\presubmit.py`：12/12 题面判据 PASS，0 运行失败。
* 已知局限：hostsim 用宿主 CPU 跑，**无法体现 GM 标量 vs DMA 的差异**，
  所以本地 wall time 不代表真机（本地 0.5~1.3x 混杂）。真机数据以平台结果为准。

## 生成方式

`work\w431\make_w431.py`（锚点式字符串替换，从 w428 源码生成，可重复）；
打包 `work\w431\pack.py` → `work\w431\project`。

## 真机结果

（提交 `6ae20d2d…` = 多块 DMA 版：tc02 WA ratio=0.140625；
提交 `6ae20f7f…` = 逐行单块 + S_MTE2 版：结果待填）
