# w494-s6 —— 段 5（`M1DN2Solve` 的「原地转置 + 行归一化」）向量化

- **底座**：`w486-s5g`（12/12 Pass；今日 tbest 榜面 31.54，提交号 `6ae4142a1dac5d235b2be72b`）
- **唯一改动**：`op_kernel/linalg_eigh.cpp`（`+8 428 B`，2 个 hunk）。其余 6 个文件
  **逐字节未动**，md5 反向断言见 §1。
- **生成**：`py -3 work\w494\gen_s6.py`（幂等，`--check` 只校验产物）；包在 `work\w494\s6\`。
- **一句话**：把段 5 的 160 200 个标量换成 2 778 条向量指令 + 600 个标量，
  只影响 **n=200 的两个 case**（tc06 / tc12），其余 10 格逐字节不变。

---

## 0. 先更正一个前提：段 5 根本不在 n<=64 的路径上

原始工单要求「门 `seg5Vec = (n >= 1 && n <= 64)`」。**那样写出来是死代码**，我用插桩证明了：

| n | 实际执行的函数 | 段 5 是否执行 |
|---|---|---|
| 15 / 16 / 50 / 64 | `M1DALineSolve`（aLine） | **否** |
| 65 … 199（非 8 倍数） | 通用 GM 流式 `M1DSolve` | **否** |
| 72, 80, …, 200（8 的倍数） | `M1DN2Solve`（n2Ub） | **是** |
| 256 | 通用 GM 流式 `M1DSolve` | **否** |

- 探针（`work\w494\probe\`，把 `fprintf` 塞进三个求解函数体 + 段 5 开头；复现
  `py -3 work\w494\probe_build.py` + `py -3 work\w494\probe_run.py 15 16 50 64 65 100 200 256`）：
  ```
  n=15   [PROBE] M1DALineSolve runs n=15
  n=16   [PROBE] M1DALineSolve runs n=16
  n=50   [PROBE] M1DALineSolve runs n=50
  n=64   [PROBE] M1DALineSolve runs n=64
  n=65   (无探针)            ← M1DSmPad(65)=72 != 65 ⇒ n2Ub 假
  n=100  (无探针)
  n=200  [PROBE] M1DN2Solve runs n=200 ; [PROBE] SEG5-in-M1DN2Solve runs n=200
  n=256  (无探针)
  ```
- 代码门（kernel L7440–7452）：`aLine = kSmallALine && n>=1 && n<=64` →
  `M1DALineSolve`；`n2Ub = kN200Ub && n>64 && n<=200 && M1DSmPad(n)==n` → `M1DN2Solve`。
  段 5 的唯一副本在 `M1DN2Solve` 里（L4364–4383）。
- 而 `M1DALineSolve` 的「转置」在 W490 就已经是 `TransDataTo5HD`（L3930–3959），
  **并且没有行归一化这一步** —— QL 旋转是正交的，列范数天然为 1。所以 n<=64 上
  「向量化段 5」既无事可做，也无处可插。

**⇒ 「段 5 值 +11.7 分」是拿 `4n²` 这个公式套所有 n 得到的，不是代码归属。**
真实定义域只有 8 的倍数 ∈ (64,200]，12 个 case 里只有 n=200（tc06/tc12）。

---

## 1. 基线 / 产物 md5（`work\w494\s6\MD5.txt`）

| 文件 | 大小 | md5 | 状态 |
|---|---|---|---|
| `CMakeLists.txt` | 390 B | `4b962bf68579a72538511404c5ee7ebf` | 未动（= 骨架） |
| `op_host/CMakeLists.txt` | 599 B | `8fe847f485347a13c04f6faca721c014` | 未动 |
| `op_host/linalg_eigh.cpp` | 4 764 B | `31efbff6b7c203eee4d967f6168d8fe2` | 未动（= s5g） |
| `op_kernel/CMakeLists.txt` | 293 B | `a24f638f4d4a7bcc75a0c6b287d9dc67` | 未动 |
| `op_kernel/linalg_eigh.cpp` | 359 762 B | `96de6e2ba57c5e39188ed39bcc84d7ec` | **唯一改动**（s5g = `2c814ddec12691d070da630aa84f8afc`, 351 330 B） |
| `op_kernel/linalg_eigh_tiling.h` | 1 673 B | `5889a5f8231b7f5810d830554ba2cb27` | 未动（= s5g） |
| `op_kernel/tiling_key_linalg_eigh.h` | 320 B | `c6c571dd0ab2d307eeca93a2df4fa32b` | 未动（= s5g） |

`gen_s6.py` 在生成前对 6 个「未动」文件的**源**做 md5 断言，生成后再回读断言；
任何一项不符直接 `SystemExit(1)`。`EIGH_UB_USABLE`（`linalg_eigh_tiling.h:7`，188 416）**未被碰过**。

## 2. 唯一改动（`diff -u w486-s5g/linalg_eigh.cpp w494-s6/linalg_eigh.cpp`）

`diff` 共 **2 个 hunk、+160 / −18 行**（完整输出见 `work\w494\kernel_s6.diff`）：

```
@@ -4150,12 +4150,162 @@   ← M1DN2Solve 之前插入 3 个辅助函数 + 标量兜底函数
@@ -4359,30 +4509,22 @@   ← 段 5 本体：换成运行期闸门 + if/else
```

两个 hunk 全文（diff -u 原样，+160/−18）：

```diff
--- w486-s5g/linalg_eigh.cpp
+++ w494-s6/linalg_eigh.cpp
@@ -4150,12 +4150,162 @@
 
 // Vector scratch for the n2Ub path: v | t1 | t2 | d | e | tau | rn, pad each.
 __aicore__ inline int64_t M1DN2Floats(int64_t n) { return 7 * M1DSmPad(n); }
 // GM reflector staging tile (folded into szFloats by the caller).
 __aicore__ inline int64_t M1DN2Stage(int64_t n) { return kN200UbRows * n; }
 
+// ================== [W494] 段 5 向量化：原地转置 + 行归一化 ==================
+// 段 5 只存在于本函数。调用门槛 n2Ub =「kSmallUbMaxN(64) < n <= kN200UbMaxN(200) 且
+// M1DSmPad(n) == n」，而 M1DSmPad(n) == n ⇔ n % 8 == 0 ⇒ 段 5 的真实定义域是
+// n ∈ {72, 80, 88, ..., 200}（12 个 case 里只有 n=200 的 tc06/tc12）。
+//   n <= 64 走 M1DALineSolve：那段路径在 W490 就用 TransDataTo5HD 转过置了，**而且不做
+//   行归一化**（QL 旋转是正交的，列范数天然为 1），所以段 5 在那里一行都不会执行。
+//
+// 语义（与标量版逐元素同一个乘法、同一组操作数）：
+//   out[x][y] = A_old[y][x] * RN[y],  RN[j] = 1 / ||A_old 第 j 行||₂
+// 标量版是「先原地转置、再按列乘 RN」；这里换成「先按行乘 RN、再原地转置」：
+//   B[y][x] = A_old[y][x] * RN[y],  out = Bᵀ
+// 转置是纯搬运，故每个元素经历的乘法次数与操作数完全相同；唯一的位差来自 RN 的求和次序
+//   （ReduceSum 按 64 lane 二叉树归约 vs 标量顺序累加，相对误差 ~1e-7）。
+
+// 单个 16×16 块转置：dst = srcᵀ（1 条 TransDataTo5HD，repeat=2、src 每次前进 8 列）
+// 前提：dst/src 起点 32B 对齐、行 stride 是 8 的倍数、16 个目的地址在一条指令内两两不同。
+__aicore__ inline void M1DSeg5Blk16(LocalTensor<float> dst, const LocalTensor<float>& src,
+                                    int32_t dstStride, int32_t srcStride) {
+    uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
+    uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
+    for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
+        srcList[i] = reinterpret_cast<uint64_t>(src[i * srcStride].GetPhyAddr());
+    }
+    for (int32_t k = 0; k < 8; ++k) {
+        dstList[2 * k]     = reinterpret_cast<uint64_t>(dst[k * dstStride].GetPhyAddr());
+        dstList[2 * k + 1] = reinterpret_cast<uint64_t>(dst[k * dstStride + 8].GetPhyAddr());
+    }
+    const TransDataTo5HDParams hp(false, false, static_cast<uint8_t>(2),
+                                  static_cast<uint16_t>(dstStride), static_cast<uint16_t>(1));
+    TransDataTo5HD<float>(dstList, srcList, hp);
+}
+
+// 逐行搬 rows×cols 的小块：一条 Adds 一行，0 个标量
+__aicore__ inline void M1DSeg5Rows(LocalTensor<float> dst, const LocalTensor<float>& src,
+                                   int32_t dstStride, int32_t srcStride,
+                                   int32_t rows, int32_t cols) {
+    for (int32_t r = 0; r < rows; ++r) {
+        AscendC::Adds(dst[r * dstStride], src[r * srcStride], 0.0f,
+                      static_cast<uint32_t>(cols));
+    }
+}
+
+// 原地转置 n×n（行 stride = S；n % 8 == 0 ⇒ n = 16m + w，w ∈ {0, 8}）
+//   16×16 非对角块对：2 条转置 + 16 条行拷贝 = 18 条向量指令、0 个标量
+//   16×16 对角块    ：1 条转置 + 16 条行拷贝 = 17 条
+//   尾带 w=8（n=200 时的最后 8 行/列）：8×16 / 16×8 / 8×8 三种形状各经 16×16 临时块对换
+//   n=200 共 1392 + 12*50 + 17 = 2009 条向量指令、0 个标量（对比段 5 标量版 160 200 个标量）
+__aicore__ inline void M1DSeg5Transpose(LocalTensor<float> mat, int64_t n, int64_t S,
+                                        LocalTensor<float> sc0, LocalTensor<float> sc1) {
+    const int32_t S32 = static_cast<int32_t>(S);
+    const int64_t m = n / 16;
+    const int64_t base = 16 * m;
+    const int64_t w = n - base;
+    for (int64_t bi = 0; bi < m; ++bi) {
+        for (int64_t bj = bi; bj < m; ++bj) {
+            const int64_t oi = (bi * 16) * S + bj * 16;
+            const int64_t oj = (bj * 16) * S + bi * 16;
+            if (bi == bj) {
+                M1DSeg5Blk16(sc0, mat[oi], 16, S32);
+                AscendC::PipeBarrier<PIPE_V>();
+                M1DSeg5Rows(mat[oi], sc0, S32, 16, 16, 16);
+            } else {
+                M1DSeg5Blk16(sc0, mat[oi], 16, S32);
+                AscendC::PipeBarrier<PIPE_V>();
+                M1DSeg5Blk16(mat[oi], mat[oj], S32, S32);
+                AscendC::PipeBarrier<PIPE_V>();
+                M1DSeg5Rows(mat[oj], sc0, S32, 16, 16, 16);
+            }
+            AscendC::PipeBarrier<PIPE_V>();
+        }
+    }
+    if (w == 8) {
+        // 尾部 8 行/列：A = (16bi..16bi+15) × (base..base+7)，B = 它的镜像块
+        // 两者都要换成对方的转置，而 TransDataTo5HD 只吃 16×16 ⇒ 各经一个 16×16 临时块
+        for (int64_t bi = 0; bi < m; ++bi) {
+            const int64_t oi = (bi * 16) * S + base;
+            const int64_t oj = base * S + bi * 16;
+            M1DSeg5Rows(sc0, mat[oi], 16, S32, 16, 8);      // A -> sc0[0..15][0..7]
+            M1DSeg5Blk16(sc1, sc0, 16, 16);                 // sc1[0..7][0..15] = Aᵀ
+            AscendC::PipeBarrier<PIPE_V>();
+            M1DSeg5Rows(sc0, mat[oj], 16, S32, 8, 16);      // B -> sc0[0..7][0..15]
+            M1DSeg5Rows(mat[oj], sc1, S32, 16, 8, 16);      // Aᵀ -> (base, 16bi)
+            AscendC::PipeBarrier<PIPE_V>();
+            M1DSeg5Blk16(sc1, sc0, 16, 16);                 // sc1[0..15][0..7] = Bᵀ
+            AscendC::PipeBarrier<PIPE_V>();
+            M1DSeg5Rows(mat[oi], sc1, S32, 16, 16, 8);      // Bᵀ -> (16bi, base)
+            AscendC::PipeBarrier<PIPE_V>();
+        }
+        const int64_t od = base * S + base;                 // 尾部 8×8 对角块
+        M1DSeg5Rows(sc0, mat[od], 16, S32, 8, 8);
+        M1DSeg5Blk16(sc1, sc0, 16, 16);
+        AscendC::PipeBarrier<PIPE_V>();
+        M1DSeg5Rows(mat[od], sc1, S32, 16, 8, 8);
+    }
+}
+
+// 段 5 向量版驱动：
+//   ① 每行 2 条向量指令算 ‖行‖²（Mul + ReduceSum），写进 RN 行
+//   ② n 个标量开方取倒数（保留标量版的 (nrm > 0) 零行保护，代价 n×3 个标量）
+//   ③ 每行 1 条 Muls 乘 RN ④ 原地转置
+// n=200：向量指令 400 + 200 + 2009 = 2609 条、标量 600 个（标量版：160 200 个标量、0 条向量）
+__aicore__ inline void M1DN2Seg5Vector(LocalTensor<float>& Sm, LocalTensor<float>& A,
+                                       LocalTensor<float>& Stg, int64_t n, int64_t pad,
+                                       uint32_t np, int64_t V0, int64_t RN, event_t evS) {
+    LocalTensor<float> sc0 = Stg[0];          // 两个 16×16 临时块，借段 6 的行暂存区
+    LocalTensor<float> sc1 = Stg[256];        // （Stg 共 12*n 个 float；段 6 每次都先重写它）
+    SetFlag<HardEvent::S_V>(evS); WaitFlag<HardEvent::S_V>(evS);
+    for (int64_t c = 0; c < n; ++c) {
+        AscendC::Mul(Sm[V0], A[c * pad], A[c * pad], np);
+        AscendC::ReduceSum(Sm[RN + c], Sm[V0], Sm[V0], static_cast<int32_t>(np));
+    }
+    SetFlag<HardEvent::V_S>(evS); WaitFlag<HardEvent::V_S>(evS);
+    for (int64_t c = 0; c < n; ++c) {
+        const float nrm = SqrtScalar(Sm.GetValue(RN + c));
+        Sm.SetValue(RN + c, (nrm > 0.0f) ? (1.0f / nrm) : 0.0f);
+    }
+    SetFlag<HardEvent::S_V>(evS); WaitFlag<HardEvent::S_V>(evS);
+    for (int64_t c = 0; c < n; ++c) {
+        AscendC::Muls(A[c * pad], A[c * pad], Sm.GetValue(RN + c), np);
+    }
+    M1DSeg5Transpose(A, n, pad, sc0, sc1);
+    // Stg 刚被当临时块用过，而段 6 的第一条指令是往 Stg 做 DataCopyPad —— 挡住再放手
+    SetFlag<HardEvent::V_MTE2>(evS); WaitFlag<HardEvent::V_MTE2>(evS);
+}
+
+// [W494] 段 5 的标量实现：从 M1DN2Solve 里**原样搬出**（循环体逐字节未改），
+//   作为向量版的兜底 —— 闸门任一条件不满足（pad != n / n 非 8 的倍数 / 临时块不够）就走这里。
+//   可提交性底线：向量版永远不可能「少做一步」，最坏情况只是退化成原来的标量路径。
+__aicore__ inline void M1DN2Seg5Scalar(LocalTensor<float>& Sm, LocalTensor<float>& A,
+                                       int64_t n, int64_t pad, int64_t RN) {
+    for (int64_t c = 0; c < n; ++c) {
+        float ss = 0.0f;
+        for (int64_t rr = 0; rr < n; ++rr) {
+            const float z = A.GetValue(c * pad + rr);
+            ss += z * z;
+        }
+        const float nrm = SqrtScalar(ss);
+        Sm.SetValue(RN + c, (nrm > 0.0f) ? (1.0f / nrm) : 0.0f);
+    }
+    for (int64_t i = 0; i < n; ++i) {
+        A.SetValue(i * pad + i, A.GetValue(i * pad + i) * Sm.GetValue(RN + i));
+        for (int64_t j = i + 1; j < n; ++j) {
+            const float aij = A.GetValue(i * pad + j);
+            const float aji = A.GetValue(j * pad + i);
+            A.SetValue(i * pad + j, aji * Sm.GetValue(RN + j));
+            A.SetValue(j * pad + i, aij * Sm.GetValue(RN + i));
+        }
+    }
+}
+
 __aicore__ inline void M1DN2Solve(LocalTensor<float>& Sm, LocalTensor<float>& Q,
                                   LocalTensor<float>& Wt, LocalTensor<float>& Stg,
                                   const GlobalTensor<float>& gA,
                                   __gm__ float* gmSpill, int64_t n, uint32_t uplo) {
     const int64_t pad = M1DSmPad(n);             // the caller gates on pad == n
     const uint32_t np = static_cast<uint32_t>(pad);
@@ -4359,30 +4509,22 @@
             AscendC::Muls(A[mi * pad], Sm[T1], 1.0f, np);
             SetFlag<HardEvent::V_S>(evS); WaitFlag<HardEvent::V_S>(evS);
         }
     }
 
     // ---- 5. in-place transpose + row normalisation -> row-major V ---------
-    SetFlag<HardEvent::V_S>(evS); WaitFlag<HardEvent::V_S>(evS);
-    for (int64_t c = 0; c < n; ++c) {
-        float ss = 0.0f;
-        for (int64_t rr = 0; rr < n; ++rr) {
-            const float z = A.GetValue(c * pad + rr);
-            ss += z * z;
-        }
-        const float nrm = SqrtScalar(ss);
-        Sm.SetValue(RN + c, (nrm > 0.0f) ? (1.0f / nrm) : 0.0f);
-    }
-    for (int64_t i = 0; i < n; ++i) {
-        A.SetValue(i * pad + i, A.GetValue(i * pad + i) * Sm.GetValue(RN + i));
-        for (int64_t j = i + 1; j < n; ++j) {
-            const float aij = A.GetValue(i * pad + j);
-            const float aji = A.GetValue(j * pad + i);
-            A.SetValue(i * pad + j, aji * Sm.GetValue(RN + j));
-            A.SetValue(j * pad + i, aij * Sm.GetValue(RN + i));
-        }
+    // [W494] 向量版闸门：**运行期**条件，任一不满足就整段落回下面的标量实现。
+    //   pad == n 与 n % 8 == 0 由 n2Ub（M1DSmPad(n) == n）保证；Stg.GetSize() >= 512
+    //   只是临时块的兜底（12*n >= 512 ⇔ n >= 43，本路径 n >= 72 恒成立）。
+    const bool seg5Vec = (n >= 16) && (n <= 200) && (pad == n) && ((n % 8) == 0) &&
+                         (Stg.GetSize() >= 512);
+    if (seg5Vec) {
+        M1DN2Seg5Vector(Sm, A, Stg, n, pad, np, V0, RN, evS);
+    } else {
+        SetFlag<HardEvent::V_S>(evS); WaitFlag<HardEvent::V_S>(evS);
+        M1DN2Seg5Scalar(Sm, A, n, pad, RN);
     }
 
     // ---- 6. back transform V = H_0 H_1 ... H_{n-3} Z ----------------------
     // Row k of the reflector matrix is re-read from the spill, kN200UbRows rows
     // per copy, walking down from k = n-3 (the order the product consumes them).
     {
```

原来的 17 行标量实现**一个字都没改**，只是搬进了 `M1DN2Seg5Scalar()`
（`gen_s6.py` 里用字符串常量 `SEG5_LOOPS` 同时构造「被删掉的块」和「兜底函数体」，
并断言产物里该文本恰好出现 1 次 ⇒ 逐字节可验）。

hunk 1 新增的三个函数（不属于任何既有语义单元，纯新增）：

| 函数 | 作用 | 指令数 |
|---|---|---|
| `M1DSeg5Blk16` | 16×16 块转置（1 条 `TransDataTo5HD`，repeat=2） | 2 |
| `M1DSeg5Rows` | 逐行搬 rows×cols 小块（一条 `Adds` 一行） | rows |
| `M1DSeg5Transpose` | 原地转置 n×n，块对 + 尾带 | n=200: 2 178 |
| `M1DN2Seg5Vector` | 段 5 向量版驱动（① ② ③ ④） | n=200: 2 778 |

## 3. 为什么现在不需要额外 UB（工单里「要 n² floats」的说法不成立）

- `TransposeInPlace` 是**原位**的：整块对换只经一个 16×16 的稠密临时块，**不是** n² floats。
  （要 n² floats 的是 `TransposeSquare`，那是 dst≠src 的异位版本，本项目不用。）
- 本实现把两个 16×16 临时块（2×256 float = 2 KB）**借**段 6 的 GM 行暂存区 `Stg`
  （`M1DN2Stage(n) = 12*n` floats，n=200 时 2 400 floats = 9 600 B）：
  段 6 每个批次**先 `DataCopyPad` 重写它再读**，所以它在段 5 期间是死数据。
  代价只有两条 flag：段 5 开头 `S_V`（挡住上一次调用对 `Stg` 的标量读）、
  段 5 结尾 `V_MTE2`（挡住段 6 第一条 `DataCopyPad`）。
- 于是 **`InitBuffer` 一个字节都不改**，n=200 的 UB 仍是 181 632 B ≤ 188 416 B。
- 仍有运行期兜底：`Stg.GetSize() >= 512` 不满足就走标量版（虽然本路径 n≥72 恒满足）。

## 4. 语义等价证明

标量版（原实现，`out = A` 原地）：
```
RN[j]  = 1/‖A_old 第 j 行‖₂                      （转置**之前**算）
A_new[i][j] = A_old[j][i] * RN[j]                （i<j、i=j、j<i 三种情形写出来都是这个式子）
```
向量版：
```
RN[j]  = 1/‖A_old 第 j 行‖₂                      （同一行、同一个求和范围）
B[y][x] = A_old[y][x] * RN[y]                    （③ 按行乘）
out    = Bᵀ                                     （④ 原地转置，纯搬运）
⇒ out[x][y] = B[y][x] = A_old[y][x] * RN[y]      ✓ 与标量版**同一个乘法、同一组操作数**
```
- 乘法次序、操作数、乘积累加的次数都相同 ⇒ 不存在「先转置再乘」与「先乘再转置」的舍入差异。
- 唯一的位差来自 `RN` 的**求和次序**：标量版 `ss += z*z` 顺序累加，向量版
  `ReduceSum` 按 64 lane 二叉树归约（hostsim 照抄真机「body 按 repeat 顺序累加、
  repeat 内二叉树」的分解）。量级 ≈ 1e-7 相对，实测 rel = **1.2e-08**（n=200，见 §5）。
- 零行保护 `(nrm > 0) ? 1/nrm : 0` **保留在标量小循环里**（n 个标量），
  所以不会出现 `0 × inf = NaN` 这种标量版没有的行为。
- 转置本身不改任何比特：`TransDataTo5HD` 是数据搬运。

## 5. 本地验证读数（2026-10-30，hostsim）

### 5.1 未走改动路径的 5 个尺寸：**逐字节相同**

`py -3 work\w486\chk_n.py --cmp w486-s5g --blob w494-s6 15 16 50 64 256` →

| n | uplo | 四项判据 | 与 s5g 位差 |
|---|---|---|---|
| 15 | 0 / 1 | PASS λ1.5e-07 o2.2e-06 r7.4e-07 V1.7e-06 | **逐字节相同** |
| 16 | 0 / 1 | PASS λ3.6e-07 o3.2e-06 r1.0e-06 V1.2e-06 | **逐字节相同** |
| 50 | 0 / 1 | PASS λ6.4e-07 o8.2e-06 r1.7e-06 V4.1e-06 | **逐字节相同** |
| 64 | 0 / 1 | PASS λ1.3e-06 o9.8e-06 r1.8e-06 V4.5e-06 | **逐字节相同** |
| 256 | 0 / 1 | PASS λ1.9e-06 o1.7e-05 r1.2e-06 V5.3e-06 | **逐字节相同** |

⇒ 10/10 格逐字节相同：8 个高 ratio case（n=15/16/50/64）与 n=256 的机器码路径**没被碰**
（n=256 走 `M1DSolve`，压根不进 `M1DN2Solve`）。

### 5.2 走改动路径的全部 17 个尺寸：全 PASS，位差 ≤ 2.4e-08

`py -3 work\w486\chk_n.py --cmp w486-s5g w494-s6 72 80 88 … 192 200`（34 格全列见
`work\w494\chk_all.txt`）→ **34/34 PASS，tier 全是「低位噪声」，rel 1.1e-08 ~ 2.4e-08**：

| n | 72 | 80 | 88 | 96 | 104 | 112 | 120 | 128 |
|---|---|---|---|---|---|---|---|---|
| rel | 1.9e-08 | 2.4e-08 | 2.0e-08 | 2.2e-08 | 1.6e-08 | 1.8e-08 | 2.0e-08 | 2.1e-08 |

| n | 136 | 144 | 152 | 160 | 168 | 176 | 184 | 192 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| rel | 1.6e-08 | 1.4e-08 | 1.2e-08 | 1.9e-08 | 1.1e-08 | 1.5e-08 | 1.4e-08 | 1.3e-08 | 1.2e-08 |

n=200 两个 uplo 的四项判据 `λ1.0e-06 o2.9e-05 r2.7e-06 V8.6e-06` 与 s5g **读数完全一致**
（不是"更好"，是同一个数）。题面容差 1e-4，余量 4 个数量级。
覆盖到 n=72 与 n=200 两端 ⇒ 尾带 `w=8`（n ≡ 8 mod 16）与无尾带（n ≡ 0 mod 16）两条分支都跑到。

### 5.3 指令账（hostsim 计数器，`work\w494\prof_seg5.py`，n=200，只算段 5 本体）

| 版本 | UBget | UBset | 标量合计 | vecOps | vecElems |
|---|---|---|---|---|---|
| s5g（标量） | 120 000 | 40 200 | **160 200** | 0 | 0 |
| s6（向量） | 400 | 200 | **600** | **2 778** | 189 504 |

整 kernel 对照（`work\w486\est486.py`，同工具同口径）：

| 版本 | 标量 | vecOps | vecElems |
|---|---|---|---|
| w486-s5g | 897 484 | 283 359 | 56 671 802 |
| w494-s6 | **737 884** | 286 137 | 56 861 306 |

Δ标量 = −159 600 = −160 200 + 600（与设计值**逐位相符**）；ΔvecOps = +2 778。

### 5.4 提交包自身可直接编译（不是只验了 flat 变体）

`py -3 work\w486\chk_n.py --cmp w486-s5g work/w494/s6/op_kernel 15 200` →
4/4 PASS，n=15 逐字节相同、n=200 rel 1.2e-08。即 `work\w494\s6\op_kernel\` 单独
拿出 `linalg_eigh.cpp` + 两个头文件就能编，不依赖变体目录。

## 6. 预期收益（按真机标定 25 ns/向量指令、14 ns/标量）

段 5 本体：`160 200 × 14 ns = 2 243 µs` → `600 × 14 + 2 778 × 25 = 8.4 + 69.5 = 77.9 µs`
（vecElems 189 504 / 124 GB/s ≈ 1.5 µs，可忽略）⇒ **省 2 165 µs**。

| case | n | s5g 实测 µs | 预期 µs | tbest µs | ratio 前 | ratio 后 | Δ分 |
|---|---|---|---|---|---|---|---|
| tc06 | 200 | 19 995.58 | **17 831** | 788.67 | 0.03944 | 0.04423 | +0.00479 |
| tc12 | 200 | 20 144.00 | **17 979** | 810.64 | 0.04024 | 0.04510 | +0.00485 |
| 其余 10 格 | — | 不变 | 不变 | — | 不变 | 不变 | 0 |

合计 `+0.009 64`（Σratio）× `100/12` = **+0.080 分** ⇒ 今日 tbest 口径 **31.54 → ≈31.62**。
（这是**全部**收益：段 5 只在这两个 case 上执行。若真机标定是 16 ns/标量，
则省 2.49 ms、新值 17.51/17.66 ms、+0.093 分；区间 17.5–17.9 ms。）

## 7. 风险 / 回滚

| 风险 | 处置 |
|---|---|
| `TransDataTo5HD` 的 **16 个目的地址必须两两不同**（w490-t1 在 n=50 真机 RE 的教训） | 对角块走 16×16 稠密临时块（stride 16），非对角块落在 stride=n 的镜像位置，尾带全部落在互不相同的行首。hostsim **内置了这条检查**（重复即 `abort`），n=72…200 全部通过 |
| 32B 对齐 | 所有地址都是 8 float 的倍数（n=8 的倍数 ⇒ 行首对齐；列偏移是 16 或 `n-8`）。hostsim 的 `% 32` 检查全部通过 |
| UB 越界 | 无新增 buffer；临时块在 `Stg`（12n floats）内，并带 `Stg.GetSize() >= 512` 运行期闸门 |
| 流水线冒险 | 段 5 开头 `S_V`（上一次调用对 `Stg` 的标量读已完），结尾 `V_MTE2`（段 6 的 `DataCopyPad` 等向量读完）；`TransDataTo5HD` 之间插 `PipeBarrier<PIPE_V>` |
| 数值 | rel ≤ 2.4e-08，题面容差 1e-4；零行保护原样保留 |
| 万一真机 RE | **回滚一行**：`const bool seg5Vec = false && …` → 立刻退回 s5g 的逐字节行为（标量兜底函数就是原码） |

## 8. 与「+11.7」的对照（留给以后，免得再走一遍）

| | 工单预期 | 实测 |
|---|---|---|
| 受益 case | 12 格全部 | **2 格**（tc06/tc12，n=200） |
| 段 5 规模 | `4n²` 随时长 | 只在 8 倍数 ∈ (64,200]；n=200 时 `4n² = 160 200` 标量 ✓ |
| 收益 | **+11.7** | **+0.080** |

差 146 倍，全部来自「把某个上下文成立的性质套到别的上下文」：
`4n²` 是段 5 内部的工作量公式，但它只在 `n2Ub` 门后才执行。
以后看到热代码，先问「哪些 n 真的会走到它」，再算收益。

**真正吃掉 n≤64 的 8 格的是什么**（供下一步排期）：hostsim 指令账
n=64 共 27 768 条向量指令 / 10 456 个标量，其中 QL 旋转 chase 约 16 000 条（~58%）、
三对角化约 5 500 条、段 6 回代 2 200 条向量 + n²/2 ≈ 8 000 个标量读（~15%）。
段 5 在 n≤64 上是 **0**。
