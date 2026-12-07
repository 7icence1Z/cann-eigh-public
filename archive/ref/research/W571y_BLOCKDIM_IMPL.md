# W571y · `blockDim` 逐行施工图（照着敲就能改对）

> 本文**不重新论证「`blockDim` 有没有用」** —— 已定案、已逐位验证（`W571_N256_MASTER_SYNTHESIS.md` §7.83.5 / §7.84 / §7.88.5）。本文只回答一件事：**怎么把它改对，改错了怎么一键退回去。**
>
> 适用对象：`D:\cann2026\work\w646\pkgB1\`（四件套）。**`work\` 只读**，本文所有实验在 `ref\research\blockdim_probe\` 下做副本。

---

## §0 摘要（七行）

1. **`tiling->batch` 在 `:141` 处是否可用 = ✅ 是**（`:61` 已赋值，`:55` 起算，`:52-63` 作用域结束后不再被遮蔽；同处 `:139` 已经在用 `tiling->n`）。**不需要 `GetBatchNum()`，也不需要从 `tiling` 反算。**
2. **`batch = 1 ⇒ blockDim = 1` 是否安全 = ✅ 是（静态可证）+ ⚠️ 真机未验（见 §4）**：`n ≤ 64` 路径 **零 `SyncAll`**（12 个调用点逐个查过，唯一的裸调用 `:4740` 在 `M1DN2Solve` 内，而 `M1DN2Solve` 只被 `if (n2Ub)` 调用，`n2Ub` 要求 `n > 64`）；hostsim `blocks=1` 与 `blocks=20` 两侧 `syncall` 计数均为 `0`。
3. **`blockDim` 台阶数 = `3` 档实质生效**：`1`（`c1/c7/c4/c10`，`batch=1`）、`3`（`c5/c11`，`batch=3`）、`4`（`c2/c8`，`batch=4`）。`n = 200` 仍是 `40`、`n = 256` 仍是 `20`（**一个字节都不动**）。
4. **改动量 = `op_host` 一处：`:141-142`（2 行）→ `:141-158`（18 行），`+16 / −2`；`op_kernel` 0 行。**
5. **逐位对拍 `[实测]`：432 条配置（11 个 `n` × 多个 `batch` × `uplo` × 3 seeds × 3 数据族）× 判据 C1–C4 ⇒ 全部逐位相同，0 例外**（§6）。
6. **回滚 = 覆盖字节 + 复核 md5**（`op_kernel` 必须回到 `b86cd8eb…`，`op_host` 必须回到 `b0339982…`）；**`constexpr` 开关不算回滚**（§7）。
7. **判决：可提交，且必须单独成包、单独提交。** 唯一真风险是「`blockDim = 1` 在 910B 上是否被框架接受」这一条 **从未实测过**（20/40 已实测），备好一行降级式（§4.5）。

> **格名对照（`W571y_CELL_TIMES.md` / §7.88.5 的 12 格口径，本文沿用）**
>
> | 格 | `n` | `batch` | 改前 `blockDim` | 改后 | 本项是否动 |
> |---|---:|---:|---:|---:|---|
> | `c1 / c7` | 16 | 1 | 20 | **1** | ✅ |
> | `c4 / c10` | 15 | 1 | 20 | **1** | ✅ |
> | `c5 / c11` | 50 | 3 | 20 | **3** | ✅ |
> | `c2 / c8` | 64 | 4 | 20 | **4** | ✅ |
> | `c3 / c9` | 256 | 4 | 20 | 20 | ❌ 不动 |
> | `c6 / c12` | 200 | 未知（约束 `batch \| 40` 且 `40/batch ≥ 2`） | 40 | 40 | ❌ 不动 |
>
> 同一 `(n,batch)` 的两格（`x` 与 `x+6`）互为 `uplo = 0 / 1` 两侧；哪一侧是 `'L'` 以 `W571_N256_MASTER_SYNTHESIS.md` §7.82.5 的行序为准 —— **本文 §6 的对拍两侧都跑了**，所以结论不依赖这个对应关系。

---

## §1 改前逐字代码（`op_host\linalg_eigh.cpp` `:125-160`，带行号）

> 文件身份：**`12 500 B` / `221` 行 / `LF` 换行 / 无 BOM / md5 `B0339982596D39310D6FEAEC6C50904C`**（`[实测]` 2026-11-04）。
> ⚠️ 本项目已三次踩「同样字节数不是同一个文件」的坑 ⇒ **改之前先 `Get-FileHash` 核对这串 md5**。

```cpp
125: 
126:         // [W486g] 单变量对照：SetBlockDim 40 -> 20，其余一字不动。
127:         //   `numSlices == 1`（batch = 1）时只有 block 0 真的干活，多开的核纯粹在
128:         //   唤醒/收尾上白花时间；kernel 侧 parOk == false，不做矩阵内并行，所以砍核
129:         //   不影响任何一个数字（见 NOTE.md 的风险分析）。
130:         // [W525] ★改★ 只有"要在核间同步"的形状（n = 65..200 的全 UB 路径）才回到
131:         //   满核 launch —— 这是 SyncAll() 的硬前置 P1（子集 launch 会**永久挂死**，
132:         //   不是变慢）。P2 同理：SetScheduleMode(1) 让这些核以 batch 模式同时在位。
133:         //   其余形状保持 20 块（与底座逐位一致；n=256 的 GM 路不开并行）。
134:         //   EIGH_N200_BLOCKDIM20 = "20 块替代形态"：只改核数、不开屏障
135:         //   （20 != GetCoreNumAiv()，开了就是 P1 违规）。
136: #if defined(EIGH_N200_BLOCKDIM20)
137:         const bool parWide = false;
138: #else
139:         const bool parWide = (tiling->n > 64 && tiling->n <= 200);
140: #endif
141:         context->SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv)
142:                                      : static_cast<uint32_t>(num_cores_aiv / 2));
143:         if (parWide) {
144:             context->SetScheduleMode(1);   // ★P2★ 见 kernel EighParSync() 注释
145:         }
146:         size_t *currentWorkspace = context->GetWorkspaceSizes(1);
147:         {
148:             // [W483ws] 治疗组：n <= 64 是纯 UB 路线（aLine/smUb），从不碰 workspace，
149:             //   所以把这 32 MB 的申请直接去掉；n >= 65 保持原样（D&C 路径还要用）。
150:             const bool needGmWs = (tiling->n > 64 && tiling->n <= 256);
151:             const size_t batchSize = (tiling->batch > 0) ? static_cast<size_t>(tiling->batch) : 1u;
152:             const size_t numSlices = batchSize < static_cast<size_t>(num_cores_aiv) ? batchSize : static_cast<size_t>(num_cores_aiv);
153:             const size_t perSlice = static_cast<size_t>(EighGmSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
154:             // GM 路径要写 workspace：真机要求申请量足够大（见 tiling 头 EIGH_WS_PAD_BYTES 的说明）
155:             if (needGmWs) {
156:                 tiling->wsPadBytes = static_cast<uint32_t>(EIGH_WS_PAD_BYTES);
157:                 currentWorkspace[0] = 2 * static_cast<size_t>(EIGH_WS_PAD_BYTES) + numSlices * perSlice;
158:             } else if (kind == 0) {
159:                 // [W518] 小 n（n <= 64）：核形态是 AIV_ONLY，框架**不会**生成
160:                 //   matmul::clearWorkspace(workspace)，所以 ws 必须回到 0 —— 这正是 w502
```

**注意 `:151` 就是现成的证据**：同一函数、同一作用域、`:141` 之后 10 行，作者已经在用 `tiling->batch` 做 `> 0` 的三元兜底 ⇒ **`tiling->batch` 在 `:141` 处**当然是可用的（它比 `:151` 更早赋值，见 §3）。

---

## §2 改后逐字代码（含插入点 `H1`…`H4`）

**只有一处插入，位置 = 原 `:141-142`（`parWide` 的 `#endif` 之后、`SetBlockDim` 之前）。**
`H1`–`H4` 是**连续 4 块**，一次替换掉原两行即可；`#if defined(EIGH_N200_BLOCKDIM20)` 那一整段**一个字不改**。

```cpp
136: #if defined(EIGH_N200_BLOCKDIM20)
137:         const bool parWide = false;
138: #else
139:         const bool parWide = (tiling->n > 64 && tiling->n <= 200);
140: #endif
141:         // [W571y-BD] ★blockDim = min(batch, num_cores_aiv / 2)，**只对 n = 1..64**★
142:         //   依据（kernel 侧逐行可查，md5 b86cd8eb…）：
143:         //     aLine = kSmallALine && n<=64（:6130）⇒ smUbFast 恒真（:6133）⇒ 每矩阵走纯 UB 路；
144:         //     nSub 恒 1（:6199 ← parOk 首项是 n2Ub，:6196/:6135 要求 n > kSmallUbMaxN = 64）；
145:         //     ⇒ batchStart = blkIdx、batchStride = blkNum（:6201-6202）：核 blkIdx 只碰
146:         //     {blkIdx, blkIdx+blkNum, …}，batch <= blkNum 时只有前 batch 个核有活。
147:         //   把 blkNum 从 20 收到 batch 只删空转核，**不改任何矩阵的归属** ⇒ 逐位恒等。
148:         //   🔴 门必须写死 n <= 64：n = 65..200 的 M1DN2Solve 内 :4740 是**裸 EighParSync()**
149:         //     （SyncAll，要全部 blockDim 个核到场）⇒ 改 blockDim 会永久挂死；n = 256/更大
150:         //     （:6175 早退）预期时间也不许动。两只一律走原值。
151:         uint32_t blkDim = static_cast<uint32_t>(num_cores_aiv / 2);
152:         if (tiling->n >= 1u && tiling->n <= 64u) {
153:             const uint32_t halfBlk = static_cast<uint32_t>(num_cores_aiv / 2);
154:             const uint32_t bWant   = (tiling->batch > 0u) ? tiling->batch : 1u;
155:             blkDim = (bWant < halfBlk) ? bWant : halfBlk;
156:         }
157:         context->SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv)
158:                                      : blkDim);
159:         if (parWide) {
160:             context->SetScheduleMode(1);   // ★P2★ 见 kernel EighParSync() 注释
161:         }
```

### 插入点编号与「为什么在这里」

| 编号 | 行 | 内容 | 为什么必须在这里 |
|---|---|---|---|
| **H1** | `:141-150` | 10 行注释 | 紧贴被改的两行，改完即可自证；也因为 `:126-135` 那段老注释讲的是 `40→20`，**新旧理由必须能并肩读**，否则下一个人会把 `n≤64` 的门当成多余代码删掉 |
| **H2** | `:151` | `uint32_t blkDim = num_cores_aiv/2;`（默认值 = **改前的值**） | ①默认值必须等于旧行为，任何 `if` 不成立时都是**恒等**；②必须在 `:139` 之后（`parWide` 已定）；③`num_cores_aiv` 在 `:28` 就拿到了 |
| **H3** | `:152-156` | `n ≤ 64` 门 + `min(batch, half)` | ①门必须用 `tiling->n` 而**不是** `!parWide`（见下面的红色警告）；②`batch > 0` 兜底照抄 `:151` 的既有写法，防零核；③`half` 单独取名，避免 `num_cores_aiv/2` 抄错成 `/4` 之类 |
| **H4** | `:157-158` | `SetBlockDim(parWide ? num_cores_aiv : blkDim)` | 只把 `else` 那一支从「字面 `num_cores_aiv/2`」换成 `blkDim`；**`parWide` 分支一个字符都不动** ⇒ `n=65..200` 连编译出来的常量都一样 |

### 🔴🔴🔴 两条「看起来能省一行、其实会挂死/会亏」的写法，**明令禁止**

```cpp
// ⛔ 禁止 A：拿 !parWide 当门
context->SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv) : std::min<uint32_t>(tiling->batch, 20u));
//   parWide == false 同时覆盖 n = 1..64（想要）**和 n = 201..256（要命）**
//   ⇒ n = 256 的 blockDim 会被改成 min(4,10) = 4。n=256 现在 4 核干活、184 格面分靠在
//     20 核上，这一改**没有 SyncAll 可挡**（:6465/:6507 都有 nSub>1 守卫），
//     会静静地改掉 n=256 的时间与两格分数。**门必须是 tiling->n <= 64。**

// ⛔ 禁止 B：把门写成 n <= 200
//   n = 65..200 的 M1DN2Solve 里 :4740 是**裸** SyncAll ⇒ 只有前 batch 个核进去
//   ⇒ 永久挂死（不是变慢）。见 §4.2 的 12 点审计。
```

### 应用方式（二选一）

* **A. 手工敲**：把 `:141-142` 两行整体删掉，按上表 H1–H4 逐字敲入 18 行。
* **B. 脚本打（推荐，可复核）**：
  ```powershell
  cd D:\cann2026\ref\research\blockdim_probe
  python apply_h1_h4.py
  #   源 : md5 B0339982596D39310D6FEAEC6C50904C（不符即拒绝打补丁）
  #   旧锚点出现次数 != 1 即拒绝（防「同字节数不同文件」）
  #   出 : pkgBD_host\op_host\linalg_eigh.cpp / 237 行 / 13 807 B / md5 2D1760DA6C91B406B2C8D2C362CE4158
  ```
  然后把 `pkgBD_host\op_host\linalg_eigh.cpp` 的**字节**覆盖到 `work\w646\pkgB1\op_host\linalg_eigh.cpp`，
  覆盖后 `Get-FileHash` **必须 = `2D1760DA6C91B406B2C8D2C362CE4158`**（这就是「改对了」的可执行判据）。

> ⚠️ **编码陷阱（必读）**：源文件是 **UTF-8 无 BOM + LF**（`[实测]`：`221` 个 `LF`、`0` 个 `CR`、首字节 `0x0A`、无 `EF BB BF`）。
> **`:141` 之后有中文注释**，用 `Get-Content` / `Set-Content` / `Out-File` 处理会把 `LF` 变成 `CRLF` 甚至 `GBK` ⇒ **md5 全变**，
> 「认文件只认 md5」这条纪律当场失效。⇒ **只用 `read` 工具看、只用编辑器或 `apply_h1_h4.py` 写。**

---

## §3 `tiling->batch` / `tiling->n` 的可用性与取值路径（正面回答 §1 的关键问题）

### 3.1 取值路径（`[实测]` 逐行直读 `op_host\linalg_eigh.cpp:45-64`）

```cpp
45:         LinalgEighTilingData *tiling = context->GetTilingData<LinalgEighTilingData>();
46:         tiling->length = length_A;
47:         tiling->uplo   = uplo;
48:         tiling->maxSweeps = 400;
49:         tiling->tol       = 1e-7f;
50:         tiling->reorthEps = 1e-4f;
51: 
52:         {
53:             auto shape = context->GetInputShape(0)->GetStorageShape();
54:             int64_t dimNum = shape.GetDimNum();
55:             uint32_t n = 0, batch = 1;
56:             if (dimNum >= 2) {
57:                 n = static_cast<uint32_t>(shape.GetDim(dimNum - 1));
58:                 for (int64_t i = 0; i < dimNum - 2; ++i) batch *= static_cast<uint32_t>(shape.GetDim(i));
59:             }
60:             tiling->n     = n;
61:             tiling->batch = batch;
62:             tiling->strideN = n;
63:         }
64:         tiling->numBlocks = static_cast<uint32_t>(num_cores_aiv);
```

| 问题 | 答案 | 依据 |
|---|---|---|
| **`tiling->batch` 在 `:141` 处可用吗** | **✅ 可用。** `:61` 已赋值，`:141` 在其后 **80 行**；`:52-63` 是花括号作用域，里面那个**局部** `batch`（`:55`）在 `:63` 就死了，`:141` 处不会与 `tiling->batch` 混淆 | `[实测]` 直读 |
| 需要 `GetBatchNum()` 之类的外部入口吗 | **不需要。** 没有这个 API 的任何引用；`batch` 由 shape 的**前 `dimNum-2` 维连乘**得到，也就是「矩阵个数」。`[实测]` 全文件 `batch` 只出现在 `:55`（局部声明）/`:58`（连乘）/`:61`（写进 tiling）/`:151-152`（既有的 `>0` 兜底 + `numSlices`）+ 两条注释（`:127` `:132`） | `[实测]` `grep` |
| `batch` 的下界 | **`>= 1`**：初值 `1`，空维（`dim=0`）才会变 `0`，此时 `tiling->batch = 0` | `[实测]` `:55/:58` |
| **`n` 在 `:141` 处怎么拿** | **`tiling->n`** —— 与 `:139`（`parWide`）、`:150`（`needGmWs`）**完全同一个变量**，`:60` 赋值 | `[实测]`；`:136` 用的就是它 |
| `:139` 的 `parWide` 能直接复用当门吗 | **不能。** `parWide == false` = {`n ≤ 64`} ∪ {`n = 201..256`} ∪ {n=0}，第二类**必须不动**（见 §2 禁止 A） | `[实测]` `:139` |

### 3.2 为什么不用别的写法

* **不要**用局部变量 `n`（`:55`）——它已经在 `:63` 出了作用域。想用得把 `:52` 的花括号拆掉，**那是不必要的结构改动**。
* **不要**用 `tiling->numBlocks`（`:64` = `40`）——它是**死字段**（`[实测]`：kernel 全文件只调 `GetBlockNum()`，零引用 `numBlocks`），拿它当 `blockDim` 只会得到 40。
* **不要**新加 tiling 字段 —— 会改 `LinalgEighTilingData` 布局，`n=256` 早退分支读到的 `td_` 就不是逐位相同了（`tiling.h:60-66` 的注释专门讲过这个坑）。
* `min` 用三目写（`:155`）而不是 `std::min` —— 少一个 `<algorithm>` 依赖，也少一次「`std::min<uint32_t>` 模板参数写错」的机会。

---

## §4 `batch = 1 ⇒ blockDim = 1` 的安全性分析（含 `SyncAll` 检查）

> 这是全案**最高优先级的疑点**：`n=15`/`n=16` 四格 `batch = 1` ⇒ 改后 `blockDim = 1`，只剩 1 个核。

### 4.1 12 个 `SyncAll` 调用点逐点审计（`[实测]` `grep` kernel `b86cd8eb…`）

| 行 | 内容 | 守卫 | `n ≤ 64` 时可达？ |
|---|---|---|---|
| `:2696` | `AscendC::SyncAll();`（`EighParSync()` 函数体） | 定义 | —— |
| **`:4740`** | **`EighParSync();`** | 🔴 **裸调用**（`M1DN2Solve` 内） | **✅ 不可达**：`M1DN2Solve` 唯一调用点 `:6391` 在 `if (n2Ub)` 里，`n2Ub`（`:6135`）要求 `n > kSmallUbMaxN = 64` |
| `:5225 / :5252 / :5260 / :5270 / :5285` | `if (nSub > 1) EighParSync();` | ✅ | 不可达：`nSub = 1` |
| `:5927 / :5937 / :5939` | `if (nSub > 1) EighParSync();` | ✅ | 不可达：`nSub = 1` |
| `:6465` | `if (nSub > 1) EighParSync();`（GM 路） | ✅ | 不可达：`nSub = 1` **且** `n≤64` 走 `smUbFast` 分支（`:6273`），根本进不了 GM 分支 |
| `:6507` | `if (nSub > 1) EighParSync();` | ✅ | 不可达：`nSub = 1` |

**`nSub = 1` 的证明（`[实测]`）**：`:6199 nSub = parOk ? (blkNum/batch) : 1`，而
`:6196 parOk = n2Ub && (batch>=1) && (blkNum>=batch) && ((blkNum%batch)==0) && ((blkNum/batch)>=2)`，
**首项 `n2Ub` 就要求 `n > 64`** ⇒ `n ≤ 64` 时 `parOk ≡ false` ⇒ `nSub ≡ 1`、`sub = 0`、`batchStart = blkIdx`、`batchStride = blkNum`（`:6199-6202`）。

> ### ⇒ **`n ≤ 64` 路径上 `SyncAll` 调用次数 = 0，与 `blockDim` 取 1 / 20 / 40 无关。**
> ### ⇒ 「应到 1 个核、实到 1 个核」这个问题**不存在** —— 路径上根本没有屏障。

### 4.2 为什么 `blockDim = 1` 不会表现成「框架起 20 个但我声明 1 个」

三件事分开看：

1. **核数就是 `SetBlockDim` 的值**。`GetBlockNum()` 返回本次 launch 的 block dim（`[推导]`：AscendC 语义；本项目里也有侧证 —— `:6187` 的 `blkIdx >= blkNum` 防御式写法说明作者考虑过「两者可能不等」，但该分支在 `blkIdx ∈ [0, blkNum)` 的定义域下恒不可达）。
2. **子集 launch 早已是本包的常态**：`num_cores_aiv = 40`（`[推导]`，由 `SetBlockDim(parWide ? 40 : 20)` 反推），而 `n ≤ 64` 与 `n = 256` **一直只起 20 个核**，上线多版、`12/12 Pass`。**「起得比全核少」这件事本身没有风险，风险只在 `SyncAll`。**
3. **单核时的循环仍然覆盖全部矩阵**：`:6201-6202` 给 `batchStart = blkIdx = 0`、`batchStride = blkNum = 1` ⇒ `for (b = 0; b < batch; b += 1)` **串行跑完 batch 个矩阵**，与「核 `blkIdx` 跑 `{blkIdx, blkIdx+blkNum, …}`」的旧映射**集合完全相同**（旧 `blockDim=20 ≥ batch` 时每个核最多 1 个矩阵，核 `0..batch-1` 各跑一个；新 `blockDim ≤ batch` 时核 0 串行跑全部 / 每核跑 `batch/blkNum` 个）。

### 4.3 `[实测]` 证据（`ref\research\blockdim_probe\`）

```text
# 单点（n=16, batch=1, uplo=0, mode=0, seed=12345）改前/改后输出整档 md5
blocks=20 → 2120 B, md5 1404534661ec896349241e212ad8a904
blocks= 1 → 2120 B, md5 1404534661ec896349241e212ad8a904        ← 逐位相同
两侧 stderr 均含:  mc sync: blocks=…  syncall=0 barrier3=0 crossSet=0 crossWait=0
```

全矩阵 `432` 条配置（§6）**全部** `syncall = 0`（改前侧与改后侧都是 0），与上面第 4.1 节的静态证明一致。

### 4.4 残余风险（诚实的部分）

| 风险 | 等级 | 说明 |
|---|---|---|
| 910B 框架是否接受 `blockDim = 1` 的 AIV_ONLY launch | 🟡 **唯一真风险** | `blockDim ∈ {20, 40}` 已实测；**`1` 从未上过真机**。静态上找不到禁止理由（`AIV_ONLY` 无屏障、无 workspace、无 cube 握手），但 `[查不到]` 官方「AIV 最小 blockDim」条文 |
| `GetBlockNum()` 是否可能回 40 而 `blockDim=1` | 🟢 低 | 若真如此，旧行为（声明 20、实起 40）早就该出问题；且那条路径上 `blkNum` 只用于 `batchStart/batchStride` 的分片，核 `1..39` 会因 `blkIdx >= batch` 直接空转，结果仍逐位相同（这也是 §6 里 `blocks=20` 与 `blocks=1/3/4` 一致的原因） |
| `blockDim > batch`（核多于矩阵）的旧行为 | 🟢 无 | 这是**改前**的常态，`blocks=20 × batch ∈ {1,3,4}` 共 432 条里的**全部改前侧**都是它，逐位相同 ⇒ 空转核确实不产生任何数字 |
| `blockDim < batch`（核少于矩阵） | 🟢 不出现 | `blockDim = min(batch, 20) ≤ batch` ⇒ **生产上永远不等于「少于」**；等号（`1/1`、`3/3`、`4/4`）已逐位测过。所以「一个核串行跑多个矩阵」这条路径在生产上不会出现（除非 `num_cores_aiv < 2`，那台机器上旧代码同样退化） |

### 4.5 备好的降级式（只有在真机 `blockDim=1` 出事时用，**不要提前上**）

```cpp
// 与 §2 的 :151-156 相比，只多一行 `if (blkDim < 2u) blkDim = 2u;`（在门**内部**）
uint32_t blkDim = static_cast<uint32_t>(num_cores_aiv / 2);   // 默认值必须仍是 20！
if (tiling->n >= 1u && tiling->n <= 64u) {
    const uint32_t halfBlk = static_cast<uint32_t>(num_cores_aiv / 2);
    const uint32_t bWant   = (tiling->batch > 0u) ? tiling->batch : 1u;
    blkDim = (bWant < halfBlk) ? bWant : halfBlk;
    if (blkDim < 2u) blkDim = 2u;      // ★地板 2★：n=15/16 得 p=2（官方地板 4.16 而非 2.72）
}
```

> 🔴 **改这一行时最容易出的错**：把第一行的默认值直接写成 `2u` —— 那样 `n = 256`（`parWide=false`、不进门）会拿到 `blockDim = 2`，
> 而它本该是 `20`。**地板必须写在 `if` 里面**，默认值必须仍是 `num_cores_aiv / 2`。**

`[实测]` 这条降级式已经在复刻里编进去验过（`-DEIGH_BD_FLOOR2`）：
`blkdim_logic_floor2.exe` ⇒ **`失败项 = 0`**，且抽样行 `n=1/batch=1 → 2`、`n=256/batch=1 → 20`（**没被误伤**）、`n=200 → 40` 不变。
代价（`[推导]`，按 §5 的地板曲线）：`n=15/16` 从 `p=1`（省 `9.12`）退到 `p=2`（省 `7.68`），四格少约 `1.4` 榜面单位 ⇒ 估 `+0.3` 分左右。
**这条降级式不进本次提交包**，理由是它把 `+4.28` 里最大的一块削掉，而 `blockDim=1` 没有找到任何「不该」的理由。

---

## §5 地板是否随 `blockDim` 缩放（含 `[查不到]` 声明）

**结论：✅ 随 `blockDim` 缩放，但**不是线性**，用的是官方空 kernel 地板曲线（凹向上、20 核后趋饱和）。三条依据如下。**

### 5.1 官方空 kernel 地板曲线（`[文档]`，转引 `W571_N256_MASTER_SYNTHESIS.md:4620-4623`，原文单位：微秒）

| `blockDim` | `1` | `2` | `3` | `4` | `6` | **`20`** | `24` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 空 kernel 地板 | **2.72** | 4.16 | 5.96 | 7.42 | 9.20 | **11.84** | 12.66 |

⇒ 我们三档 `blockDim` 的地板与相对 `blockDim=20` 的节省（`W571y_CELL_TIMES.md §4.3` 同口径）：

| 格 | `batch` | 改前 `blockDim` | 改后 | 改后地板 | **省** |
|---|---:|---:|---:|---:|---:|
| `c1/c7`（`n=16`）、`c4/c10`（`n=15`） | `1` | `20`（11.84） | **`1`** | **2.72** | **9.12** |
| `c5/c11`（`n=50`） | `3` | `20`（11.84） | **`3`** | **5.96** | **5.88** |
| `c2/c8`（`n=64`） | `4` | `20`（11.84） | **`4`** | **7.42** | **4.42** |

这与 §7.88.5 的四格 / 八格拆分（`+0.84` vs `+5.12`，100% 兑现时）**同一口径**：那张表的绝对量本就是照着这条地板曲线折出来的（`[推导]`，本文只复算、不改判）。

### 5.2 这条曲线是「凹向上」的，所以**不要**用线性外推

`p: 1 → 20` 涨 `11.84 − 2.72 = 9.12`（每核 `0.48`），`p: 20 → 24` 只涨 `0.82`（每核 `0.21`）。
⇒ 「`blockDim=20` 的地板 `11.84` 按比例缩到 `p=1` 只剩 `0.6`」这个算法是**错的**，会高估收益 `4.5×`。
**`batch=1` 的收益上限就是 `9.12`，不是 `11.2`。**

### 5.3 `[查不到]` 三条（必须写清，不许含糊）

1. **`[查不到]` 这条曲线是 `MIX` 口径还是 `AIV_ONLY` 口径**（`W571_N256_MASTER_SYNTHESIS.md:4620-4623` 原文只写「`p` 扫，Mix 口径」）。我们 `n ≤ 64` 是 **key 0 = `AIV_ONLY`**（`op_host:123`），而 `AIV_ONLY` 的 launch 路径不生成 `matmul::clearWorkspace`、不调度 cube ⇒ **地板形状可能不同**（很可能更低、更平）。
2. **`[查不到]` 官方没有给出「AIV 核数 → 启动开销」的公开公式**。§7.86.2 已判「每次 launch 地板 `F` 不可辨识」。
3. **`[查不到]` 空转核是否仍分摊 `TensorDesc`/`TPipe`/workspace 的初始化**。唯一旁证是 `W571_N256_MASTER_SYNTHESIS.md:9607`：hostsim 的 `est` 计数器在 `blocks ∈ {1,4,20}` × `{15,16,50,64}` **四形状三档完全相同** ⇒ 指令级做功与核数无关；但 `est` **不能换算绝对时间**（同页 `:9616` 明确警告）。
   ⇒ **判断依据（`[推导]`）**：地板曲线在 `p=1..24` 上**单调增**（`2.72 → 12.66`），说明「多起来的核」确实在付代价，即空核不是零成本。

### 5.4 若地板**不**随 `blockDim` 缩放，会怎样

则本项收益 = `0`（只剩「少起 19 个核」在 `SyncAll`/`TPipe` 上的微量项），**但 `12/12` 仍成立**（逐位恒等是**数值**命题，与耗时无关）。
⇒ **本项的风险属性是「可能白干」，不是「可能 WA」** —— 这正是它值得单独成一包的理由。

---

## §6 hostsim 逐位对拍方案与对拍矩阵

### 6.1 方案（`ref\research\blockdim_probe\`，**`work\` 只读**）

**关键认识**：`blockDim` 是 **host 决定、kernel 通过 `GetBlockNum()` 读取**的；所以**不需要改 kernel 一个字节**，
也不能靠「改 host 再编」来验（hostsim 只编 kernel）。正确的等价做法是：

> **同一份 kernel 源码，两次运行只换「启动核数」这一个参数。**
> hostsim 的 `blocks` 参数 = 真机 `GetBlockNum()`（`tools/hostsim/host_main.cpp` 用 N 个 `std::thread` + 真 pthread 屏障映射 N 个 AIV 核）。
> ⇒ `blocks = 20`（改前）vs `blocks = min(batch,20)`（改后）。

| 文件 | 作用 |
|---|---|
| `bd_bitexact.py` | 对拍驱动。自己 `g++` 编到 `build\hostsim_bd.exe`（**不写 `tools\hostsim\.cache`**，不污染别人） |
| `bd_bitexact_result.txt` / `.json` | 逐条结果（432 条） |
| `blkdim_logic.cpp` / `blkdim_logic_out.txt` | §2 那段 **host 侧代码的独立复刻**（stub 掉 `SetBlockDim`），表驱动证明「门」对 `n>64` 是恒等；含 `-DEIGH_N200_BLOCKDIM20` 变体 |
| `apply_h1_h4.py` | 把 H1–H4 精确打到 `op_host` 副本（md5 校验 + 锚点唯一性校验） |
| `pkgBD_host\op_host\linalg_eigh.cpp` | 改后 `op_host` 的**参考成品**（`237` 行，md5 `2D1760DA6C91B406B2C8D2C362CE4158`） |

```powershell
cd D:\cann2026\ref\research\blockdim_probe
python bd_bitexact.py --quick     # 四小格 + 三缺陷格，56 条（每次运行约 0.5 秒，全程约 35 秒）
python bd_bitexact.py             # 全矩阵 432 条（全程约 3.5 分钟）
```

### 6.2 判据（**位模式，不是 `isclose`**）

| 编号 | 判据 |
|---|---|
| **C1** | `W`（特征值）区 `uint32` 位模式逐个相同 |
| **C2** | `V`（特征向量）区 `uint32` 位模式逐个相同 |
| **C3** | 整输出档 md5 相同（兜底：连 `A` 回读区也比） |
| **C4** | 两侧 `syncall` 计数**都 = 0**（`n ≤ 64` 零屏障；若不是 0 ⇒ 说明走到了不该走的分支） |

### 6.3 对拍矩阵（`[实测]` 已跑完）

`n ∈ {1, 2, 3, 8, 15, 16, 24, 40, 50, 56, 64}`（覆盖任务书要求的 11 个点），`batch ∈ {1,3,4}`（平台真值 + 边界），
`uplo ∈ {0,1}`，`seed ∈ {12345, 1, 7}`，数据族 **3 个**：

* `mode 0` —— 随机对称族；
* `mode 1` —— 强聚集谱（每 4 个一簇，压 deflation）；
* `mode 9` —— 外部矩阵：**显式 `gap = 2.5e-4` 簇族**（`D_k = k·2.5e-4`，`A = Q D Qᵀ` 后 float32 对称化），即判据窗口 `g ∈ [2.5e-4, 6e-4]` 的**下沿**。

| `n` | `batch` | `blockDim` | 配置数 | 逐位相同 | `syncall` |
|---:|---:|---|---:|---:|---|
| 1 | 1 | `20 → 1` | 18 | 18 | `0 / 0` |
| 2 | 1 | `20 → 1` | 18 | 18 | `0 / 0` |
| 3 | 1 | `20 → 1` | 18 | 18 | `0 / 0` |
| 8 | 1 / 3 / 4 | `20 → 1 / 3 / 4` | 54 | 54 | `0 / 0` |
| **15** | 1 / 3 | `20 → 1 / 3` | 36 | 36 | `0 / 0` |
| **16** | 1 / 3 / 4 | `20 → 1 / 3 / 4` | 54 | 54 | `0 / 0` |
| **24** | 1 / 3 / 4 | `20 → 1 / 3 / 4` | 54 | 54 | `0 / 0` |
| **40** | 1 / 3 / 4 | `20 → 1 / 3 / 4` | 54 | 54 | `0 / 0` |
| **50** | 3 / 1 | `20 → 3 / 1` | 36 | 36 | `0 / 0` |
| **56** | 1 / 3 / 4 | `20 → 1 / 3 / 4` | 54 | 54 | `0 / 0` |
| **64** | 4 / 1 | `20 → 4 / 1` | 36 | 36 | `0 / 0` |
| **Σ** | | | **432** | **432** | **全 0** |

> ### ⇒ **`432 / 432` 逐位相同（含 `n = 24 / 40 / 56` 三格的 `uplo='L'`）。**
> ### ⇒ 这三格有已知的「`pad == n` 但 `vst != pad`」**既有**缺陷（`W571y_SIZE_BUG_SWEEP.md` B1 类；`uplo='L'` 时错）—— 本次对拍要证的正是「**错也错得一模一样**」：改 `blockDim` **没有**意外影响别的路径。✅

⚠️ **行号更正（按「认文件只认 md5」的纪律，以 `b86cd8eb…` 为准）**：任务书里的 `:3816 if (pad == n)` 在本 md5 里**不是**那一行 —— `:3816` 是一个函数的收尾 `}`，`M1DALineSolve` 从 `:3818` 才开始。
本文件 `pad == n` 共 **7** 处：`:2822`、`:3045`、`:3111`、`:3865`、`:4550`、`:4555`、`:4902`；其中**缺 `vst == pad` 守卫**的是 `:2822`（`Vp = (pad == n) ? Q : Sm[Vo]`）与 `:3111`（`M1DS0FillUb` 的整块搬入），而 `:3045` / `:3865` 已经带守卫。
**本文不判断这三格究竟错在哪一行**（那是 `W571y_SIZE_BUG_SWEEP.md` §B1 的活）；本节只证一条：**改 `blockDim` 前后这三格的 `W`/`V` 位模式一模一样**。

### 6.4 三条「怎么用这份结果」的纪律

1. **本结果只证「改 `blockDim` 不改任何一个 `uint32`」**，不证「数值对」 —— 数值对不对看 `b86cd8eb…` 的既有基线（12/12）。
2. **已知坑**：`host571y.cpp`/旧单线程 harness 里 `blocks > 1` + `SyncAll` 会永久死锁。本仓 `host_main.cpp` 已用真屏障，**且 `n ≤ 64` 路径 `syncall = 0`**，所以不会撞；但**不要**拿这套脚本去跑 `n = 65..200` 的「改后」情形（那里屏障是真的，会被 `:4740` 卡住 —— 那正是本次不改它的理由）。
3. `[实测]` **不覆盖**：`n = 65..200`（改后侧不该存在）、`n = 256`、`batch > blockDim` 的组合（平台形状不存在）、以及**真机**上 `blockDim = 1` 是否被接受（§4.4）。

---

## §7 回滚方式（硬规则）

> ### 🔴 纪律原文：「翻 `constexpr` 开关」**不是**回滚 —— 语义相同但二进制不同；`WA` 之后你面对一个「语义正确但 `t` 未知」的二进制，比「已知 `36.97`」更糟（`W571y_SYNC_VEC_IMPL.md` §6.2）。
> ### ⇒ 回滚 = **覆盖文件字节 + 复核 md5**。

### 7.1 提交前 pin（0 成本，必须做）

```powershell
$src = 'D:\cann2026\work\w646\pkgB1'
$pin = 'D:\cann2026\ref\research'
Copy-Item "$src\op_host\linalg_eigh.cpp"        "$pin\_pin_b86cd8eb_op_host.cpp"        -Force
Copy-Item "$src\op_kernel\linalg_eigh.cpp"      "$pin\_pin_b86cd8eb_op_kernel.cpp"      -Force
Copy-Item "$src\op_kernel\linalg_eigh_tiling.h" "$pin\_pin_b86cd8eb_tiling.h"           -Force
Copy-Item "$src\op_kernel\tiling_key_linalg_eigh.h" "$pin\_pin_b86cd8eb_tiling_key.h"   -Force
Get-FileHash "$pin\_pin_b86cd8eb_*.cpp","$pin\_pin_b86cd8eb_*.h" -Algorithm MD5 |
  Format-Table Hash,Path -AutoSize
```

> `b86cd8eb` = **本包的 `op_kernel` md5 前 8 位**，只当「包标签」用（四个文件同属一包）；每个文件各自的真 md5 见下表。
> 若更想按「改前 host md5」命名，把标签换成 `b0339982` 也一样 —— 关键是**同一包的备份用同一个标签**，翻包时不会混。

### 7.2 四件套的期望 md5（`[实测]` 2026-11-04，改前基线）

| 文件 | 字节 | md5（大写） |
|---|---:|---|
| `op_kernel\linalg_eigh.cpp` | `272 575` | **`B86CD8EBB3B0F99C0C34EBD1340D87E1`** |
| `op_kernel\linalg_eigh_tiling.h` | `4 015` | `9114B0BEA7881C9523A63AA50CF70D43` |
| `op_kernel\tiling_key_linalg_eigh.h` | `3 160` | `20C1527BA2D1D260B55B8BB4D03C085D` |
| `op_host\linalg_eigh.cpp` | `12 500` | **`B0339982596D39310D6FEAEC6C50904C`** ← 改前 |
| `op_host\linalg_eigh.cpp`（**改后**） | `13 807` | **`2D1760DA6C91B406B2C8D2C362CE4158`** ← `apply_h1_h4.py` 产物 |

**⇒ 本次改动只允许** `op_host` 那一串变；**另外三串必须一位不变**（尤其 `op_kernel` 的 `b86cd8eb…`：它一字未动，所以 `12/12` 的既有正确性基线**原样继承**）。

### 7.3 回滚（两条命令 + 一次复核）

```powershell
# ① 覆盖字节（op_host 回到改前；op_kernel 本就该没动，覆盖是保险）
Copy-Item 'D:\cann2026\ref\research\_pin_b86cd8eb_op_host.cpp'   'D:\cann2026\work\w646\pkgB1\op_host\linalg_eigh.cpp'   -Force
Copy-Item 'D:\cann2026\ref\research\_pin_b86cd8eb_op_kernel.cpp' 'D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp' -Force

# ② 复核（两串都必须逐字相等，否则**不算回滚成功**）
(Get-FileHash 'D:\cann2026\work\w646\pkgB1\op_host\linalg_eigh.cpp'   -Algorithm MD5).Hash
#   ⇒ 必须 = B0339982596D39310D6FEAEC6C50904C
(Get-FileHash 'D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp' -Algorithm MD5).Hash
#   ⇒ 必须 = B86CD8EBB3B0F99C0C34EBD1340D87E1
```

**回滚后的预期**：榜面 `t` 与 `36.97` 那一版**逐位同包**（同样的四个 md5）⇒ 分数必然回到 `36.97 / 12-12`，**不需要再做任何验证**。

### 7.4 什么时候才回滚

| 现象 | 动作 |
|---|---|
| `Compile Error` / `Runtime Error` | **立即回滚**（这不是本改动的语义，是环境/语法事故） |
| **`Wrong Answer`** | **立即回滚** —— `[推导]` 逐位恒等 ⇒ 若 `WA`，只可能是「`blockDim=1` 让框架走了完全不同的路径」（例如 kernel 根本没跑），必须原样退 |
| `12/12 Pass` 但 `t` 原地不动 | **不回滚**：本项按 §5.4 是「可能白干」，白干就留着（无风险、无成本）；继续做别的杠杆 |
| `12/12 Pass` 且 `t` 有改善 | 保留；`_pin_*` 不要删（下次杠杆还要用） |

---

## §8 提交前 `12/12` 预演清单（10 条）

> `ranking_submission_mode = "latest"` ⇒ **一次 `WA` 清零 `36.97`**。下面每条都要有**可粘贴的输出**，不许「我记得」。

| # | 检查项 | 命令 / 判据 | 期望 |
|---|---|---|---|
| **1** | **`op_kernel` 一字未动** | `(Get-FileHash …op_kernel\linalg_eigh.cpp -Algorithm MD5).Hash` | **`B86CD8EBB3B0F99C0C34EBD1340D87E1`**（≠ ⇒ 立刻停手） |
| **2** | `op_host` 是预期的改后版本 | 同上 | `2D1760DA6C91B406B2C8D2C362CE4158` |
| **3** | 另两个头文件没被顺手动过 | 同上 | `9114B0BE…` / `20C1527B…` |
| **4** | **门** = `n ≤ 64`，不是 `!parWide` | 在 `op_host:152` 目视 `tiling->n >= 1u && tiling->n <= 64u`；再跑 `blkdim_logic.exe` | `失败项 = 0`（含 `-DEIGH_N200_BLOCKDIM20` 变体也是 0） |
| **5** | **`sync` 守卫**没被顺手改 | `Select-String -Path …op_kernel\linalg_eigh.cpp -Pattern 'EighParSync\|SyncAll'` | **13 行**（`:2695/:2696` + 11 个调用点），且 `:4740` 仍是**裸调用** |
| **6** | `op_host` 编码没被换成 CRLF/GBK | `[System.IO.File]::ReadAllBytes(...)`：`CR` 数 = `0`，无 `EF BB BF` | `0` / 无 BOM |
| **7** | **逐位对拍**复跑 | `python bd_bitexact.py` | `432` 条全 `IDENT`，末行「全部逐位相同」 |
| **8** | **`n` 覆盖**：`n ≤ 64` 的 4 个平台格都在矩阵里 | 上面 §6.3 表 | `15/16/50/64` 四行俱在，`batch = 1/3/4` 各自命中 |
| **9** | **`uplo` 覆盖**：`0` 与 `1` 都跑过（尤其 `n=24/40/56` 的「`pad == n` 但 `vst != pad`」既有缺陷格） | `bd_bitexact_result.txt` 中 `n=24/40/56` 各有 `uplo=0` 行 | 均 `IDENT`（「错也错得一样」） |
| **10** | **包内容 = 恰好 4 个文件**，无 `_pin_*`、无 `probe`、无 `build` | 上传前列目录 | `op_host\linalg_eigh.cpp` + `op_kernel\{linalg_eigh.cpp, linalg_eigh_tiling.h, tiling_key_linalg_eigh.h}` |
| **10b**（附加） | **`EIGH_N200_BLOCKDIM20` 不许被定义** | `Select-String -Path … -Pattern 'define EIGH_N200_BLOCKDIM20'` | **无输出**（只有 `#if defined(…)` 那一处引用） |

**提交后第一件事**：读回 `12` 行 `time`/`tbest`，把 `n=15/16/50/64` 四格的 `t` 与 `36.97` 那一版对比，把**实测兑现率**填进 `W571y_CELL_TIMES.md`（这是本项唯一的未知量，§5.3）。

---

## §9 未证实清单

| # | 未证实项 | 影响 | 怎么消掉 |
|---|---|---|---|
| 1 | **910B 框架接受 `blockDim = 1`（AIV_ONLY）** | 若不是 → `WA`/`RE`，全案归零（有 §7.3 回滚） | **只能靠这一次真机提交**；或先查 `aclnn`/`GetCoreNumAiv` 侧文档 `[查不到]` |
| 2 | **官方空 kernel 地板曲线是 `MIX` 还是 `AIV_ONLY` 口径** | 决定 §5 的 `9.12 / 5.88 / 4.42` 是否成立 | `[查不到]`；只能靠榜面 `t` 反读 |
| 3 | **`n = 200` 的真 `batch`** | 不影响本改动（门挡死了），只影响「(200,3) 不可能」的表述强度 | 约束是 `batch \| 40` 且 `40/batch ≥ 2` ⇒ `batch ∈ {1,2,4,5,8,10,20}`（`[推导]`，见 `:4740` 死锁论证） |
| 4 | **`GetBlockNum() == SetBlockDim`** 的严格语义 | 若不等，§4.2 的论证要重写（但 §4.4 已说明最坏情形仍逐位相同） | `[推导]`+`[文档]`；一次加 `printf` 的探针提交**不允许**（`latest` 下会清零） |
| 5 | **空转核是否分摊 `TensorDesc`/`TPipe` 初始化** | 决定地板之外还剩多少收益 | hostsim `est` 只证「指令做功与核数无关」，**不能换算时间** |
| 6 | **`t` 的实际兑现率** | `+5.12` 是 100% 兑现；25/50/75% ⇒ `+1.01/2.17/3.52` | 提交后榜面直接给（§7.4 表：白干也不回滚） |
| 7 | `[实测]` 未覆盖 `batch > blockDim` 的平台外组合 | 无（平台形状不存在） | 不做 |

---

## §10 参考行号索引

### 10.1 `op_host\linalg_eigh.cpp`（改前 `221` 行 / md5 `b0339982…`；改后 `237` 行 / md5 `2d1760da…`）

| 内容 | 改前行 | 改后行 |
|---|---|---|
| `num_cores_aiv = platform.GetCoreNumAiv()` | `:28` | `:28` |
| `tiling = GetTilingData<>()` | `:45` | `:45` |
| `n` / `batch` 解析 → `tiling->n` / `tiling->batch` | `:52-63`（赋值在 `:60`/`:61`） | 同 |
| `tiling->numBlocks`（**死字段**） | `:64` | `:64` |
| `kind = (n > 64) ? 1 : 0` → `ASCENDC_TPL_SEL_PARAM` | `:123-124` | `:123-124` |
| `parWide` 定义（含 `EIGH_N200_BLOCKDIM20` 分支） | `:136-140` | `:136-140` |
| **`SetBlockDim(...)`（本次改动）** | **`:141-142`** | **`:141-158`**（H1–H4） |
| `if (parWide) SetScheduleMode(1)` | `:143-145` | **`:159-161`** |
| `currentWorkspace` / `needGmWs` / `wsPadBytes` | `:146-182` | **`:162-198`** |
| `EighGmSliceFloats` 使用 | `:153` | `:169` |

> ⚠️ **`:142` 之后的所有 `op_host` 行号整体 `+16`** —— 引用旧行号时必须注明是「改前」。

### 10.2 `op_kernel\linalg_eigh.cpp`（`6 519` 行 / `272 575 B` / md5 **`b86cd8eb…`**，**本次零改动**）

| 内容 | 行 |
|---|---|
| `kSmallUb = true` / **`kSmallUbMaxN = 64`** / `kSmallUbMaxIter` | `:2779-2781` |
| `kSmallALine = true` / **`kSmallALineMaxN = 64`** | `:3023` / `:3030` |
| `EighParSync() { AscendC::SyncAll(); }` | `:2695-2696` |
| **裸 `EighParSync()`（唯一无守卫，在 `M1DN2Solve` 内）** | **`:4740`** |
| `M1DN2Solve` 定义 / 唯一调用点（`if (n2Ub)`） | `:4531` / `:6388-6392` |
| `M1DALineSolve`（`n ≤ 64` 的实路） | `:3818` |
| `pad == n` 但 `vst != pad` 的既有缺陷点位（缺 `vst == pad` 守卫） | **`:2822`**、**`:3111`**（`:3045`/`:3865` 已带守卫） |
| `Process()` 入口、`blkIdx`/`blkNum` | `:6105` / `:6127-6128` |
| `aLine` / `smUb` / `smUbFast` | `:6130` / `:6131` / `:6133` |
| **`n2Ub`**（要求 `n > 64`） | **`:6135-6136`** |
| `if (n > 256) return;` | `:6175` |
| CPU-debug 早退（`n>50 && !smUb && !n2Ub`） | `:6184` / `:6187` |
| **`parOk`** | **`:6196-6197`** |
| **`nSub` / `sub` / `batchStart` / `batchStride`** | **`:6199-6202`** |
| 批循环 `for (b = batchStart; b < batch; b += batchStride)` | `:6261` |
| `smUbFast` 分派（`aLine` → `M1DALineSolve`） | `:6273-6279` |
| GM 路 `nSub>1` 屏障 | `:6465` / `:6507` |

### 10.3 `op_kernel\linalg_eigh_tiling.h`（`67` 行 / md5 `9114b0be…`，**零改动**）

`LinalgEighTilingData` 字段序：`:48-67`（`length, batch, n, uplo, strideN, numBlocks, maxSweeps, tol, reorthEps, reserve0, wsPadBytes`）——**不许加字段**。

### 10.4 本目录产物（`D:\cann2026\ref\research\blockdim_probe\`）

| 文件 | md5 / 规模 | 说明 |
|---|---|---|
| `apply_h1_h4.py` | —— | 打补丁（校验源 md5 + 锚点唯一） |
| `pkgBD_host\op_host\linalg_eigh.cpp` | `13 807 B` / `237` 行 / `2D1760DA6C91B406B2C8D2C362CE4158` | 改后 host 参考成品 |
| `bd_bitexact.py` | —— | 432 条位级对拍驱动 |
| `bd_bitexact_result.txt` / `.json` | 432 条 | **全 `IDENT`** |
| `blkdim_logic.cpp` / `blkdim_logic_out.txt` | 264 行表 / 失败 `0` | 门逻辑表驱动自检（三种编译档：默认 `失败 0`、`-DEIGH_N200_BLOCKDIM20` ⇒ `blkdim_logic_out_ALT.txt` `失败 0`、`-DEIGH_BD_FLOOR2`（§4.5 降级式）⇒ `blkdim_logic_out_FLOOR2.txt` `失败 0`） |
| `bd_full_run.log` | —— | 全矩阵运行日志 |

---

### 一句话给下游

**把 `op_host\linalg_eigh.cpp` 的 `:141-142` 换成 §2 的 H1–H4（18 行），跑 `apply_h1_h4.py` 或 `blkdim_logic.exe` 确认 `失败项 = 0`，`Get-FileHash` 到 `2D1760DA…`，`op_kernel` 必须仍是 `b86cd8eb…`，然后单独提交这一个包。** 除了 `blockDim = 1` 能不能被 910B 接受（唯一未验项，且已有回滚路径）之外，这条路每一格都有可复现的位级证据。
