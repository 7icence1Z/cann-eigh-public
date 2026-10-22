# W24-VP610 · eigh 行块 DMA 在无缓存（safe128）基底上的复核

- 实例：VP-610（W24 · 探索节点 `eigh:vp-610-rowdma`）
- 基底：`work/m4-compute-apply-20261016/cannlab-kit/variants/safe128`（= `largen-256` + kernel `n>256→n>128` + host `needGmWs ≤256→≤128`，**无 gm-ub-cache**）
- 变体：`work/W24-V610-rowdma/code`（safe128 + 行块 DMA，diff **54 行**）
- 结论：**假设按当前构造被证伪** —— 变体本身成立（可编译、数值 bit 级等价），但在 safe128 基底上「≥10% time 收益」的上限只有约 4%（n=64 是唯一真实计算的 shape，backtransform 占比 ≈5%）；n=200/256 两类 case 在 safe128 上根本不进计算。详见 §3。

---

## 1. J1 审计：safe128（n>50 GM 路径）的数据搬运点

safe128 的 n>50 分支全部走 GM 标量（`TfCtx{nullptr, wsB}`，`tf_get/tf_set` → `__gm__ float*` 索引）。
逐点清单（行号为基底 `safe128/op_kernel/linalg_eigh.cpp`）：

| # | 位置 | 搬运形态 | 量级 | 可换行块 DMA？ | 本轮处置 |
|---|---|---|---|---|---|
| ① | L2873–2876 | A_eff 组装：`srcA[i*n+j]` GM 标量读 + `tf_set(tGm, AB+i*n+j)` GM 标量写 | n²×4 次 | 可（需三角补全 + 转置），改动大 | **不动**（列入后续） |
| ② | L2406–2407 | ZB **列采集** `tf_get(t, ZB+r*n+col)`：行主序 ZB 的列访问，stride = 8n B | 2n 次/列 ⇒ 2n² | 可（strided `DataCopyPad`，srcStride 以 32B 计） | **不动**（O(n²)，相对 ③ 可忽略） |
| ③ | L2413–2418 | 内层 r 循环：VB 第 k 行读（2 次 GM）+ out 向量读（2 次）+ 写回（2 次）= **6 次 GM 标量/元素** | ≈3n³ | **是**（VB 行源连续；out 向量为 O(n) 行缓冲） | **本轮替换（本例核心）** |
| ④ | L2420 | `QoutGm[r*n+col] = M1O(r).hi` 列散布写（stride 4n B） | n² | 可（写 QT 后整体转置） | 不动（O(n²)） |
| ⑤ | L2535 `PostMGSAndNormalizeColsGm` | Kahan 列范数 + GS 消去 + 归一化，全 GM 标量 | ≈3n² | 部分（点积可向量化） | 不动（O(n²)） |
| ⑥ | L2886–2896 | V 写回：逐行 `Q.SetValue` 打包 + `DataCopyPad(gV[r*n], Q, cpRow)` | n 次 DMA | — | **已是行连续 DMA**，无需改 |

### 32B 对齐约束（本变体实际依赖的）

1. **UB 目的块按 32B datablock 计量**：`DataCopyExtParams(blockCount, blockLen, srcStride, dstStride, rsv)`
   - `blockCount=1, blockLen=8n B`（本例用法）⇒ 整行在 UB 内**连续打包**，元素 r 落在 `float[2r]/[2r+1]`；
   - 若用 `blockCount=n, blockLen=8`（`safe128-bkt-vbrow` 的 `tf_get_row32` 口径）⇒ 每个 8B 元素被补齐到一个 32B datablock，元素 r 落在 `float[8r]/[8r+1]`，UB 需求 8n floats。
2. **`srcStride/dstStride` 以 32B 为单位** ⇒ 只有「元素/行跨度」是 32B 整数倍时才能用 strided DMA：
   TwoFloat 行跨度 = `8n` B ⇒ 要求 **n % 4 == 0**（n=64/100/128/200/256 ✓，n=52 ✗）。
3. **float 行**：n=256 → 1024B = 32×32 ✓；n=200 → 800B = 25×32 ✓；n=52 → 208B = 6.5×32 ✗。
   ⇒ 本变体**只用 blockCount=1 的整行连续搬移**，因此对 n 无 %4 约束（n=52 已实测 bit 等价）。
4. UB 预算：`EIGH_UB_USABLE = 188416` B；n>50 路径原用量很小，本变体新增 `4n+8` floats
   （out `2(n+2)` + VB 行 `2n`）⇒ n=128 时 520 floats = 2080 B，仍在守护式（L2707）内。

---

## 2. J2 变体（`work/W24-V610-rowdma/code`）

**改法（54 行 diff，见 `instances/VP-610/evidence/j2_diff.patch`）**

1. 新增 `tf_get_rowpack(ub, r)`：从 UB 行缓冲取第 r 个 TwoFloat（连续打包口径 `[2r]/[2r+1]`）。
2. `M1DBacktransformGm` 增加两个 UB 行缓冲参数：
   - `outUb`（`2(n+2)` floats）：**out 向量常驻 UB**，`TfCtx cO{&outUb, nullptr}` ⇒ 内层每元素少 4 次 `__gm__` 标量读写；
   - `vbRow`（`2n` floats）：**行块 DMA** —— 每个 k 用一次
     `DataCopyPad(vbRow, gVB[2*k*n], blockCount=1, blockLen=8n B)` 把 VB 第 k 行整行搬入 UB，
     配 `S_MTE2/MTE2_S(EVENT_ID4/5)`，替代内层每元素 2 次 `__gm__` 标量读。
3. `M1DSolve2Gm` / `Process` 传递缓冲并计入 UB 守护预算。

**为什么这是「换基底复核」而不是重走 vbrow**：`safe128-bkt-vbrow`（Round 4）是
`safe128 + gm-ub-cache + vbrow`，其中 gm-ub-cache 自身在真机 **+20~31%**（`eigh:safe128-gm-ub-cache-slowdown`）。
本例基底**完全不含 ubLo/ubHi 机制**（`TfCtx` 仍是 2 字段），out 向量用的是**专用张量 + 专用 TfCtx**，
零边界比较开销 —— 与被否证的「全局 UB 常驻标量段」不是同一实现。

**未做的部分（诚实标注）**：「向量化 rank-1 更新」**没有做**。TwoFloat 的 `tf_two_sum/tf_two_prod`
是逐元素串行误差补偿，向量指令无法保持同一运算次序 ⇒ 会破坏 J2 的 bit 级等价要求。
本例的「rank-1」仍是标量算术，只把它的**数据来源**从 GM 换成 UB。

**本地验证（命令与原始输出见 `instances/VP-610/evidence/`）**

```bash
bash work/W24-V610-rowdma/check_build.sh /tmp/vm3-VP-610-build       # → kernel/host 语法 rc=0
# 数值：CPU 域 tikicpulib，base(safe128) vs var 各跑一遍，dump w+V 原始 float，cmp
#   n=52 b=1 u=L / n=64 b=1 u=L / n=64 b=2 u=U / n=100 b=1 u=L  → 4/4 字节完全一致 (diff_floats=0)
```

- 编译：`j2_build.log` → `kernel 语法 OK` / `host 语法 OK` / `build_rc=0`
- 数值：`j2_dump_compare.log` → 4 shape × (w,V) 全部 `diff=0 BYTE_IDENTICAL`
- 鉴别力：`j2_sensitivity.log` → 把行块缓冲读替换为 `tf_mk(0.0f)` 后 dump **不同** ⇒ 上述 diff=0 不是假阳性
- 坑：CPU 仿真下 n>50 有 `GetSubBlockNum()<=1 → return` 守卫（L2715），必须 `MIX_MODE` 启动才让 AIV 拿到 `subnum=2`
  （AIC 与 AIV_1 都提前 return，实际只有 AIV_0 干活）；`g_taskRation=2` 直接赋值无效（会被 `SetKernelMode` 覆盖）。
- **仿真墙钟不可作性能判据**（`shared:tikicpulib-no-perf-or-numerics-gate`）：本例 sim 里变体反而更慢（0.5s→2.1s），
  只是因为 sim 的 `DataCopyPad` 是 memcpy 而 GM 标量是数组索引，无 MTE/标量队列成本模型。

---

## 3. J3 同 shape 预期 time 与 falsifies

### 3.1 先摆硬约束：safe128 基底上「可测」的 shape 只有一个

`safe128/op_kernel/linalg_eigh.cpp:2707` 的守护是 **`n > 128 → return`**。因此真机上：

| tc | n | batch | safe128 实测（CHANGELOG Round 1/3） | 本变体是否改变 |
|---|---|---|---|---|
| tc1 / tc7 | **64** | ? | 131 736 / 118 395 µs（真实计算） | **是（唯一可判）** |
| tc0/3/6/9 | 16/15 | 1 | 2 515 / 2 074 / 2 558 / 2 199 µs | 否（n≤50 UB 路径，未改） |
| tc4/10 | 50 | 3 | 74 167 / 69 428 µs | 否（n≤50 UB 路径，未改） |
| tc2/8 | **256** | 4 | 95 µs（守护 return） | 否（仍 return） |
| tc5/11 | **200** | 2 | 95 µs（守护 return） | 否（仍 return） |

⇒ **n=256,b=4 与 n=200,b=2 在 safe128 基底上 time=95µs，本变体不改守护，这两个 shape 没有可比时间。**
只有把守护放宽到 n≤200（等于重走已否证的 `safe200`：真机 12/12 Fail、整批 331s、单 case ≈75s）才能取到 n=200 的 per-case 时间。

### 3.2 预期 time（n=64，唯一可算 shape）

已知口径（CHANGELOG Round 5 实测）：backtransform 在 n=64 占总 time **≈5%**。内层每元素 6 次 GM 标量访问，
本变体把 6 次全部移出 GM（VB→UB 行缓冲、out→UB），保守留 15% 给 DMA 启动/事件同步与 UB 标量读：

| 项 | 数值 |
|---|---|
| tc1 现状 | 131 736 µs |
| backtransform 段现状（5%） | ≈6 587 µs |
| 该段可省（×0.85） | ≈5 599 µs |
| **tc1 预期** | **≈126 100 µs（−4.3%）**，合理区间 −2% ~ −5% |
| tc7 现状 118 395 µs → 预期 | ≈113 400 µs（−4.3%） |
| 整批 | 181 s → ≈175 s（−3%） |

**n=200,b=2（若同时放宽守护；本变体不含此改动）**：backtransform 占比在 n=256 实测 29.4%，
n=200 取 ≈25% ⇒ 单 case 75 s → 预期 **≈59~63 s（−16%~−21%）**；但该 shape 会先撞 12/12 Fail / 整批墙，
取不到干净的 per-case time。

### 3.3 falsifies 判读（机器可判定）

- **falsifies（假设证伪）**：以下任一条成立即关闭该路线 ——
  1. `tc1 ≥ 118 562 µs`（=131 736×0.90）**或** `tc7 ≥ 106 556 µs`（=118 395×0.90）⇒ 未达 ≥10%；
  2. 整批用时 `≥ 241 s`（与 Round 2/4/5 的 241~242 s 同量级）；
  3. 任一 case 的 pr 相对 safe128 改变（期望 `[1.0,.9336,0,1.0,.9801,0,1.0,.9453,0,1.0,.9804,0]`）；
  4. 放宽守护取 n=200 时整批 12/12 Fail 或 `≥331 s`。
- **confirms（假设成立）**：`tc1 ≤ 118 562 µs` 且 `tc7 ≤ 106 556 µs` 且 pr 逐位不变。
- **先验判读（本轮结论）**：可达上限 ≈4.3% ⇒ **falsifies 几乎必然触发**；即使真机执行也只是把「死路」钉死，
  建议 worker 排到最低优先级或跳过，不必为此消耗提交额度。

---

## 4. J4 可提交目录与判读表

目录（可直接被 `submit/worker.py` 取用，本实例**未提交**）：

```
work/W24-V610-rowdma/
├── code/                     # op_kernel/ + op_host/ —— 与 submit/code 同布局，可直接替换
├── check_build.sh            # 指向本目录 code/ 的语法编译脚本（rc=0 已验证）
├── JUDGE-TABLE.md            # 逐 case 判读表
└── MANIFEST.md               # 基底/变体来源、sha256、回滚方式
```

逐 case 判读表见 `work/W24-V610-rowdma/JUDGE-TABLE.md`（要点：pr 预期逐位不变；time 预期 tc1/tc7 −4%；
n=200/256 保持 95 µs 守护 return；falsifies 阈值同上）。
