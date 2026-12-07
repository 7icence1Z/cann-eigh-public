# W3 · eigh host 侧实现说明（TilingFunc + InferShape + InferDataType + OpDef）

写域：`work/host/**`（未越界）。交付 3 文件：

| 文件 | 说明 |
|---|---|
| `work/host/linalg_eigh_tiling.h` | 扩展后的 tiling 结构（契约 §3.1 逐字照抄 + ABI 静态自检） |
| `work/host/linalg_eigh.cpp` | host 侧完整实现（`TilingFunc` / `InferShape` / `InferDataType` 补实，`OpDef` 原样保留） |
| `work/host/README.md` | 本文件 |

**结论先行**：语法门 **RC=0**（官方骨架同命令实测同为 RC=0，见 §5）；tiling 算术经**真实代码**数值自证 **62/62 PASS**，并经**独立 Python oracle** 复核 **48/48 MATCH**；过程中发现 **4 项需上报的问题**（§8），其中 1 项与任务书「tiling_key 必须绕开」的前提**事实不符**。

---

## 1. `TilingFunc` 字段推导

### 1.1 `n` / `batch`：从 A 的 shape 推（不假设 ndim）

A 的语义是 `[*, n, n]`。实现按 `GetOriginShape().GetDimNum()` 分支（`ParseMatrixDesc`）：

```
dim_num < 2            -> 非法（无法解释为方阵堆叠），返回 GRAPH_FAILED
dim_num >= 2:
    n_row = dim[dim_num-2] ; n_col = dim[dim_num-1]
    n_row <= 0 或 n_row != n_col   -> 非法（必须方阵）
    n     = n_row                       # 倒数第 1、2 维
    batch = Π dim[i],  i ∈ [0, dim_num-2)   # 其余前导维乘积；无前导维时空积 = 1
```

即 **n 取自最后两维**，`batch` 是**前导维乘积**。三种形态均覆盖：

| A shape | ndim | n | batch | length=batch·n² |
|---|---|---|---|---|
| `[32, 32]` | 2 | 32 | 1 | 1024 |
| `[4, 32, 32]` | 3 | 32 | 4 | 4096 |
| `[2, 3, 8, 8]` | 4 | 8 | 6 | 384 |

`length` 严格按契约 §3.1 冻结语义 `= batch*n*n` 计算（**不是**直接抄 `GetShapeSize()`），并与 `GetShapeSize()` **交叉校验**：两者在 `[*,n,n]` 下必然相等，不等即说明解析有误 → `GRAPH_FAILED`。同时做 `uint32` 溢出检查（`length` 是 uint32 字段）。

### 1.2 其余字段

| 字段 | 取值 | 依据 |
|---|---|---|
| `uplo` | `attrs->GetStr(0)` 首字符；`'U'/'u'` → 1，其余（含 `nullptr`、非法串）→ 0 | 契约 §2：`'L'` 默认；`UPLO` 是**属性**不是 dtype，走**运行期分支**，不进 tiling_key（§3.2） |
| `ubMode` | `n <= UB_N_MAX(128)` → 0，否则 1 | 契约 §5.1 冻结 `UB_N_MAX = 128` |
| `ubRows` | `clamp( ceil8( ⌊15360/n⌋ ), 1, n )` | 契约 §5.2：`R·n·4 ≤ 60KB` → `R ≤ 15360/n`；按任务书向上取整到 8 的倍数 ⚠️**见 §8.3** |
| `aivCores` | `min(GetCoreNumAiv(), batch)`，平台查询为 0 时兜底 1 | 契约 §4 |
| `batchPerCore` | `ceil(batch / aivCores)` | 契约 §4 |
| `maxSweeps` | `100` | 契约 §3.1 |
| `tol` | `1e-6f` | 契约 §3.1 |
| `reserve[3]` | 显式清零 | 避免脏值随 tiling 结构下发 |
| `SetBlockDim` | `= aivCores`（返回值已校验） | 契约 §4：原型纯 AIV |
| tiling_key | `ASCENDC_TPL_SEL_PARAM(context, DT_A)`，`DT_A = (uint32_t)dtype_A` | 官方骨架原样保留（见 §6） |

> `ubRows` 对 `ubMode=0`（`n≤128`）**也照算**（任务书要求），只是 kernel 侧不使用。注意 `n ≤ 160` 时 `ceil8(15360/n) > n`，clamp 生效 → `ubRows = n`（整矩阵一屏装下，语义自洽）。

**一处刻意不改**：官方骨架查了 `GetCoreMemSize(UB, ub_size)`。已保留该调用但 `(void)ub_size` 不使用 —— `ubMode` 的判定是 **host/kernel 共享的 tiling 语义**，必须以常量 `UB_N_MAX=128` 冻结；若改用运行期 UB 容量，两侧可能判出不同模式而错位。

---

## 2. `workspace[0]` 公式（推导）

### ubMode = 0（UB 全驻，`n ≤ 128`）

`A_eff` 与 `Q` 全程驻 UB，**不需要 GM scratch** → 按契约 §3.4 取 `workspace[0] = 0`。

### ubMode = 1（GM 分块，`n > 128`）

每个核同时只处理 **1 个**矩阵（契约 §4：核内逐矩阵串行），该矩阵需要**两块 `n×n` float32 的 GM 常驻缓冲**：

| # | 缓冲 | 字节 | 为什么必须在 GM、且不能省 |
|---|---|---|---|
| a | `A_eff` 工作缓冲 | `n²·4` | 旋转要「就地」改它。**不能复用输入 A**：① A 是输入张量，语义不可写；② 契约 §2 未选中三角可能是垃圾值（实测注入 `1e30`），必须先物化出干净的对称 `A_eff` |
| b | `Q` 工作缓冲 | `n²·4` | 与 A 施加同一组 J（契约 §5.4），全程累乘；行条带流式处理时必须持久驻留 GM |

核间**无通信**（契约 §4），故按核切片，每核一份：

```
per_core = 2 · n² · 4   B
scratch  = aivCores · per_core
diag     = batch · 4    B
W = ubMode == 0 ? 0 : align512( scratch + diag )
```

> ### ★ 对任务书「归约用」建议的修正
> 任务书建议 `n*n*sizeof(float)*2` 作为「Q 的 GM 缓冲 **+ 归约用**」。核对契约后：**归约不需要 n² 量级的 GM 缓冲** —— 核内 `off_diag_norm²` 的归约在 UB 内完成；核间按 §4 不做归约；因此归约不产生任何 GM 缓冲需求。真正的第二块 `n²·4` 是 **`A_eff` 工作缓冲**（上表 a），理由比「归约」强得多（输入不可写 + 垃圾三角必须物化）。
> 唯一需要跨核/跨阶段可见的标量是「每矩阵实际 `sweeps` / 收敛标志」，只需 `batch·4 B`，作为**尾部诊断区**追加（W5 的 §9 `sweeps` 口径可用；W2 可完全忽略）。

**布局**（scratch 在 offset 0，向前兼容 W2「整块缓冲即 scratch」的假设）：

```
[0                          , aivCores·2n²·4 )   核 k  <- [k·2n²·4, (k+1)·2n²·4)
                                                    +0      : A_eff  n×n f32 row-major
                                                    +n²·4   : Q      n×n f32 row-major
[aivCores·2n²·4             , +(batch·4)     )   诊断区（uint32/矩阵，可忽略）
[ ...                        , align512 补齐 )   
```

代码另暴露 `CalcPerCoreScratchBytes()` / `CalcDiagOffsetBytes()` 供 W2 对齐口径。

### 实测值（`aivCores=48`, `batch=64`；契约 §9 全部 n 扫描点）

| n | ubMode | ubRows | aivCores | batchPerCore | perCore B | workspace[0] B |
|---|---|---|---|---|---|---|
| 1 | 0 | 1 | 48 | 2 | 0 | **0** |
| 2 | 0 | 2 | 48 | 2 | 0 | **0** |
| 8 | 0 | 8 | 48 | 2 | 0 | **0** |
| 32 | 0 | 32 | 48 | 2 | 0 | **0** |
| 64 | 0 | 64 | 48 | 2 | 0 | **0** |
| 96 | 0 | 96 | 48 | 2 | 0 | **0** |
| 100 | 0 | 100 | 48 | 2 | 0 | **0** |
| 128 | 0 | 120 | 48 | 2 | 0 | **0** |
| 129 | 1 | 120 | 48 | 2 | 133 128 | 6 390 784 |
| 192 | 1 | 80 | 48 | 2 | 294 912 | 14 156 288 |
| 256 | 1 | 64 | 48 | 2 | 524 288 | 25 166 336 |
| 512 | 1 | 32 | 48 | 2 | 2 097 152 | 100 663 808 |

边界 `batch=1` → `aivCores=1`、`batchPerCore=1`，`n=512` 时 `workspace = 2 097 664 B`（≈2 MB，退化为单矩阵 scratch）。

---

## 3. `InferShape`

```cpp
A [d0, d1, ..., d(k-2), d(k-1)]           // 要求 dim_num >= 2
  -> eigenvalues  [d0, ..., d(k-2),  n]   // 按最后两维替换：末维换成 n => ndim-1
  -> eigenvectors [d0, ..., d(k-2),  n, n] // 与 A 同形 => ndim
```

实现用 `SetDimNum(0)` + `AppendDim(...)` 逐维重建（**不用** `SetDimNum(k)` + `SetDim`：`Shape::SetDim` 里 `dim_num_ = (dim_num_ < idx) ? idx : dim_num_`，在 `SetDimNum(0)` 后写 `SetDim(0,…)` 不会把 `dim_num_` 抬到 1，是个易踩的坑；`AppendDim` 语义无歧义）。

`dim_num < 2` 直接 `GRAPH_FAILED`。`eigenvectors` 与 A 同形，即「按最后两维替换」后 `(n,n)` 不变，但**显式重建**而非依赖输出 shape 已被预填。

## 4. `InferDataType`

两个输出 dtype **均跟随输入 A**：`dtype_A = context->GetInputDataType(0)`，`SetOutputDataType(0/1, dtype_A)`，两次返回值都校验。注意 `TilingFunc` 里另有一道 dtype 白名单（仅 `DT_FLOAT` / `DT_BF16`，与 OpDef 声明一致），因为其余 dtype 没有对应的 `KernelLinalgEigh<DT_A>` 实例。

`OpDef` **官方原样保留**（Input `A` / Output `eigenvalues,eigenvectors` / Attr `UPLO` OPTIONAL String `"L"` / `SetInferShape`+`SetInferDataType` / `AddConfig("ascend910b")`），仅在其外层加了一个 `#ifndef LINALG_EIGH_HOST_NO_OPDEF`（默认不定义，正常编译行为与官方完全一致；仅 §7 数值自证 TU 会定义它以避开 `OP_ADD` 的静态注册对象）。

---

## 5. ★ 语法门自证（真跑，非转述）

### 5.1 任务书指定命令 —— 本实现

```bash
$ cd /home/wzh/go/cannjudge/eigh
$ source /home/wzh/go/ascend/cann/set_env.sh
$ A=/home/wzh/go/ascend/cann-9.0.0
$ g++ -fsyntax-only -std=c++17 \
    -I$A/x86_64-linux/include -I$A/include \
    -I$A/x86_64-linux/include/ascendc/host_api \
    work/host/linalg_eigh.cpp
RC=0
```

**无任何诊断输出，RC=0。**

### 5.2 同命令 —— 官方骨架（基线对照，确认门禁本身有效）

```bash
$ g++ -fsyntax-only -std=c++17 -I$A/x86_64-linux/include -I$A/include \
    -I$A/x86_64-linux/include/ascendc/host_api \
    official-template/op_host/linalg_eigh.cpp
RC=0
```

### 5.3 加固检查

```bash
$ g++ -fsyntax-only -std=c++17 -Wall -Wextra <同 3 条 -I> work/host/linalg_eigh.cpp
WARN_CHECK_RC=0          # 零警告
```

### 5.4 官方集成形态（`proto/`）—— 最强证据

把交付物按契约 §1 摆成官方布局后在 `/tmp` 下编译（**未触碰项目树**）：

```
/tmp/w3/proto/op_host/linalg_eigh.cpp              <- 本 W3 实现
/tmp/w3/proto/op_kernel/linalg_eigh_tiling.h       <- 本 W3 头文件
/tmp/w3/proto/op_kernel/tiling_key_linalg_eigh.h   <- official-template 原样
```

```bash
$ g++ -fsyntax-only -std=c++17 <同 3 条 -I> /tmp/w3/proto/op_host/linalg_eigh.cpp
INTEGRATED_RC=0
```

两份 `linalg_eigh_tiling.h` 逐字节一致（同 sha256）：

```
fa3601460239c47d66606a8e5fa781af570b17d5fc495a084a5ccc02367f80de  work/host/linalg_eigh_tiling.h
fa3601460239c47d66606a8e5fa781af570b17d5fc495a084a5ccc02367f80de  /tmp/w3/proto/op_kernel/linalg_eigh_tiling.h
```

**这证明集成形态下 `#include "../op_kernel/..."` 两条路径都真实生效**，而不是被 `__has_include` 悄悄回退了 —— 预处理器展开计数为证：

| 布局 | 探针 | 计数 | 含义 |
|---|---|---|---|
| 独立 `work/host/` | `LINALG_EIGH_HOST_HAS_TILING_KEY` | 0 | tiling_key 未引入（无 `../op_kernel/`）→ 回退同目录 tiling 头 |
| 集成 `proto/` | `FastEncodeTilingKeyDirect` | **2** | tiling_key 头**真实引入**，`ASCENDC_TPL_SEL_PARAM` 已展开 |

### 5.5 ★ 交叉兼容：本实现 × **指挥官已落地的 `proto/op_kernel/` 头**

W3 执行期间，指挥官/其他 worker 已在项目树里落了 `proto/` 骨架（含 `proto/op_kernel/linalg_eigh_tiling.h`）。因此追加了一项**真实集成验证**：拿**别人的** `proto/op_kernel` 头，编译**我的** `work/host/linalg_eigh.cpp`。

```bash
$ mkdir -p /tmp/w3/xcheck/op_kernel /tmp/w3/xcheck/op_host
$ cp proto/op_kernel/linalg_eigh_tiling.h     /tmp/w3/xcheck/op_kernel/
$ cp proto/op_kernel/tiling_key_linalg_eigh.h /tmp/w3/xcheck/op_kernel/
$ cp work/host/linalg_eigh.cpp                /tmp/w3/xcheck/op_host/
$ g++ -fsyntax-only -std=c++17 <同 3 条 -I> /tmp/w3/xcheck/op_host/linalg_eigh.cpp
CROSS_COMPAT_RC=0
$ g++ -E ... | grep -c FastEncodeTilingKeyDirect
2                     # 确认命中的是 ../op_kernel/ 分支，不是同目录回退
```

**字段清单逐字比对**（11 个字段，类型 + 名字 + 顺序全同 → ABI 兼容）：

| # | `proto/op_kernel` 版（指挥官） | `work/host` 版（W3） |
|---|---|---|
| 1 | `uint32_t length` | `uint32_t length` |
| 2 | `uint32_t n` | `uint32_t n` |
| 3 | `uint32_t batch` | `uint32_t batch` |
| 4 | `uint32_t uplo` | `uint32_t uplo` |
| 5 | `uint32_t aivCores` | `uint32_t aivCores` |
| 6 | `uint32_t batchPerCore` | `uint32_t batchPerCore` |
| 7 | `uint32_t maxSweeps` | `uint32_t maxSweeps` |
| 8 | `uint32_t ubMode` | `uint32_t ubMode` |
| 9 | `uint32_t ubRows` | `uint32_t ubRows` |
| 10 | `float tol` | `float tol` |
| 11 | `float reserve[3]` | `float reserve[3]` |

两侧 `sizeof` 均为 **52 B**，`proto/op_kernel/tiling_key_linalg_eigh.h` 与 `official-template/` 版 `diff` 一致。

> **结论**：`work/host/linalg_eigh.cpp` 无需任何改动即可直接接入现有的 `proto/` 布局 —— 集成方只需 `cp work/host/linalg_eigh.cpp proto/op_host/`（tiling 头 proto 侧已有且字段一致）。W3 的 `work/host/linalg_eigh_tiling.h` 仅作为独立写域下的等价副本保留。

---

## 6. tiling_key 的处理（★ 与任务书前提不符，实测澄清）

任务书说：`tiling_key_linalg_eigh.h` 的 `C_DT_FLOAT` 需 ASC 构建期生成，**语法门时用 `-D` 或桩头文件绕开**。

**实测结论：本机不需要绕开，也不需要桩头文件。** 查证如下：

1. `tiling_key_linalg_eigh.h` include 的是 `ascendc/host_api/tiling/template_argument.h`，该文件存在（`$A/x86_64-linux/include/ascendc/host_api/tiling/template_argument.h`，338 行）。
2. 该头按预处理分支三分：`#if defined(ASCENDC_TPL_PRE)`（ASC codegen，产出 `@@...@@` 占位符）/ `#elif defined(ASCENDC_TPL_KERNEL)` / `#else`（host）。**纯 g++ 落在 `#else` 分支**：`ASCENDC_TPL_ARGS_DECL` 展开为 `static TilingDeclareParams g_tilingDeclareParams{ ParamStruct{...} }`。
3. 该分支里的 `C_DT_FLOAT` / `C_DT_BF16` 由 **ge 头 `graph/c_types.h`** 提供真实枚举常量（`C_DT_FLOAT = 0, C_DT_FLOAT16 = 1, ...`），经 `register/op_def_registry.h` 链入。

独立探针（真跑，RC=0）：

```cpp
#include "register/op_def_registry.h"
#include "ascendc/host_api/tiling/template_argument.h"
int main(){ volatile int v = (int)C_DT_FLOAT; volatile int w = (int)C_DT_BF16; ... }
// g++ -fsyntax-only -std=c++17 <-I 同 3 条>  ->  PROBE_RC=0
```

这也解释了为何**官方骨架原样就能 RC=0** —— 它的 `TilingFunc` 里就有 `ASCENDC_TPL_SEL_PARAM(context, DT_A)`。

因此本实现的处理是：

- **不改官方文件**（`official-template/` 一字未动）；
- **不用 `-D`、不用桩头文件**；
- 用 `__has_include("../op_kernel/tiling_key_linalg_eigh.h")` 只为兼容 W3 独立写域（该目录下没有 `../op_kernel/`）。集成形态下 `ASCENDC_TPL_SEL_PARAM` 正常启用（§5.4 已证），此时若 `ASCENDC_TPL_PRE` 被 ASC 构建期定义，走的是 codegen 分支，与本文件无关。

> 保留的合理边界：若某环境的 `template_argument.h` 与 ge 头不再提供 `C_DT_*`（版本差异），最小绕法是 `-DC_DT_FLOAT=0 -DC_DT_BF16=27`，**不改任何交付文件**。本机未触发该分支。

---

## 7. 数值自证（真实代码，非重写）

`TilingFunc` 依赖 `gert::TilingContext` 运行期对象，本机无算子框架 → **无法真跑**；因此对**纯算术部分**做两层证明，两层都直接 include 真实实现文件（`linalg_eigh.cpp`），不重写算术。

**注意：`/tmp` 在本环境是「每次 bash 调用独立」的，所以下列脚本必须与编译、运行写在同一次调用里。**

### 7.1 直接 include 真实实现 + 手算期望表

```bash
cd /home/wzh/go/cannjudge/eigh
source /home/wzh/go/ascend/cann/set_env.sh; A=/home/wzh/go/ascend/cann-9.0.0
INC="-I$A/x86_64-linux/include -I$A/include -I$A/x86_64-linux/include/ascendc/host_api"
mkdir -p /tmp/w3 && cat > /tmp/w3/selftest.cpp <<'EOF'
#define LINALG_EIGH_HOST_NO_OPDEF 1          // 避开 OP_ADD 静态注册；不改交付文件
#include "linalg_eigh.cpp"
#include <cstdio>
using namespace linalg_eigh_host_detail;
static int fail = 0;
static void chk(const char*w,unsigned long long g,unsigned long long e){
    if(g!=e)++fail; printf("  %-40s got=%-12llu exp=%-12llu %s\n",w,g,e,g==e?"OK":"**MISMATCH**"); }
static gert::Shape Mk(std::initializer_list<int64_t> d){ gert::Shape s; s.SetDimNum(0);
    for(int64_t v:d) s.AppendDim(v); return s; }
int main(){
    printf("sizeof(LinalgEighTilingData) = %zu B (契约 §3.1 期望 52)\n",sizeof(LinalgEighTilingData));
    // [A] shape 解析，含 ndim=2/3/4 与非方阵/1维/0维非法
    struct C{std::initializer_list<int64_t> d;int v;unsigned n,b;const char*nm;} cs[]={
      {{32,32},1,32,1,"[32,32]"},{{4,32,32},1,32,4,"[4,32,32]"},{{2,3,8,8},1,8,6,"[2,3,8,8]"},
      {{1,1},1,1,1,"[1,1]"},{{7,7},1,7,1,"[7,7]"},{{3,4},0,0,0,"[3,4] 非方阵"},
      {{8},0,0,0,"[8] ndim1"},{{},0,0,0,"[] ndim0"}};
    for(auto&c:cs){ gert::Shape s=Mk(c.d); MatrixDesc d=ParseMatrixDesc(s); char b[96];
      snprintf(b,96,"%-16s valid",c.nm); chk(b,d.valid?1:0,c.v);
      if(c.v){ snprintf(b,96,"%-16s n",c.nm);     chk(b,d.n,c.n);
               snprintf(b,96,"%-16s batch",c.nm); chk(b,d.batch,c.b); } }
    // [B] §9 n 扫描点手算表（ubRows = clamp(ceil8(15360/n),1,n)）
    struct R{unsigned n,m,r;} rs[]={{1,0,1},{2,0,2},{8,0,8},{32,0,32},{64,0,64},{96,0,96},
      {100,0,100},{128,0,120},{129,1,120},{192,1,80},{256,1,64},{512,1,32}};
    for(auto&r:rs){ char b[96];
      snprintf(b,96,"n=%-4u ubMode",r.n); chk(b,CalcUbMode(r.n),r.m);
      snprintf(b,96,"n=%-4u ubRows",r.n); chk(b,CalcUbRows(r.n),r.r); }
    // [C] 分核
    chk("aivCores(48,64)",CalcAivCores(48,64),48);
    chk("batchPerCore(64,48)",CalcBatchPerCore(64,CalcAivCores(48,64)),2);
    chk("aivCores(48,8)",CalcAivCores(48,8),8);
    chk("aivCores(48,1)",CalcAivCores(48,1),1);
    chk("aivCores(0,64) 兜底",CalcAivCores(0,64),1);
    chk("batchPerCore(7,3) ceil",CalcBatchPerCore(7,3),3);
    // [D] workspace
    for(auto&r:rs){ unsigned c=CalcAivCores(48,64); unsigned long long raw=r.m?0ull:0ull;
      raw = r.m ? (unsigned long long)c*2ull*r.n*r.n*4ull+64ull*4ull : 0ull;
      unsigned long long e = raw?((raw+511)/512)*512:0; char b[96];
      snprintf(b,96,"n=%-4u ws(mode=%u)",r.n,r.m); chk(b,CalcWorkspaceBytes(r.n,64,c,r.m),e); }
    // [E] 常量
    chk("UB_N_MAX",UB_N_MAX,128); chk("DEFAULT_MAX_SWEEPS",DEFAULT_MAX_SWEEPS,100);
    chk("UB_ROWS_BYTE_BUDGET",UB_ROWS_BYTE_BUDGET,61440);
    chk("budget/4==15360",UB_ROWS_BYTE_BUDGET/4,15360);
    printf("\n==== %s (failures=%d) ====\n",fail?"FAILED":"ALL PASS",fail); return fail?1:0; }
EOF
g++ -std=c++17 -Wall $INC -I work/host -ffunction-sections -fdata-sections \
    -Wl,--gc-sections /tmp/w3/selftest.cpp -o /tmp/w3/selftest 2>/dev/null
/tmp/w3/selftest; echo "SELFTEST_RC=$?"
```

实测结果：`sizeof = 52 B`，**62 项检查 ALL PASS（failures=0），`SELFTEST_RC=0`**。

> `-ffunction-sections -Wl,--gc-sections` 的作用：自证 TU 不调用 `TilingFunc`，用它丢弃该未引用函数，避免链接 `platform_ascendc::PlatformAscendC::GetCoreNumAiv` 等**只存在于 CANN 动态库**的符号。属于**测试侧**编译选项，**交付文件未因此改动一行**。

### 7.2 独立 Python oracle 复核（防「自己编期望值」）

上表 `[B]`/`[C]`/`[E]` 的期望值是手算的；`[D]` 的期望值是同式推导（存在同义反复风险）。故再用一份**只照契约 §4/§5.1/§5.2 文字重写**、完全不读 C++ 代码的 Python oracle 复核。C++ 侧以 CSV 导出 4 组 batch × 12 个 n = **48 组**：

```bash
# (接上) 生成 CSV
cat > /tmp/w3/dump.cpp <<'EOF'
#define LINALG_EIGH_HOST_NO_OPDEF 1
#include "linalg_eigh.cpp"
#include <cstdio>
using namespace linalg_eigh_host_detail;
int main(){ const unsigned N[]={1,2,8,32,64,96,100,128,129,192,256,512};
  for(unsigned b:{1u,7u,8u,64u}) for(unsigned n:N){ unsigned c=CalcAivCores(48,b),m=CalcUbMode(n);
    printf("%u,%u,%u,%u,%u,%u,%llu\n",n,b,c,m,CalcUbRows(n),CalcBatchPerCore(b,c),
           (unsigned long long)CalcWorkspaceBytes(n,b,c,m)); } return 0; }
EOF
g++ -std=c++17 $INC -I work/host -ffunction-sections -fdata-sections \
    -Wl,--gc-sections /tmp/w3/dump.cpp -o /tmp/w3/dump 2>/dev/null && /tmp/w3/dump > /tmp/w3/cpp.csv

/home/wzh/go/cannjudge/pyvenv/bin/python - <<'PY'
import csv,sys
f=lambda x:((x+511)//512)*512
def oracle(n,b,ci=48):
    m = 0 if n<=128 else 1
    r = 15360//n or 1
    r = ((r+7)//8)*8                 # 任务书冻结规则
    r = max(1,min(r,n))              # clamp [1,n]
    a = min(ci,b)                    # aivCores=min(GetCoreNumAiv(),batch)
    return m, r, -(-b//a), (0 if m==0 else f(a*2*n*n*4 + b*4))
bad=tot=0
for row in csv.reader(open('/tmp/w3/cpp.csv')):
    n,b,c,m,ur,bpc,ws=map(int,row); tot+=1
    if (m,ur,bpc,ws)!=oracle(n,b): bad+=1; print("  MISMATCH",n,b,row)
    assert c==min(48,b) and 1<=c<=b and 1<=ur<=n
print(f"  {tot} 组 -> MISMATCH={bad}"); print("  ORACLE_RESULT =","ALL MATCH" if not bad else "FAILED")
sys.exit(1 if bad else 0)
PY
echo "ORACLE_RC=$?"
```

实测结果：**`48 组 -> MISMATCH=0`，`ORACLE_RESULT = ALL MATCH`，`ORACLE_RC=0`**。

---

## 8. 未解问题 / 需上报

> **阅读顺序建议**：先看 **§8.6**（`workspace` 公式二选一，**阻塞集成，需指挥官裁定**），再看 §8.2 / §8.3（契约级缺陷），最后 §8.1 / §8.4 / §8.5。

### 8.1 【中】`TilingFunc` 本体仍未在运行期验证（但集成面已排除风险）

本机无算子框架（无 cmake、无法构造 `gert::TilingContext`），`TilingFunc` **只过了语法门**。仍未被执行验证的路径：

`GetPlatformInfo()` / `GetCoreNumAiv()` 真实取值、`GetTilingData<T>()` 的容量检查（需 tiling buffer 容量 ≥52 B，由 ASC 构建期决定）、`GetWorkspaceSizes(1)`、`SetBlockDim(aivCores)` 合法域、`ASCENDC_TPL_SEL_PARAM` 生成的 tiling key 与 kernel 模板实例是否对得上。

**已排除的部分**：§5.5 证明本文件能直接编入既有 `proto/` 布局（`../op_kernel/` 两条 include 均命中、`tiling_key` 正常展开、字段清单与 `proto` 版一致），因此**集成面风险已收敛到「运行期取值」这一层**。

**建议**：W4（CPU 仿真 harness）跑通后，用真实 `TilingContext` 打一遍 §9 全部 n 点，回填本表。

### 8.2 【中·契约缺陷】`reserve[3]` 达不到注释声称的「8 字节对齐」

契约 §3.1 冻结的字段清单实际是 `10 × 4B + reserve[3] × 4B = 52 B`，`sizeof = 52`（已实测），**对齐只有 4 字节**，不是注释写的 8 字节。若要真正 8 字节对齐需 `reserve[4]`（→56B）或 `reserve[2]`（→48B）。

**W3 按「逐字照抄」未自行修改**，仅在头文件加了 `static_assert(sizeof(...) == 52)` 把差异钉死成编译期可见。**请指挥官裁定**是否需要改（这是 host/kernel 共享 ABI，必须两侧同步改，且 W1/W2 受影响）。影响：若将来在结构里追加 `double` / `uint64_t` 字段会错位。

### 8.3 【中·规则冲突】`ubRows` 向上取整到 8 的倍数会**突破契约 §5.2 的 60KB 预算**

任务书冻结规则 `ceil8(⌊15360/n⌋)` 与契约 §5.2「`R·n·4 ≤ 60KB`」在 `n>128` 区间**冲突**。全区间量化（`n = 129..512`）：

| 规则 | 越界 n 数 | 双缓冲峰值 | 最坏点 |
|---|---|---|---|
| **`ceil8`（现行，任务书规则）** | **330 / 384** | **145.3 KB** | `n=465`: `R=40` → 74 400 B，**超 12 960 B（+21.09%）** |
| `floor8`（备选，保证预算） | 0 / 384 | 120.0 KB | — |

样例：`n=129 → R=120 (61 920 B, +0.8%)`、`n=256 → R=64 (65 536 B, +6.7%)`、`n=512 → R=32 (65 536 B, +6.7%)`。

**判定依据**：契约 §5.2 原文写的是 `R ≈ 15360/n`（**近似**），且硬上限是 §5.1 的 UB=184 KB；双缓冲峰值 145.3 KB **仍 < 184 KB**，故功能上可行，只是 §5.2 那句不等式不再严格成立、余量从设计的 64 KB 收窄到 38.7 KB。**W3 按任务书冻结规则实现（ceil8），未擅自改成 floor8**，在此上报：若 W2 的 UB 驻留预算按「严格 ≤60KB」编排，需改用 `floor8` —— 那是一行改动（`UB_ROWS_ROUNDING` 取整方向），请指挥官裁定后统一。

### 8.4 【低】日志不可用，已降级为空操作

官方 tiling 框架的 `OP_LOGE` 来自 `error_util.h`，该头**不在**语法门的三条 `-I` 路径内（实测 `find $A -name error_util.h` **无结果**；`aclnn/opdev/op_log.h` 里的 `OP_LOGE` 绑定 aclnn `OpDev` 类，签名不兼容）。为不破坏「与官方骨架同一命令 RC=0」的门禁，默认把 `LINALG_EIGH_HOST_LOGE` 编译为空操作，只保留 `GRAPH_FAILED` 这一条真实信号。

**接入方式**：生产构建若引入 `error_util.h`，只需在编译期提供同名宏即可接管全部错误点，**不必改交付文件**：
`-DLINALG_EIGH_HOST_LOGE\(n,...\)=OP_LOGE\(n,__VA_ARGS__\)`（或直接把 `#define` 改指 `OP_LOGE`）。

### 8.5 【低·待裁定】契约外的若干判定

以下为 W3 自行定义的边界行为，契约未规定，**请指挥官确认是否需要放宽**：

1. `dim_num < 2`（含 0 维标量 / 1 维）→ `GRAPH_FAILED`（契约说 A 是 `[*,n,n]`，未定义退化形态）。
2. 非方阵、含非正维 → `GRAPH_FAILED`。
3. `length = batch·n·n > 2³²−1` → `GRAPH_FAILED`（`length` 是 uint32 字段）。契约界内（`batch≤64, n≤512` → 最大 16 777 216）永不触发。
4. `GetShapeSize() != batch·n·n` → `GRAPH_FAILED`（交叉校验；契约界内必然相等）。
5. `UPLO` 取值非 `L/U`（含 `nullptr`）→ **静默退回默认 `'L'`**，不报错 —— 与 OpDef 默认值语义一致；若希望严格拒绝请明示。
6. `n > 512`（超出契约 §2 上界）**不拒绝**，按公式继续（`ubMode=1`）；`ubRows` 有 `r==0 → 1` 兜底下溢保护。

### 8.6 【★ 需指挥官裁定·最高优先】`proto/op_host/` 已有一份实现，与 W3 版存在**互斥差异**

W3 执行期间项目树里已出现 `proto/op_host/linalg_eigh.cpp`（159 行，非 W3 所写），是一份**独立完成的完整实现**。两者设计同源（同一套契约推导），但**有一处硬冲突**：

| # | 项 | `proto/` 版 | W3 版（`work/host/`） | 冲突级别 |
|---|---|---|---|---|
| **D1** | **`workspace[0]`（ubMode=1）** | `batch·n²·4`，32B 对齐 | `align512(aivCores·2n²·4 + batch·4)` | **★ 互斥** |
| D2 | `ubRows`（ubMode=0） | 留 `1` | `clamp(ceil8(15360/n),1,n)`（≤128 时通常 = n） | 字段值不一致 |
| D3 | `n` 推断（`dn==1`） | 宽松：`n = dim[0]` | 严格：`GRAPH_FAILED` | 行为差异 |
| D4 | `n==0` / `batch==0` | clamp 到 1 | `GRAPH_FAILED` | 行为差异 |
| D5 | `length` | 直接 `GetShapeSize()` | `batch·n*n` + 与 `GetShapeSize()` 交叉校验 | 界内等价，W3 多一道校验 |
| D6 | `InferShape` | `*wShape = *inShape; SetDimNum(dn-1)` | `SetDimNum(0)` + `AppendDim` 逐维重建 | **等价**（`[*,n,n]` 下末维 = n） |
| D7 | dtype 白名单 | 无 | 仅 `FLOAT`/`BF16` | W3 更严 |
| D8 | 返回值校验 | `SetBlockDim`/`SetOutputDataType` 未校验 | 均校验 | W3 更严 |
| D9 | `#include` 策略 | 硬编码 `../op_kernel/` | `__has_include` 双布局 | — |

**D1 是硬冲突，必须二选一**（kernel 侧只能对齐其中一个）：

| n=512, batch=64 | proto 版 | W3 版 |
|---|---|---|
| 公式 | `batch·n²·4` | `aivCores·2n²·4 + batch·4` |
| 语义 | **每 batch 一份 Q** 的 GM 暂存 | **每核一份 `A_eff` + 一份 `Q`** |
| 实测值 | 67 108 864 B（≈64 MB） | 100 663 808 B（≈96 MB） |

两者的差别不只是大小，而是**语义**：proto 版只给 Q 留了 GM，隐含「`A_eff` 就地旋转在**输入 A** 上」；W3 版为 `A_eff` 也留了 GM，理由是**输入张量语义上不可写**、且契约 §2 的未选中三角是垃圾值（1e30）必须先物化。**这取决于 W2 kernel 的实际设计**，W3 无权单方面决定。

> **建议**：请指挥官以 W2 的 kernel 实现为准，把 `workspace` 公式**单点冻结**，然后 W3 版本按该公式改一行即可（`CalcWorkspaceBytes()` 是唯一入口，其余不受影响）。**在冻结前不要让两份实现同时进入 `proto/`。**
>
> **D2 也需统一**：`ubRows` 在 `ubMode=0` 时的取值，两份实现不同。契约 §3.1 只写「ubMode=1 时有效」，属 don't-care；但若 W2 kernel 有未加保护地读 `ubRows` 的代码，就会产生不一致行为。建议统一为「恒按公式计算」或「恒置 0/1」，并写进契约。

### 8.7 未做的事（超出 W3 写域，明确声明）

- 未改 `official-template/` 任何文件；
- 未产出 W1/W2 的 kernel、W4 的 harness、W5 的性能表；
- 未把扩展后的 tiling 头落到 `proto/op_kernel/`（集成由指挥官执行）；§5.4 的 `/tmp/w3/proto/` 只是**验证用临时布局**，已随 bash 调用结束而消失，项目树未被污染；
- 未做 `is_vast`/脏值 tiling 的容错（W6 用例扩展范围内）。
