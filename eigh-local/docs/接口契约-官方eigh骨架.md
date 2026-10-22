# eigh 官方骨架接口契约（权威，2026-10-10 从官方 zip 实解）

来源：`LinalgEigh_problem_2138_template.zip`（用户从网页「下载空工程」取得）
落盘：`ref/official_eigh/code/`（原始）、`submit/code/`（可提交工作副本）

## 一、★ 算子接口（op_host/linalg_eigh.cpp，`ops::OpDef`）

```cpp
this->Input("A")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT, ge::DT_BF16})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND});
this->Output("eigenvalues")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT, ge::DT_BF16})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND});
this->Output("eigenvectors")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT, ge::DT_BF16})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND});
this->Attr("UPLO").AttrType(OPTIONAL).String("L");   // ★ 默认 "L"
this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
OP_ADD(LinalgEigh);
```

**要点**：
- 输入**只有 A**；输出**两个独立 tensor**：`eigenvalues`、`eigenvectors`
- **dtype 支持 float32 和 bf16**（tiling key 二选一）
- **`Attr("UPLO")` OPTIONAL，默认 `"L"`** ← 证实 UPLO 语义存在
- 目标平台 `ascend910b`

## 二、★ kernel 签名（op_kernel/linalg_eigh.cpp）

```cpp
template <typename DT_A>
__global__ __aicore__ void linalg_eigh(
    GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, tiling_data.length);
    op.Process();
}
```
- 待填：`KernelLinalgEigh<DT_A>::Init(...)` 与 `::Process()`

## 三、★ tiling 结构（op_kernel/linalg_eigh_tiling.h）

```cpp
struct LinalgEighTilingData {
    uint32_t length;      // = tensor_A->GetShapeSize() = 元素总数
};
```
- `tiling->length = length_A`（host 侧填）
- 推断：`length = n*n`（n×n 矩阵）→ `n = (uint32_t)sqrt(length)`
- **可扩展**：若要传 n / 分块参数，改这个结构体 + host 侧同步

## 四、tiling key（op_kernel/tiling_key_linalg_eigh.h）

```cpp
ASCENDC_TPL_ARGS_DECL(LinalgEigh,
    ASCENDC_TPL_DATATYPE_DECL(DT_A, C_DT_FLOAT, C_DT_BF16));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DATATYPE_SEL(DT_A, C_DT_FLOAT, C_DT_BF16)));
```
- host 侧对应 `ASCENDC_TPL_SEL_PARAM(context, DT_A)`

## 五、host TilingFunc 可操作项（op_host/linalg_eigh.cpp）

已提供脚手架：
```cpp
auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
int32_t num_cores_aiv = platform.GetCoreNumAiv();
uint64_t ub_size; platform.GetCoreMemSize(CoreMemType::UB, ub_size);
const gert::Tensor *tensor_A = context->GetRequiredInputTensor(0);
ge::DataType dtype_A = tensor_A->GetDataType();
uint32_t length_A = tensor_A->GetShapeSize();
const gert::RuntimeAttrs *attrs = context->GetAttrs();
const char *attr_UPLO = attrs->GetStr(0);          // ★ UPLO 可取到
uint32_t DT_A = static_cast<uint32_t>(dtype_A);
ASCENDC_TPL_SEL_PARAM(context, DT_A);
LinalgEighTilingData *tiling = context->GetTilingData<LinalgEighTilingData>();
tiling->length = length_A;                          // ← 可扩展
context->SetBlockDim(num_cores_aiv);
size_t *currentWorkspace = context->GetWorkspaceSizes(1);
currentWorkspace[0] = 0;                            // ← 若 kernel 需 workspace 要改
```

**待填**：
1. `tiling->length` → 可扩为 `n`、`block_size`、`UPLO` 编码等
2. `currentWorkspace[0]` → Jacobi 若要暂存 A 的副本 / Q，需要 workspace
3. `SetBlockDim` → 按算法并行度决定

## 六、与已知信息的对照

| 项 | 结论 |
|---|---|
| dsh 报告"单 kernel.asc / npu_kernel_dev" | ❌ **对本题不成立**，实际是 CMake 7 文件工程 |
| CPU 域已验证算法 | `src/` 的 Jacobi + MGS（orth≈1e-14），需移植到 Ascend C |
| 精度风险 | **低**（榜单 precision_ratio 双峰，0.99+ 与 0.08- 两簇，几乎无擦边） |
| 性能目标 | 单 case ≤ tbest（2.26/2.68/10.42/2.42/13.62/1.77/5.75/8.19/28.63 s） |

## 七、待办

1. host：填 tiling（n / block dim / workspace）
2. kernel：把 Jacobi + MGS 移植为 Ascend C（UB tiling + Vector 旋转）
3. 本地 CPU 域先跑通（`tikicpulib` / `tests/`），再上真机
4. 网页「提交代码」提交（CLI 不可用）
