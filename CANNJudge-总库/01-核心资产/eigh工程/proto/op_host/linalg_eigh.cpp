// Host侧Tiling实现
//
// 在官方骨架上补实三处（官方原为示例/空实现）：
//   ① TilingFunc  —— 推出 n/batch/uplo/ubMode/ubRows/分核参数，写 tiling + SetBlockDim + workspace
//   ② InferShape  —— A[*,n,n] → eigenvalues[*,n], eigenvectors[*,n,n]
//   ③ InferDataType —— 两个输出 dtype 跟随输入
// OpDef 保持官方原样。依据：docs/架构契约-官方原型.md §3.4 / §4
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/linalg_eigh_tiling.h"
#include "../op_kernel/tiling_key_linalg_eigh.h"

namespace {
// 与 kernel 侧 eigh_detail::UB_N_MAX 保持一致（契约 §5.1）
constexpr uint32_t kUbNMax = 128u;
// 分块模式行条带预算：R*n*4 <= 60KB（184KB 可用 UB 中留给 A/Q 各一份条带）
constexpr uint32_t kUbRowsBudget = 15360u;
}  // namespace

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        uint64_t ub_size = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);

        // ---- 输入张量 ----
        const gert::Tensor *tensor_A = context->GetRequiredInputTensor(0);
        if (tensor_A == nullptr) return ge::GRAPH_FAILED;
        ge::DataType dtype_A = tensor_A->GetDataType();
        uint32_t length_A = tensor_A->GetShapeSize();

        // ---- ★ 推 n 与 batch：A 是 [*, n, n]，最后两维是 n，其余维乘积是 batch ----
        const gert::Shape &shapeA = tensor_A->GetOriginShape();
        const size_t dn = shapeA.GetDimNum();
        uint32_t n = 1u, batch = 1u;
        if (dn >= 2u) {
            n = static_cast<uint32_t>(shapeA.GetDim(dn - 1));
            for (size_t i = 0; i + 2u < dn; ++i)
                batch *= static_cast<uint32_t>(shapeA.GetDim(i));
        } else if (dn == 1u) {
            n = static_cast<uint32_t>(shapeA.GetDim(0));
        }
        if (n == 0u) n = 1u;
        if (batch == 0u) batch = 1u;

        // ---- 属性 UPLO（OPTIONAL，默认 "L"）----
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const char *attr_UPLO = (attrs != nullptr) ? attrs->GetStr(0) : nullptr;
        uint32_t uplo = (attr_UPLO != nullptr && attr_UPLO[0] == 'U') ? 1u : 0u;

        // ---- UB 模式与分块参数 ----
        uint32_t ubMode = (n <= kUbNMax) ? 0u : 1u;
        uint32_t ubRows = 1u;
        if (ubMode == 1u) {
            uint32_t r = kUbRowsBudget / n;
            if (r == 0u) r = 1u;
            r = ((r + 7u) / 8u) * 8u;      // 8 元素对齐
            if (r > n) r = n;
            ubRows = r;
        }

        // ---- 分核：维度 = batch，核间无通信（契约 §4）----
        uint32_t hwCores = (num_cores_aiv > 0) ? static_cast<uint32_t>(num_cores_aiv) : 1u;
        uint32_t cores = (batch < hwCores) ? batch : hwCores;
        if (cores == 0u) cores = 1u;
        const uint32_t batchPerCore = (batch + cores - 1u) / cores;

        // ---- tiling key（按输入 dtype 区分模板实例）----
        uint32_t DT_A = static_cast<uint32_t>(dtype_A);
        ASCENDC_TPL_SEL_PARAM(context, DT_A);

        // ---- 填充 tiling ----
        LinalgEighTilingData *tiling = context->GetTilingData<LinalgEighTilingData>();
        if (tiling == nullptr) return ge::GRAPH_FAILED;
        tiling->length       = length_A;                 // [官方字段] 语义不变
        tiling->n            = n;
        tiling->batch        = batch;
        tiling->uplo         = uplo;
        tiling->aivCores     = cores;
        tiling->batchPerCore = batchPerCore;
        tiling->maxSweeps    = 100u;
        tiling->ubMode       = ubMode;
        tiling->ubRows       = ubRows;
        tiling->tol          = 1e-6f;

        context->SetBlockDim(cores);

        // ---- workspace ----
        // ubMode=0：kernel 全程在 UB 内完成，无需 workspace。
        // ubMode=1：分块路径需要 Q 的 GM 侧暂存（batch*n*n*float），32B 对齐。
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        if (currentWorkspace != nullptr) {
            size_t ws = 0u;
            if (ubMode == 1u) {
                // A_eff scratch + Q 各 batch*n*n 个 float32（与 kernel ProcessOneGm 的布局同口径）
                ws = 2u * static_cast<size_t>(batch) * static_cast<size_t>(n) *
                     static_cast<size_t>(n) * sizeof(float);
                ws = (ws + 31u) / 32u * 32u;
            }
            currentWorkspace[0] = ws;
        }
        (void)ub_size;   // 预留：后续按实测 UB 容量自适应分块
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    // A[*, n, n] → eigenvalues[*, n]、eigenvectors[*, n, n]
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::Shape *inShape = context->GetInputShape(0);
        gert::Shape *wShape = context->GetOutputShape(0);
        gert::Shape *vShape = context->GetOutputShape(1);
        if (inShape == nullptr || wShape == nullptr || vShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const size_t dn = inShape->GetDimNum();
        *vShape = *inShape;                    // eigenvectors 与 A 同形 [*, n, n]
        *wShape = *inShape;                    // eigenvalues 少最后一维 → [*, n]
        if (dn >= 1u) {
            wShape->SetDimNum(dn - 1u);
        }
        return ge::GRAPH_SUCCESS;
    }

    // 两个输出 dtype 跟随输入（题面 float32；原型另声明 BF16 以兼容模板）
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        const ge::DataType dt = context->GetInputDataType(0);
        context->SetOutputDataType(0, dt);
        context->SetOutputDataType(1, dt);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class LinalgEigh : public OpDef {
    public:
        explicit LinalgEigh(const char *name) : OpDef(name) {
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
            this->Attr("UPLO").AttrType(OPTIONAL).String("L");
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(LinalgEigh);
}  // namespace ops
