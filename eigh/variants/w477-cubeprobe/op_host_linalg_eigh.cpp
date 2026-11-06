
// ===== [w477 CUBE PROBE] begin: 开关（必须与 op_kernel/linalg_eigh.cpp 中的取值一致）=====
#define kCubeProbe 1
// ===== [w477 CUBE PROBE] end =====

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#if kCubeProbe
// [w477] host 侧：TCubeTiling 与 matmul 官方 tiling 求解器
#if __has_include("tiling/tiling_api.h")
#include "tiling/tiling_api.h"
#elif __has_include("tiling_api.h")
#include "tiling_api.h"
#endif
#include <cstring>
#endif

#include "../op_kernel/linalg_eigh_tiling.h"
#include "../op_kernel/tiling_key_linalg_eigh.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {

        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        uint64_t ub_size;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);

        const gert::Tensor *tensor_A = context->GetRequiredInputTensor(0);
        ge::DataType dtype_A = tensor_A->GetDataType();
        uint32_t length_A = tensor_A->GetShapeSize();

        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const char *attr_UPLO = attrs ? attrs->GetStr(0) : nullptr;
        uint32_t uplo = (attr_UPLO && attr_UPLO[0] == 'U') ? 1u : 0u;

        uint32_t DT_A = static_cast<uint32_t>(dtype_A);
        ASCENDC_TPL_SEL_PARAM(context, DT_A);

        LinalgEighTilingData *tiling = context->GetTilingData<LinalgEighTilingData>();
        tiling->length = length_A;
        tiling->uplo   = uplo;
        tiling->maxSweeps = 400;
        tiling->tol       = 1e-7f;
        tiling->reorthEps = 1e-4f;

        {
            auto shape = context->GetInputShape(0)->GetStorageShape();
            int64_t dimNum = shape.GetDimNum();
            uint32_t n = 0, batch = 1;
            if (dimNum >= 2) {
                n = static_cast<uint32_t>(shape.GetDim(dimNum - 1));
                for (int64_t i = 0; i < dimNum - 2; ++i) batch *= static_cast<uint32_t>(shape.GetDim(i));
            }
            tiling->n     = n;
            tiling->batch = batch;
            tiling->strideN = n;
        }
        tiling->numBlocks = static_cast<uint32_t>(num_cores_aiv);

#if kCubeProbe
        // [w477] cube 探针 tiling：64x64x64 / f32 / GM+ND / A、B 不转置 / 无 bias / 单核。
        //   用 9.0 的官方重载 GetTiling(AscendC::tiling::TCubeTiling&) 直接落到 tiling->cubeTiling，
        //   绝不手写字段。失败则清零：kernel 侧看到 usedCoreNum == 0 就走保守路径。
        {
            auto &ct = tiling->cubeTiling;
            std::memset(&ct, 0, sizeof(ct));
            const int32_t orgN = (tiling->n > 0) ? static_cast<int32_t>(tiling->n) : 0;
            matmul_tiling::MatmulApiTiling mmTiling(platform);
            mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT, false);
            mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT, false);
            mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
            mmTiling.SetBias(false);
            mmTiling.SetMadType(matmul_tiling::MatrixMadType::NORMAL);
            mmTiling.SetShape(64, 64, 64);
            mmTiling.SetOrgShape(64, 64, orgN, orgN);   // A/B 行 stride = 输入矩阵的 n（与 kernel 侧一致）
            mmTiling.SetBufferSpace(-1, -1, -1);
            bool ok = (mmTiling.GetTiling(ct) != -1);
            if (ok) {
                // 与参考实现同款收尾：本次只做单核 64x64x64，把切分直接钉死
                ct.singleCoreM = 64;
                ct.singleCoreN = 64;
                ct.singleCoreK = 64;
                ok = (ct.usedCoreNum >= 1) && (ct.baseM > 0) && (ct.baseN > 0);
            }
            if (!ok) {
                std::memset(&ct, 0, sizeof(ct));   // kernel 侧看到 usedCoreNum == 0 就走保守路径
            }
        }
#endif

#if kCubeProbe
        // [w477] MIX_AIC_1_2：blockDim 按 AI Core（AIC）数下发，AIV 的实际块数仍是
        //   num_cores_aiv（= tiling->numBlocks），kernel 里 GetBlockIdx() 的语义与 w474 一致。
        const int32_t blockDim = (num_cores_aiv >= 2) ? (num_cores_aiv / 2) : num_cores_aiv;
#else
        const int32_t blockDim = num_cores_aiv;
#endif
        context->SetBlockDim(blockDim);
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        {
            const bool needGmWs = (tiling->n > 50 && tiling->n <= 256);
            const size_t batchSize = (tiling->batch > 0) ? static_cast<size_t>(tiling->batch) : 1u;
            const size_t numSlices = batchSize < static_cast<size_t>(num_cores_aiv) ? batchSize : static_cast<size_t>(num_cores_aiv);
            const size_t perSlice = static_cast<size_t>(EighGmSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
            // GM 路径要写 workspace：真机要求申请量足够大（见 tiling 头 EIGH_WS_PAD_BYTES 的说明）
            if (needGmWs) {
                tiling->wsPadBytes = static_cast<uint32_t>(EIGH_WS_PAD_BYTES);
                currentWorkspace[0] = 2 * static_cast<size_t>(EIGH_WS_PAD_BYTES) + numSlices * perSlice;
#if kCubeProbe
                // [w477] matmul 库要求的系统 workspace，追加在用户区之后（kernel 不使用该段）
                currentWorkspace[0] += static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
#endif
            } else {
                tiling->wsPadBytes = 0;
                currentWorkspace[0] = 0;
            }
        }
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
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
