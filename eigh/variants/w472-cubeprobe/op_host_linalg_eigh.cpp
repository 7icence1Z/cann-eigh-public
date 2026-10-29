
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
// ===== [w472 CUBE PROBE] begin (host header) =====
#ifndef kCubeProbe
#define kCubeProbe 1
#endif
#if kCubeProbe
#include <cstring>
#if defined(__has_include)
#  if __has_include("tiling/tiling_api.h")
#    include "tiling/tiling_api.h"
#  else
#    include "tiling/tiling_type.h"
#  endif
#else
#  include "tiling/tiling_api.h"
#endif
#endif
// ===== [w472 CUBE PROBE] end (host header) =====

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
        // [w472] 探针：单核 AIC + 手填 64x64x64 f32 TCubeTiling。
        // 不用 MultiCoreMatmulTiling，避免给 op_host 增加 tiling 库链接依赖。
        // 注意：CANN 9.0 里 `optiling::TCubeTiling` 是**另一个**类（私有 M_/get_M() 的
        // tiling-data 类），在 namespace optiling 内裸写 TCubeTiling 会命中它；
        // 必须显式写 POD 全名 AscendC::tiling::TCubeTiling（= tiling 结构体字段的真实类型）。
        {
            std::memset(&tiling->cubeTiling, 0, sizeof(tiling->cubeTiling));
            AscendC::tiling::TCubeTiling &ct = tiling->cubeTiling;
            ct.usedCoreNum = 1;
            ct.M = 64;  ct.N = 64;  ct.Ka = 64;  ct.Kb = 64;
            ct.singleCoreM = 64; ct.singleCoreN = 64; ct.singleCoreK = 64;
            ct.baseM = 64; ct.baseN = 64; ct.baseK = 64;
            ct.depthA1 = 2; ct.depthB1 = 2;          // = stepM*stepKa*db, stepN*stepKb*db
            ct.stepM = 1; ct.stepN = 1; ct.stepKa = 1; ct.stepKb = 1;
            ct.isBias = 0;
            ct.transLength = 0;
            ct.iterateOrder = 0;
            ct.dbL0A = 1; ct.dbL0B = 1; ct.dbL0C = 1;
            ct.shareMode = 0; ct.shareL1Size = 0; ct.shareL0CSize = 0;
            ct.batchM = 0; ct.batchN = 0; ct.singleBatchM = 0; ct.singleBatchN = 0;
        }
        context->SetBlockDim(1);
#else
        context->SetBlockDim(num_cores_aiv);
#endif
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
