
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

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

        context->SetBlockDim(num_cores_aiv);
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        {
            const bool needGmWs = (tiling->n > 50 && tiling->n <= 256);
            const size_t numSlices = (tiling->batch > 0) ? static_cast<size_t>(tiling->batch) : 1u;
            const size_t perSlice = static_cast<size_t>(EighGmSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
            // GM 路径要写 workspace：真机要求申请量足够大（见 tiling 头 EIGH_WS_PAD_BYTES 的说明）
            if (needGmWs) {
                tiling->wsPadBytes = static_cast<uint32_t>(EIGH_WS_PAD_BYTES);
                // [w93-probe] 只为 n>200 把 workspace 放大约 4 倍：探测 n=256 的 Runtime Error
                //   是否来自「host 申请量不足」。n<=200 保持原公式不变，确保已通过的 7 个用例
                //   (tc1/2/4/5/6/7/8/10/11/12) 不受本实验影响。
                //   若 n=256 因此由 RE 变 Pass ⇒ 根因是申请量；仍 RE ⇒ 根因在 UB/瓦片/其他。
                const size_t wsMul = (tiling->n > 200) ? 4u : 1u;
                currentWorkspace[0] = static_cast<size_t>(EIGH_WS_PAD_BYTES) + wsMul * numSlices * perSlice;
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
