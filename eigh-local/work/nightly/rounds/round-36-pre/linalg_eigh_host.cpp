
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
        // [R35-route-c] n>50 的 dstedc GM 切片按实际算法槽数定量申请；
        //   每核 6*n^2+12*n+128 个 TwoFloat 槽，每槽两个 float。
        //   batch 在每个 AIV 内顺序循环，不乘 batch；AIV 私有切片数按平台核数分配。
        //   本轮只开放到 n<=256，并用 256MiB 总量上限保护 workspace 申请。
        //   注意：n>128 的 UB A/Q 常驻问题仍未解决，kernel 会在 UB 守卫处明确打印并退出。
        {
            const size_t n = static_cast<size_t>(tiling->n);
            const bool needGmWs = (n > 50 && n <= 256);
            size_t totalBytes = 0;
            if (needGmWs && num_cores_aiv > 0) {
                const size_t nn = n * n;
                const size_t perCore = 2 * (6 * nn + 12 * n + 128) * sizeof(float);
                const size_t maxWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
                const size_t cores = static_cast<size_t>(num_cores_aiv);
                if (perCore <= maxWorkspaceBytes / cores) {
                    totalBytes = cores * perCore;
                }
            }
            currentWorkspace[0] = totalBytes;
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
