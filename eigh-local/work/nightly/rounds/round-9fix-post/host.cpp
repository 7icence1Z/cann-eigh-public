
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
        // [A2-20261014] n>50 时 dstedc 段整体驻 GM：每个 AIV 一片私有切片。
        //   槽数 = 6n² + 12n + 128；每槽 2 个 float（TwoFloat hi/lo）。
        //   GetCoreNumAiv 已是 AICore 上的 AIV 总数（含 sub-block），kernel 侧以
        //   GetBlockIdx()（真机上已含 sub-block 号）索引，故片数 = num_cores_aiv。
        //   ⚠ 仅在 50 < n ≤ 128 申请：n>128 会在 kernel 的 UB 守护处提前 return，
        //     不需 workspace；若照 n 无界申请，n=512 将请求约 606MB（48 核 × 12.6MB）。
        //   n≤50 仍走 UB，无需 workspace。
        {
            // [R9-20261015] 规模分档（与 kernel Process 的守卫逐条对应）：
            //   n<=50      => UB 后端，无需 workspace；
            //   50<n<=128  => GM 后端，A/Q 仍驻 UB；
            //   128<n<=256 => GM 后端 + A/Q 亦驻 GM，切片按 EighGmSliceBytes(large=true)；
            //   n>256 或总量超 EIGH_GM_BUDGET => 申请 0，让 kernel 侧一致 return。
            const int64_t n64 = static_cast<int64_t>(tiling->n);
            if (n64 > 128 && n64 <= 256) {
                const int64_t slice = EIGH_GM_SLICE_BYTES(n64, /*large=*/true);
                const int64_t total = static_cast<int64_t>(tiling->batch) * slice;
                size_t want = 0;
                if (total > 0 && total <= EIGH_GM_BUDGET) {
                    want = static_cast<size_t>(num_cores_aiv) * static_cast<size_t>(slice);
                    // 核数多于 batch 时只需 batch 片私有切片，避免无谓扩张。
                    if (want > static_cast<size_t>(total)) want = static_cast<size_t>(total);
                }
                currentWorkspace[0] = want;
            } else {
                // n<=128：原公式，但按 512B 对齐 —— 必须与 kernel 的 wsSliceFloats 完全一致
                // （EighGmSliceBytes），否则核 k 的切片起点会越过已分配区。
                const size_t nn = static_cast<size_t>(tiling->n) * tiling->n;
                const size_t perCore = 2 * (6 * nn + 12 * static_cast<size_t>(tiling->n) + 128)
                                       * sizeof(float);
                const size_t perCoreAligned = (perCore + 511u) & ~static_cast<size_t>(511u);
                const bool needGmWs = (tiling->n > 50 && tiling->n <= 128);
                currentWorkspace[0] = needGmWs
                                      ? (static_cast<size_t>(num_cores_aiv) * perCoreAligned) : 0;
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
