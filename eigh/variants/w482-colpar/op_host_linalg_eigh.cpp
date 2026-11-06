
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/linalg_eigh_tiling.h"
#include "../op_kernel/tiling_key_linalg_eigh.h"

namespace optiling {
    // [W482] ---- colPar 的 host 侧口径：必须与 kernel 里的 kColParMinN / kColParWsMagic /
    //   colParOn 判定逐条一致，否则两边对 workspace 的看法不同 => 越界写。
    constexpr int64_t kColParMinN      = 200;
    constexpr float   kColParWsMagic   = 1048576.0f;   // 2^20 + 切片数
    // workspace 切片数上限（0 = 不限）：n=256, batch=4 时每片 3.27MB，
    //   40 片 = 137MB（+32MB 系统保留 = 169MB）；真机若报 workspace 越界，
    //   把它改成 8 => 每矩阵 2 核、8 片 / 27MB，kernel 不用重编（走 reserve0 通信）。
    constexpr int64_t kColParMaxSlices = 0;

    static int64_t ColParSlices(uint32_t n, size_t batch, int32_t cores) {
        if (!(n > static_cast<uint32_t>(kColParMinN)) || n > 256u || (n % 8u) != 0u) return 0;
        if (batch < 1u || cores <= 0) return 0;
        const size_t coresSz = static_cast<size_t>(cores);
        if ((coresSz % batch) != 0) return 0;
        int64_t nSub = static_cast<int64_t>(coresSz / batch);
        if (nSub < 2) return 0;
        if (kColParMaxSlices > 0) {
            const int64_t cap = kColParMaxSlices / static_cast<int64_t>(batch);
            if (cap < nSub) nSub = cap;
            if (nSub < 2) return 0;
        }
        return static_cast<int64_t>(batch) * nSub;
    }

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
            const size_t batchSize = (tiling->batch > 0) ? static_cast<size_t>(tiling->batch) : 1u;
            const size_t numSlicesBase = batchSize < static_cast<size_t>(num_cores_aiv) ? batchSize : static_cast<size_t>(num_cores_aiv);
            // [W482] colPar：n>200（即 n=256 的 GM+D&C 路径）时一个矩阵用 nSub 个核，
            //   每 (矩阵, 列组) 一份私有切片；reserve0 = magic + 切片数 通知 kernel。
            //   不启用时 reserve0 = 0、numSlices 与原式完全相同（逐字节同一申请量）。
            const int64_t colParSlices = needGmWs
                ? ColParSlices(tiling->n, batchSize, num_cores_aiv) : 0;
            tiling->reserve0 = (colParSlices > 0)
                ? (kColParWsMagic + static_cast<float>(colParSlices)) : 0.0f;
            const size_t numSlices = (colParSlices > 0)
                ? static_cast<size_t>(colParSlices) : numSlicesBase;
            const size_t perSlice = static_cast<size_t>(EighGmSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
            // GM 路径要写 workspace：真机要求申请量足够大（见 tiling 头 EIGH_WS_PAD_BYTES 的说明）
            if (needGmWs) {
                tiling->wsPadBytes = static_cast<uint32_t>(EIGH_WS_PAD_BYTES);
                currentWorkspace[0] = 2 * static_cast<size_t>(EIGH_WS_PAD_BYTES) + numSlices * perSlice;
            } else {
                tiling->wsPadBytes = 0;
                tiling->reserve0 = 0.0f;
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
