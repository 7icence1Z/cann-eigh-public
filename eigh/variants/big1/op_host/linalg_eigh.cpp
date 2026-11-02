
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/linalg_eigh_tiling.h"
#include "../op_kernel/tiling_key_linalg_eigh.h"

// [w521-big] cube tiling 求解（w492 pkg2 真机验证过的 include 双写）
#if __has_include("tiling/tiling_api.h")
#include "tiling/tiling_api.h"
#elif __has_include("tiling_api.h")
#include "tiling_api.h"
#endif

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

        LinalgEighTilingData *tiling = context->GetTilingData<LinalgEighTilingData>();
        tiling->length = length_A;
        tiling->uplo   = uplo;
        tiling->maxSweeps = 400;
        tiling->tol       = 1e-7f;
        tiling->reorthEps = 1e-4f;
        tiling->bigIters  = 5;    // [w521] 割线方程 Newton 次数（3/5/8 可调）
        tiling->bigPasses = 2;    // [w521] 割线方程 passes 次数
        tiling->bigPanel  = 32;   // [w521] sytrd 面板宽度 bs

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

        // [w521-big] EIGH_KIND：0 = 老路径（AIV_ONLY），1 = 大 n 新路径（MIX + cube）。
        //   n = 129..216 走新路径；n <= 128 保持 UB 路径（免费保险）；n >= 217 仍走老路径，
        //   等 M2 单独给 n=256 的 m0 / 收缩参数。本行与 kernel 侧判据必须一致。
        const uint32_t kind = (tiling->n >= 129 && tiling->n <= 216) ? 1u : 0u;
        ASCENDC_TPL_SEL_PARAM(context, DT_A, kind);

        context->SetBlockDim(num_cores_aiv / 2);
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        {
            const bool needGmWs = (tiling->n > 64 && tiling->n <= 256);
            const size_t batchSize = (tiling->batch > 0) ? static_cast<size_t>(tiling->batch) : 1u;
            const size_t numSlices = batchSize < static_cast<size_t>(num_cores_aiv) ? batchSize : static_cast<size_t>(num_cores_aiv);
            if (kind == 1) {
                // [w521-big] 新路径：pad（后端 0 = 16MB cube/L1 溢出垫片，后端 1 = 0）
                //   + 1MB 数据槽 + 后端 0 必需的 matmul 库系统区。
                //   申请量直接决定 MIX 的 memset 税（≈32~57 µs/MB 暴露量），每字节都要算过。
                tiling->wsPadBytes = static_cast<uint32_t>(EIGH_WS_BIG_PAD_BYTES);
                const size_t perSliceBig =
                    static_cast<size_t>(EighBigSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
                if (numSlices * perSliceBig > static_cast<size_t>(EIGH_WS_BIG_SLOT_BYTES)) {
                    return ge::GRAPH_FAILED;
                }
                currentWorkspace[0] = static_cast<size_t>(EIGH_WS_BIG_PAD_BYTES)
                                    + static_cast<size_t>(EIGH_WS_BIG_SLOT_BYTES);
#if EIGH_GEMM_BACKEND == 0
                currentWorkspace[0] += static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
#endif
                // cube tiling（w492 pkg2 验证过的配方；HF32 必须关，否则 rel 6.9e-4 超判据）
                memset(&tiling->cubeTiling, 0, sizeof(tiling->cubeTiling));
#if EIGH_GEMM_BACKEND == 0
                {
                    matmul_tiling::MatmulApiTiling mm(platform);
                    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                matmul_tiling::DataType::DT_FLOAT, false);
                    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                matmul_tiling::DataType::DT_FLOAT, false);
                    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                matmul_tiling::DataType::DT_FLOAT);
                    mm.SetBias(false);
                    mm.SetMadType(matmul_tiling::MatrixMadType::NORMAL);   // HF32 OFF
                    const int32_t mMax = 128;
                    const int32_t nMax = static_cast<int32_t>(tiling->n);
                    mm.SetShape(mMax, nMax, nMax);
                    mm.SetOrgShape(mMax, nMax, nMax, nMax);
                    mm.SetBufferSpace(-1, -1, -1);
                    if (mm.GetTiling(tiling->cubeTiling) == -1) {
                        memset(&tiling->cubeTiling, 0, sizeof(tiling->cubeTiling));
                    }
                    tiling->cubeTiling.usedCoreNum   = 1;      // 只许 AIC block 0 干活
                    tiling->cubeTiling.singleCoreM   = mMax;
                    tiling->cubeTiling.singleCoreN   = nMax;
                    tiling->cubeTiling.singleCoreK   = nMax;
                }
#endif
            } else if (needGmWs) {
                const size_t perSlice = static_cast<size_t>(EighGmSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
                tiling->wsPadBytes = static_cast<uint32_t>(EIGH_WS_PAD_BYTES);
                currentWorkspace[0] = 2 * static_cast<size_t>(EIGH_WS_PAD_BYTES) + numSlices * perSlice;
            } else if (kind == 0) {
                // [W518] 小 n（n <= 64）：AIV_ONLY，框架不生成 clearWorkspace，ws 回到 0。
                tiling->wsPadBytes = 0;
                currentWorkspace[0] = 0;
            } else {
                // [W517] MIX 骨架（kind=1 已被上面接管，这里留给后续 n>=217 的分支）
                tiling->wsPadBytes = 0;
                currentWorkspace[0] = static_cast<size_t>(EIGH_WS_MIX_MIN_BYTES);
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
        return GRAPH_SUCCESS;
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
