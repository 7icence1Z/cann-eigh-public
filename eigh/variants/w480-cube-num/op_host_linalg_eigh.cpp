
// ===== [w480 CUBE PROBE] begin: 开关（与 op_kernel/linalg_eigh.cpp 一致）=====
#define kCubeProbe 1
#define kProbeMode 1
// ===== [w480 CUBE PROBE] end =====
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#if kCubeProbe
// [w480] host 侧：TCubeTiling + matmul 官方 tiling 求解器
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
        // [w480] 探针 tiling：只在 n == 256 求解一次；其它 n 清零 => kernel 侧 usedCoreNum==0 => 不动手
        {
            std::memset(&tiling->cubeTiling, 0, sizeof(tiling->cubeTiling));
            std::memset(&tiling->cubeTilingBig, 0, sizeof(tiling->cubeTilingBig));
            if (tiling->n == 256) {
                const int32_t orgN = 256;
                // 数值组：64x64x64，A/B 的行 stride = 输入 n（ND，n%8==0 保证对齐）
                matmul_tiling::MatmulApiTiling mmNum(platform);
                mmNum.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                               matmul_tiling::DataType::DT_FLOAT, false);
                mmNum.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                               matmul_tiling::DataType::DT_FLOAT, false);
                mmNum.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                               matmul_tiling::DataType::DT_FLOAT);
                mmNum.SetBias(false);
                mmNum.SetMadType(matmul_tiling::MatrixMadType::NORMAL);
                mmNum.SetShape(64, 64, 64);
                mmNum.SetOrgShape(64, 64, orgN, orgN);
                mmNum.SetBufferSpace(-1, -1, -1);
                int ret = mmNum.GetTiling(tiling->cubeTiling);
                if (ret != -1) {
                    tiling->cubeTiling.usedCoreNum = 1;
                    tiling->cubeTiling.singleCoreM = 64;
                    tiling->cubeTiling.singleCoreN = 64;
                    tiling->cubeTiling.singleCoreK = 64;
                    if (!(tiling->cubeTiling.baseM > 0 && tiling->cubeTiling.baseN > 0)) {
                        std::memset(&tiling->cubeTiling, 0, sizeof(tiling->cubeTiling));
                    }
                } else {
                    std::memset(&tiling->cubeTiling, 0, sizeof(tiling->cubeTiling));
                }
                // 吞吐组：64 x 4096 * 64，A 行 stride = BIGK，B 行 stride = 64
                matmul_tiling::MatmulApiTiling mmThr(platform);
                mmThr.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                               matmul_tiling::DataType::DT_FLOAT, false);
                mmThr.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                               matmul_tiling::DataType::DT_FLOAT, false);
                mmThr.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                               matmul_tiling::DataType::DT_FLOAT);
                mmThr.SetBias(false);
                mmThr.SetMadType(matmul_tiling::MatrixMadType::NORMAL);
                mmThr.SetShape(64, 64, 4096);
                mmThr.SetOrgShape(64, 64, 4096, 64);
                mmThr.SetBufferSpace(-1, -1, -1);
                ret = mmThr.GetTiling(tiling->cubeTilingBig);
                if (ret != -1) {
                    tiling->cubeTilingBig.usedCoreNum = 1;
                    tiling->cubeTilingBig.singleCoreM = 64;
                    tiling->cubeTilingBig.singleCoreN = 64;
                    tiling->cubeTilingBig.singleCoreK = 4096;
                    if (!(tiling->cubeTilingBig.baseM > 0 && tiling->cubeTilingBig.baseN > 0)) {
                        std::memset(&tiling->cubeTilingBig, 0, sizeof(tiling->cubeTilingBig));
                    }
                } else {
                    std::memset(&tiling->cubeTilingBig, 0, sizeof(tiling->cubeTilingBig));
                }
            }
        }
#endif

#if kCubeProbe
        // [w480] MIX_AIC_1_2 的 blockDim 计的是 **AI Core 数**：20 AIC x 2 AIV = 40 AIV
        //   => AIV 网格与 numBlocks(=40) 一致；算法侧 blkNum 取 GetBlockNum()，即使网格变化也不会 WA。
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
                // [w480] matmul 需要系统 workspace；只在 n == 256（探针唯一生效的 n）追加
                if (tiling->n == 256) {
                    currentWorkspace[0] += static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
                }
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
