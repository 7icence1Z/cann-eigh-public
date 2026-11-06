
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

        // [W486g] 单变量对照：SetBlockDim 40 -> 20，其余一字不动。
        //   `numSlices == 1`（batch = 1）时只有 block 0 真的干活，多开的核纯粹在
        //   唤醒/收尾上白花时间；kernel 侧 parOk == false，不做矩阵内并行，所以砍核
        //   不影响任何一个数字（见 NOTE.md 的风险分析）。
        // [W507] 回滚 [W486g] 的 40 -> 20：全核屏障的语义是"所有被 launch 的核都会合"，
        //   未 launch 的核永远不到达（上游 design.md:331-332 在 2 核子集 launch 上实测挂起）。
        //   带裸 SyncAll 的参照实现一律 launch 满 GetCoreNumAiv()
        //   （July/confusion_matrix/.../op_host/confusion_matrix_tiling.cpp:313-320,353）。
        //   batch = 1 时只有 block 0 干活，20 与 40 的输出与耗时都相同（见 [W486g] 注释）。
        context->SetBlockDim(num_cores_aiv);
        // [W507] 批处理调度模式：保证参与屏障的核同时驻留
        //   （上游 design.md:416 "多核归约必须设置批处理调度模式，保证参与 SyncAll 的核可同时驻留"；
        //     confusion_matrix_tiling.cpp:355 对使用裸 SyncAll 的 tiling key 设 SetScheduleMode(1)）。
        context->SetScheduleMode(1);
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        {
            // [W483ws] 治疗组：n <= 64 是纯 UB 路线（aLine/smUb），从不碰 workspace，
            //   所以把这 32 MB 的申请直接去掉；n >= 65 保持原样（D&C 路径还要用）。
            const bool needGmWs = (tiling->n > 64 && tiling->n <= 256);
            const size_t batchSize = (tiling->batch > 0) ? static_cast<size_t>(tiling->batch) : 1u;
            const size_t numSlices = batchSize < static_cast<size_t>(num_cores_aiv) ? batchSize : static_cast<size_t>(num_cores_aiv);
            const size_t perSlice = static_cast<size_t>(EighGmSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
            // [W507] 系统屏障缓冲：workspace 的前 16 MB 归 AscendC 全核屏障所有，用户数据从
            //   +16 MB 起。kernel 侧早已是这个口径（op_kernel:8175-8176 `kSysReserved =
            //   EIGH_WS_PAD_BYTES; wsUser = workspace_ + kSysReserved;`），但 n <= 64 这一支
            //   原来把 currentWorkspace[0] 设成 0 => 屏障拿不到 GM 缓冲 => tc01(n=15) 首格挂死。
            //   上游口径："workspace = 16MB + blockNum * 8 * sizeof(float)，其中 16MB 为
            //   Ascend C SyncAll() 系统 workspace"（07-25-MseLoss/ji096929/docs/design.md:300-307）。
            //   n >= 65 的申请量保持一字节不变（sysWs + PAD + user 与原来的 2*PAD + user 相同）；
            //   n <= 64 从 0 变成 2*PAD（该路径只做指针加法不 deref，多给的 16 MB 是保险，
            //   避免任何分支经 wsUser 写到 +16 MB 时越界成 507035 vector core exception）。
            const size_t sysWs = static_cast<size_t>(EIGH_WS_PAD_BYTES);
            tiling->wsPadBytes = static_cast<uint32_t>(EIGH_WS_PAD_BYTES);
            if (needGmWs) {
                currentWorkspace[0] = sysWs + static_cast<size_t>(EIGH_WS_PAD_BYTES) + numSlices * perSlice;
            } else {
                currentWorkspace[0] = sysWs + static_cast<size_t>(EIGH_WS_PAD_BYTES);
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
