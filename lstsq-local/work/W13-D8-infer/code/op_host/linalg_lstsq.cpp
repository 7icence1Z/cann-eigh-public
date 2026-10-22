// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/linalg_lstsq_tiling.h"
#include "../op_kernel/tiling_key_linalg_lstsq.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 示例: 获取平台信息
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        uint64_t ub_size;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
        // 示例: 获取算子输入数组信息
        const gert::Tensor *tensor_A = context->GetRequiredInputTensor(0);
        const gert::Tensor *tensor_B = context->GetRequiredInputTensor(1);
        ge::DataType dtype_A = tensor_A->GetDataType(); // 获取数据类型
        int dtype_size_A = ge::GetSizeByDataType(dtype_A); // 获取数据类型的字长
        uint32_t length_A = tensor_A->GetShapeSize(); // 获取元素个数
        uint32_t size_A = tensor_A->GetSize(); // 获取内存大小
        // 示例: 获取算子输入属性
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const char *attr_driver = attrs->GetStr(0);
        const float *attr_rcond = attrs->GetFloat(1);
        // 示例: 配置tiling key, 从而实现kernel侧不同数据类型/算法的区分
        uint32_t DT_A = static_cast<uint32_t>(dtype_A);
        ASCENDC_TPL_SEL_PARAM(context, DT_A);
        // 示例: 计算tiling方案并填充tiling结构体
        LinalgLstsqTilingData *tiling = context->GetTilingData<LinalgLstsqTilingData>();
        tiling->length = length_A;
        {
            auto shapeA = context->GetInputShape(0)->GetStorageShape();
            int64_t dn = shapeA.GetDimNum();
            uint32_t mm = (dn >= 2) ? (uint32_t)shapeA.GetDim(dn - 2) : 1u;
            uint32_t nn = (dn >= 1) ? (uint32_t)shapeA.GetDim(dn - 1) : 1u;
            uint32_t bb = 1u;
            for (int64_t i = 0; i < dn - 2; ++i) { bb *= (uint32_t)shapeA.GetDim(i); }
            auto shapeB = context->GetInputShape(1)->GetStorageShape();
            int64_t db = shapeB.GetDimNum();
            uint32_t kk = (db >= 1) ? (uint32_t)shapeB.GetDim(db - 1) : 1u;
            tiling->m = mm; tiling->n = nn; tiling->k = kk; tiling->batch = bb;
        }
        // 配置启动核数：按 batch 分核（batch=1 时单核；正确性优先）
        uint32_t used = (tiling->batch < (uint32_t)num_cores_aiv) ? tiling->batch : (uint32_t)num_cores_aiv;
        if (used == 0u) { used = 1u; }
        tiling->usedCores = used;
        context->SetBlockDim(used);
        // 配置workspace大小：A 副本 + B 副本（float），另加 512B 对齐垫
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        // 布局：AT (n*mp) + BT (k*mp)，列主序，mp=alignUp(m,8)（见 kernel 顶部注释 v6）
        const size_t mp = ((size_t)tiling->m + 7u) & ~(size_t)7u;
        currentWorkspace[0] = (2 * (size_t)tiling->n * mp + 2 * (size_t)tiling->k * mp) *
                              (size_t)tiling->batch * sizeof(float) + 1024;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        // W13-D8：补全输出 shape（原先只 return，输出 shape 未定义）
        const gert::Shape *a = context->GetInputShape(0);
        const gert::Shape *bs = context->GetInputShape(1);
        if (a != nullptr && bs != nullptr) {
            const int64_t dn = a->GetDimNum();
            const int64_t db = bs->GetDimNum();
            gert::Shape *sol = context->GetOutputShape(0);
            if (sol != nullptr && dn >= 2 && db >= 1) {
                sol->SetDimNum(dn);
                for (int64_t i = 0; i < dn - 2; ++i) {
                    sol->SetDim(i, a->GetDim(i));
                }
                sol->SetDim(dn - 2, a->GetDim(dn - 1));   // n
                sol->SetDim(dn - 1, bs->GetDim(db - 1));  // k
            }
        }
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class LinalgLstsq : public OpDef {
    public:
        explicit LinalgLstsq(const char *name) : OpDef(name) {
            this->Input("A")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
            this->Input("B")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
            this->Output("solution")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
            this->Output("residuals")
                .ParamType(OPTIONAL)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
            this->Attr("driver").AttrType(OPTIONAL).String("gels");
            this->Attr("rcond").AttrType(OPTIONAL).Float(-1.0);
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(LinalgLstsq);
}  // namespace ops
