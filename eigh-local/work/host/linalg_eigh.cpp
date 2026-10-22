// Host侧Tiling实现
// ============================================================================
// W3 交付：eigh host 侧完整实现
//
//   ① TilingFunc    由 A 的 shape 推 n / batch；算 uplo / ubMode / ubRows /
//                   分核 / workspace；SetBlockDim；填 LinalgEighTilingData
//   ② InferShape    A [*,n,n]  ->  eigenvalues [*,n], eigenvectors [*,n,n]
//   ③ InferDataType 两个输出 dtype 跟随输入 A
//   ④ OpDef         官方原样保留（LinalgEigh）
//
// 基准：docs/架构契约-官方原型.md §3.1（tiling 字段）/ §3.4（host 职责）
//                                    §4（分核模型）/ §5.1（UB_N_MAX=128）/ §5.2
// 官方骨架：official-template/op_host/linalg_eigh.cpp（TilingFunc 为示例代码，
//           InferShape / InferDataType 为空返回）
// ============================================================================
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// tiling 结构头：优先官方布局（../op_kernel/），独立布局回退同目录。
//   - 官方形态 : proto/op_host/linalg_eigh.cpp + proto/op_kernel/linalg_eigh_tiling.h
//                -> 走 "../op_kernel/..."，与契约 §3.1 的「kernel 侧为真源」一致
//   - W3 独立  : work/host/{linalg_eigh.cpp, linalg_eigh_tiling.h}
//                -> 回退同目录副本（内容逐字相同，见头文件注释）
// ---------------------------------------------------------------------------
#if defined(__has_include)
#  if __has_include("../op_kernel/linalg_eigh_tiling.h")
#    include "../op_kernel/linalg_eigh_tiling.h"
#  else
#    include "linalg_eigh_tiling.h"
#  endif
#else
#  include "linalg_eigh_tiling.h"
#endif

// ---------------------------------------------------------------------------
// tiling_key 头：官方布局存在时才引入。
//   `tiling_key_linalg_eigh.h` 使用 ASCENDC_TPL_* 宏与 C_DT_FLOAT / C_DT_BF16。
//   实测本机（CANN 9.0.0）在**纯 g++** 下该头是可以编译的：
//   `ascendc/host_api/tiling/template_argument.h` 在非 ASC codegen 模式下走
//   host 分支，C_DT_FLOAT / C_DT_BF16 由 ge 头 `graph/c_types.h` 提供真实枚举值
//   （C_DT_FLOAT=0, ...），因此 **不需要桩头文件、也不需要 -D 绕开**。
//   详见 README「tiling_key 的处理」一节（含实测证据）。
//   `__has_include` 仅用于兼容 W3 独立布局（该目录下没有 ../op_kernel/）。
// ---------------------------------------------------------------------------
#if defined(__has_include)
#  if __has_include("../op_kernel/tiling_key_linalg_eigh.h")
#    include "../op_kernel/tiling_key_linalg_eigh.h"
#    define LINALG_EIGH_HOST_HAS_TILING_KEY 1
#  endif
#endif

// ---------------------------------------------------------------------------
// 日志：原型阶段零外部依赖。
//   CANN 官方 tiling 框架的 OP_LOGE 来自 `error_util.h`，该头由算子构建框架
//   （op_common）提供，**不在**本机语法门的三条 -I 路径内（已实测 find 无此文件）。
//   为保证「官方骨架同一命令 RC=0」这一门禁成立，这里默认把日志编译为空操作，
//   只保留 ERROR 返回值这一条真实信号；生产接入时把宏改指 OP_LOGE 即可。
//   详见 README「日志」一节。
// ---------------------------------------------------------------------------
#ifndef LINALG_EIGH_HOST_LOGE
#  define LINALG_EIGH_HOST_LOGE(node_name, ...) ((void)0)
#endif

// ===========================================================================
// 纯计算部分（不依赖 gert 运行期对象，便于在 /tmp 下做数值自证）
// ===========================================================================
namespace linalg_eigh_host_detail {

// ---- 契约常量 -------------------------------------------------------------
// §5.1：UB 全驻上限（n<=128 -> A+Q = 128KB，余 56KB 给临时/栈）
constexpr uint32_t UB_N_MAX = 128u;
// §3.1 / §5.1：Jacobi 默认参数
constexpr uint32_t DEFAULT_MAX_SWEEPS = 100u;
constexpr float    DEFAULT_TOL        = 1e-6f;
// §5.2：行条带字节预算 R*n*4 <= 60KB = 61440 B  ->  R <= 15360/n
constexpr uint64_t UB_ROWS_BYTE_BUDGET = 60ull * 1024ull;
// §5.2：ubRows 向上取整到 8 的倍数
constexpr uint32_t UB_ROWS_ROUNDING = 8u;
// 工作缓冲元素字节数：算法/scatch 固定 float32，与输入 dtype 无关
constexpr uint32_t WORK_ELEM_BYTES = 4u;
// workspace 总字节按 512B 对齐（CANN workspace 惯例）
constexpr uint64_t WORKSPACE_ALIGN = 512ull;

// ---------------------------------------------------------------------------
// A 的 shape 解析结果
// ---------------------------------------------------------------------------
struct MatrixDesc {
    uint32_t n;      // 矩阵阶
    uint32_t batch;  // 批数
    bool     valid;  // 解析是否成功
};

// ---------------------------------------------------------------------------
// 由 A 的 shape 推 (n, batch)。
//   A 的语义是 [*, n, n]：**最后两维是 (n, n)**，其余前导维乘积是 batch；
//   没有前导维时 batch = 1（空积）。
//   ★不假设 ndim 固定：按 GetDimNum() 分支处理。
//   非法输入（ndim<2 / 非方阵 / 出现非正维）返回 valid=false。
// ---------------------------------------------------------------------------
static inline MatrixDesc ParseMatrixDesc(const gert::Shape &shape) {
    MatrixDesc desc = {1u, 1u, false};
    const size_t dim_num = shape.GetDimNum();

    // [*, n, n] 至少 2 维；0 维(标量)/1 维无法解释为方阵堆叠 -> 非法
    if (dim_num < 2u) {
        return desc;
    }

    // n 取最后两维，且必须构成方阵
    const int64_t n_row = shape.GetDim(dim_num - 2u);
    const int64_t n_col = shape.GetDim(dim_num - 1u);
    if (n_row <= 0 || n_row != n_col) {
        return desc;
    }

    // batch = 前导维乘积（无前导维时保持 1）
    uint64_t b = 1ull;
    for (size_t i = 0; i + 2u < dim_num; ++i) {
        const int64_t dim_i = shape.GetDim(i);
        if (dim_i <= 0) {
            return desc;
        }
        b *= static_cast<uint64_t>(dim_i);
        if (b > 0xFFFFFFFFull) {
            return desc;
        }
    }
    if (static_cast<uint64_t>(n_row) > 0xFFFFFFFFull) {
        return desc;
    }

    desc.n     = static_cast<uint32_t>(n_row);
    desc.batch = static_cast<uint32_t>(b);
    desc.valid = true;
    return desc;
}

// ---------------------------------------------------------------------------
// §5.1：n <= UB_N_MAX -> ubMode=0（UB 全驻）；否则 1（GM 分块）
// ---------------------------------------------------------------------------
static inline uint32_t CalcUbMode(uint32_t n) {
    return (n <= UB_N_MAX) ? 0u : 1u;
}

// ---------------------------------------------------------------------------
// §5.2：行条带 R：
//   R = 15360 / n                （整数除法 = 下取整，由 R*n*4 <= 60KB 推得）
//   向上取整到 8 的倍数           （向量搬运友好）
//   clamp 到 [1, n]
// 注：n 极大时 15360/n 会下溢到 0，先兜底成 1 再取整到 8，保证始终 >=1。
// ---------------------------------------------------------------------------
static inline uint32_t CalcUbRows(uint32_t n) {
    if (n == 0u) {
        return 1u;
    }
    uint64_t r = UB_ROWS_BYTE_BUDGET /
                 (static_cast<uint64_t>(WORK_ELEM_BYTES) * static_cast<uint64_t>(n));
    if (r == 0ull) {
        r = 1ull;  // 兜底，保证后续取整结果非 0
    }
    r = ((r + UB_ROWS_ROUNDING - 1ull) / UB_ROWS_ROUNDING) * UB_ROWS_ROUNDING;

    if (r < 1ull) {
        r = 1ull;
    }
    if (r > static_cast<uint64_t>(n)) {
        r = static_cast<uint64_t>(n);  // 条带不必超过 n 行
    }
    return static_cast<uint32_t>(r);
}

// ---------------------------------------------------------------------------
// §4：aivCores = min(GetCoreNumAiv(), batch)（batch 小于核数时不空跑）
//     平台查询失败(0)时兜底 1 核，避免 SetBlockDim(0)。
// ---------------------------------------------------------------------------
static inline uint32_t CalcAivCores(uint32_t core_num_aiv, uint32_t batch) {
    if (core_num_aiv == 0u) {
        return 1u;
    }
    return (core_num_aiv < batch) ? core_num_aiv : batch;
}

// ---------------------------------------------------------------------------
// §4：batchPerCore = ceil(batch / aivCores)
// ---------------------------------------------------------------------------
static inline uint32_t CalcBatchPerCore(uint32_t batch, uint32_t aivCores) {
    if (aivCores == 0u) {
        return batch;
    }
    return (batch + aivCores - 1u) / aivCores;
}

// ---------------------------------------------------------------------------
// workspace[0] 字节数（完整推导见 README §「workspace 公式」）
//
//   ubMode = 0（UB 全驻）：A_eff 与 Q 全程驻 UB，**不需要** GM scratch
//                          -> 契约 §3.4 要求 workspace[0] = 0
//
//   ubMode = 1（GM 分块）：每个核同时只处理 1 个矩阵（§4：核内逐矩阵串行），
//                          需要两块 n×n float32 的 GM 常驻缓冲：
//     (a) A_eff 工作缓冲 n²·4 B —— 旋转「就地」修改它。
//         不能复用输入 A：① A 是输入张量，语义不可写；
//                        ② §2 未选中三角可能是垃圾值(实测 1e30)，
//                           必须先物化出干净的对称 A_eff。
//     (b) Q 工作缓冲   n²·4 B —— 与 A 施加同一组 J，全程累乘。
//     核间无通信（§4），故按核切片：aivCores × 2n²·4
//
//     ★ 关于「归约区」：核内 off_diag_norm² 的归约在 UB 内完成，核间又不做
//       归约（§4），因此**不需要** n² 量级的 GM 归约缓冲。唯一需要跨核/跨阶段
//       可见的量是「每矩阵实际 sweeps 数 / 收敛标志」，只需 batch·4 B，
//       作为尾部诊断区追加（W5 §9 的 sweeps 口径可用；W2 可忽略）。
//
//   总式：W = ubMode==0 ? 0
//                      : align512( aivCores · 2n² · 4  +  batch · 4 )
//
//   布局（scratch 在 offset 0，向前兼容 W2 的「全缓冲即 scratch」假设）：
//     [0                         , aivCores·2n²·4 )  核 k: [k·2n²·4, (k+1)·2n²·4)
//                                                       +0      : A_eff (n×n f32)
//                                                       +n²·4   : Q     (n×n f32)
//     [aivCores·2n²·4            , +batch·4       )  诊断区（uint32/矩阵）
// ---------------------------------------------------------------------------
static inline uint64_t CalcWorkspaceBytes(uint32_t n, uint32_t batch,
                                          uint32_t aivCores, uint32_t ubMode) {
    if (ubMode == 0u) {
        return 0ull;  // ★契约 §3.4：UB 全驻模式 workspace[0] = 0
    }
    const uint64_t per_core = 2ull * static_cast<uint64_t>(n) *
                              static_cast<uint64_t>(n) *
                              static_cast<uint64_t>(WORK_ELEM_BYTES);
    const uint64_t scratch = per_core * static_cast<uint64_t>(aivCores);
    const uint64_t diag    = 4ull * static_cast<uint64_t>(batch);
    const uint64_t raw     = scratch + diag;
    return ((raw + WORKSPACE_ALIGN - 1ull) / WORKSPACE_ALIGN) * WORKSPACE_ALIGN;
}

// 诊断区在 workspace 内的偏移（= scratch 字节数），供 W2 / W5 对齐口径
static inline uint64_t CalcDiagOffsetBytes(uint32_t n, uint32_t aivCores) {
    return 2ull * static_cast<uint64_t>(n) * static_cast<uint64_t>(n) *
           static_cast<uint64_t>(WORK_ELEM_BYTES) * static_cast<uint64_t>(aivCores);
}

// 单核 scratch 的字节数（= 2n²·4）
static inline uint64_t CalcPerCoreScratchBytes(uint32_t n) {
    return 2ull * static_cast<uint64_t>(n) * static_cast<uint64_t>(n) *
           static_cast<uint64_t>(WORK_ELEM_BYTES);
}

}  // namespace linalg_eigh_host_detail

// ===========================================================================
// TilingFunc
// ===========================================================================
namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        if (context == nullptr) {
            return ge::GRAPH_FAILED;
        }

        // ---- 平台信息（保留官方示例代码）----
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        uint64_t ub_size;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
        // 原型按契约 §5.1 固定 UB_N_MAX=128 判定 ubMode，不改用运行期 UB 容量：
        // 该判定是 host/kernel 共享的 tiling 语义，必须以常量冻结，避免两侧不一致。
        (void)ub_size;

        // ---- 输入 A：shape -> (n, batch) ----
        const gert::Tensor *tensor_A = context->GetRequiredInputTensor(0);
        if (tensor_A == nullptr) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "input tensor A is null");
            return ge::GRAPH_FAILED;
        }
        ge::DataType dtype_A = tensor_A->GetDataType();          // 获取数据类型
        int dtype_size_A = ge::GetSizeByDataType(dtype_A);       // 获取数据类型的字长
        if (dtype_size_A <= 0) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "unsupported dtype for A");
            return ge::GRAPH_FAILED;
        }
        // OpDef 仅声明 DT_FLOAT / DT_BF16（契约 §2）；其余 dtype 无对应 kernel 实例
        if (dtype_A != ge::DT_FLOAT && dtype_A != ge::DT_BF16) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "A dtype must be FLOAT or BF16");
            return ge::GRAPH_FAILED;
        }

        // ★用原始 shape 推 n/batch，不假设 ndim 固定
        const gert::Shape &shape_A = tensor_A->GetOriginShape();
        const linalg_eigh_host_detail::MatrixDesc desc =
            linalg_eigh_host_detail::ParseMatrixDesc(shape_A);
        if (!desc.valid) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "A must be [*, n, n] with n > 0");
            return ge::GRAPH_FAILED;
        }
        const uint32_t n     = desc.n;
        const uint32_t batch = desc.batch;

        // length 语义（契约 §3.1 冻结）：A 的元素总数 = batch*n*n
        const uint64_t length_64 = static_cast<uint64_t>(batch) *
                                   static_cast<uint64_t>(n) *
                                   static_cast<uint64_t>(n);
        if (length_64 > 0xFFFFFFFFull) {  // length 是 uint32 字段，溢出即拒
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "batch*n*n overflows uint32");
            return ge::GRAPH_FAILED;
        }
        const uint32_t length_A = static_cast<uint32_t>(length_64);

        // 交叉校验：与 shape 元素总数一致（[*,n,n] 下「必然」相等；不等说明解析有误）
        int64_t shape_size_A = tensor_A->GetShapeSize();
        if (shape_size_A >= 0 && static_cast<uint64_t>(shape_size_A) != length_64) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "ShapeSize != batch*n*n");
            return ge::GRAPH_FAILED;
        }
        (void)tensor_A->GetSize();  // 官方示例保留：A 的内存字节数

        // ---- 属性 UPLO：'L'(默认) -> 0，'U' -> 1 ----
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const char *attr_UPLO = (attrs != nullptr) ? attrs->GetStr(0) : nullptr;
        uint32_t uplo = 0u;  // 契约 §2：默认 'L'
        if (attr_UPLO != nullptr) {
            // 只取首字符；容忍大小写。非法取值一律退回默认 'L'（与 OpDef 默认值一致）
            if (attr_UPLO[0] == 'U' || attr_UPLO[0] == 'u') {
                uplo = 1u;
            }
        }

        // ---- tiling key（官方形态：按 dtype_A 选 DT_A 模板实例）----
#ifdef LINALG_EIGH_HOST_HAS_TILING_KEY
        uint32_t DT_A = static_cast<uint32_t>(dtype_A);
        ASCENDC_TPL_SEL_PARAM(context, DT_A);
#endif

        // ---- 计算 tiling 方案并填充 tiling 结构体 ----
        LinalgEighTilingData *tiling = context->GetTilingData<LinalgEighTilingData>();
        if (tiling == nullptr) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "tiling data buffer too small / null");
            return ge::GRAPH_FAILED;
        }

        const uint32_t ubMode = linalg_eigh_host_detail::CalcUbMode(n);
        const uint32_t ubRows = linalg_eigh_host_detail::CalcUbRows(n);
        const uint32_t core_num_aiv =
            (num_cores_aiv > 0) ? static_cast<uint32_t>(num_cores_aiv) : 0u;
        const uint32_t aivCores =
            linalg_eigh_host_detail::CalcAivCores(core_num_aiv, batch);
        const uint32_t batchPerCore =
            linalg_eigh_host_detail::CalcBatchPerCore(batch, aivCores);

        tiling->length       = length_A;        // [官方] 保持首位且语义不变
        tiling->n            = n;
        tiling->batch        = batch;
        tiling->uplo         = uplo;
        tiling->aivCores     = aivCores;
        tiling->batchPerCore = batchPerCore;
        tiling->maxSweeps    = linalg_eigh_host_detail::DEFAULT_MAX_SWEEPS;
        tiling->ubMode       = ubMode;
        tiling->ubRows       = ubRows;
        tiling->tol          = linalg_eigh_host_detail::DEFAULT_TOL;
        tiling->reserve[0]   = 0.0f;
        tiling->reserve[1]   = 0.0f;
        tiling->reserve[2]   = 0.0f;

        // ---- 配置启动核数（契约 §4：原型纯 AIV，分核维度 = batch）----
        if (context->SetBlockDim(aivCores) != ge::GRAPH_SUCCESS) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "SetBlockDim failed");
            return ge::GRAPH_FAILED;
        }

        // ---- 配置 workspace 大小 ----
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        if (currentWorkspace == nullptr) {
            LINALG_EIGH_HOST_LOGE("LinalgEigh", "GetWorkspaceSizes failed");
            return ge::GRAPH_FAILED;
        }
        currentWorkspace[0] = static_cast<size_t>(
            linalg_eigh_host_detail::CalcWorkspaceBytes(n, batch, aivCores, ubMode));

        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

// ===========================================================================
// InferShape / InferDataType
// ===========================================================================
namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        if (context == nullptr) {
            return GRAPH_FAILED;
        }
        const gert::Shape *shape_A = context->GetInputShape(0);
        if (shape_A == nullptr) {
            return GRAPH_FAILED;
        }
        const size_t dim_num = shape_A->GetDimNum();
        if (dim_num < 2u) {  // A 必须可解释为 [*, n, n]
            return GRAPH_FAILED;
        }

        gert::Shape *shape_w = context->GetOutputShape(0);  // eigenvalues [*, n]
        gert::Shape *shape_v = context->GetOutputShape(1);  // eigenvectors [*, n, n]
        if (shape_w == nullptr || shape_v == nullptr) {
            return GRAPH_FAILED;
        }

        // 按最后两维替换：
        //   eigenvalues : ...  (n, n)  ->  n          即 [*, n]
        //   eigenvectors: ...  (n, n)  ->  (n, n)     即 [*, n, n]（与 A 同形）
        const int64_t n = shape_A->GetDim(dim_num - 1u);

        shape_w->SetDimNum(0);
        for (size_t i = 0; i + 2u < dim_num; ++i) {
            shape_w->AppendDim(shape_A->GetDim(i));
        }
        shape_w->AppendDim(n);

        shape_v->SetDimNum(0);
        for (size_t i = 0; i < dim_num; ++i) {
            shape_v->AppendDim(shape_A->GetDim(i));
        }

        return GRAPH_SUCCESS;
    }

    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        if (context == nullptr) {
            return GRAPH_FAILED;
        }
        // 两个输出 dtype 均跟随输入 A
        const ge::DataType dtype_A = context->GetInputDataType(0);

        if (context->SetOutputDataType(0, dtype_A) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        if (context->SetOutputDataType(1, dtype_A) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        return GRAPH_SUCCESS;
    }
}  // namespace ge

// ===========================================================================
// OpDef —— 官方原样保留
// ===========================================================================
// LINALG_EIGH_HOST_NO_OPDEF：仅供 /tmp 下的数值自证 TU 使用（避免 OP_ADD 的
// 静态注册对象在无框架环境下初始化）。正常编译**从不定义**该宏。
#ifndef LINALG_EIGH_HOST_NO_OPDEF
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
#endif  // LINALG_EIGH_HOST_NO_OPDEF
