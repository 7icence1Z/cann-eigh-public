#!/usr/bin/env python3
"""VP-513 J2: 由 V228 kernel 机械生成扁平函数版（class -> struct + 自由函数）。

原则：所有数值语句**按行切片原样搬运**，只替换「成员访问」这一层组织方式：
  - class KernelLinalgLstsq 的成员变量 -> LstsqCtx 结构体字段（c.xxx）
  - Init/Process/SolveOne 成员函数 -> LstsqInit / LstsqMain / SolveOneFlat 自由函数
  - LstsqMain / SolveOneFlat 体内插入「成员变量 -> 局部别名」块，使原语句逐字保留
脚本只在原地读底（只读），产物写到变体目录。
"""
SRC = "/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp"
DST = "/home/wzh/go/cannjudge/lstsq/work/W23-V513-flat/code/op_kernel/linalg_lstsq.cpp"

L = open(SRC, encoding="utf-8").read().split("\n")


def seg(a, b):
    """1-based inclusive line range -> list of lines (verbatim)"""
    return L[a - 1:b]


head_comment = """// Kernel侧核函数实现（v23-V513：V228 的**扁平函数**组织，运算语句逐字不变）
//
// 两条来自真机实测的硬约束（2026-10-17）：
//   1) GlobalTensor 的标量 GetValue/SetValue 对非 32B 对齐 offset 会触发
//      ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035) ⇒ 全部读写走 DataCopyPad + LocalTensor。
//   2) DataCopyPad 的 GM 起始地址必须 32B 对齐 ⇒ 列主序布局用 mp = alignUp(m, 8) 作为列 stride，
//      每次搬【整列 mp 个 float】，列内偏移 j 在 UB 上处理。
//
// workspace（float 数, per batch）：[ AT: n*mp ][ BT: k*mp ]
//
// v23-V513（node g13-flat-port）：把 class KernelLinalgLstsq 拆成
//   struct LstsqCtx（原成员变量的唯一去处）+ LstsqInit / LstsqMain / SolveOneFlat 三个自由函数。
//   收益来自去掉 class 成员访问与按值传递 LocalTensor（safetybelt 扁平函数实测 −36.6% 周期）。
//   ★所有浮点/整数运算语句（tsum_add 调用顺序、alpha/vtv、w=2*(w+wC)、回代、residuals 累加）
//     与 V228 逐字相同；W23-V513 的 J5 用 --dump 逐元素 %a 对拍证明位级相等。
"""

# ---- 1) 文件头 + 公共工具（alignUp8 / tsum_add），原 L10..L24 ----
out = [head_comment]
out += seg(10, 24)

# ---- 2) 显式参数结构体：原 class 的成员变量 ----
out += [
    "// 原 class KernelLinalgLstsq 的成员变量集中到 POD 结构体（无成员函数）。",
    "template <class DT_A>",
    "struct LstsqCtx {",
    "    uint32_t m = 0, n = 0, k = 0, batch = 1, mp = 0, used = 1;",
    "    uint64_t offAT = 0, offAT0 = 0, offBT = 0, offBT0 = 0, offEnd = 0;",
    "    AscendC::GlobalTensor<DT_A> ainGm;",
    "    AscendC::GlobalTensor<DT_A> binGm;",
    "    AscendC::GlobalTensor<float> solGm;",
    "    AscendC::GlobalTensor<float> resGm;",
    "    AscendC::GlobalTensor<float> ws;",
    "};",
    "",
    "// ---- Init：原 KernelLinalgLstsq::Init，逐语句搬运（成员 -> c.字段）----",
    "template <class DT_A>",
    "__aicore__ inline void LstsqInit(LstsqCtx<DT_A> &c, GM_ADDR A, GM_ADDR B, GM_ADDR solution,",
    "                                 GM_ADDR residuals, GM_ADDR workspace, uint32_t length,",
    "                                 uint32_t m, uint32_t n, uint32_t k, uint32_t batch,",
    "                                 uint32_t usedCores) {",
    "        (void)length;",
    "        c.m = m; c.n = n; c.k = k; c.batch = batch;",
    "        c.used = (usedCores == 0u) ? 1u : usedCores;",
    "        c.mp = alignUp8(m);",
    "        const uint64_t batchU = (uint64_t)batch;",
    "",
    "        c.ainGm.SetGlobalBuffer((__gm__ DT_A *)A, (uint64_t)m * n * batchU);",
    "        c.binGm.SetGlobalBuffer((__gm__ DT_A *)B, (uint64_t)m * k * batchU);",
    "        c.solGm.SetGlobalBuffer((__gm__ float *)solution, (uint64_t)n * (uint64_t)k * batchU);",
    "        c.resGm.SetGlobalBuffer((__gm__ float *)residuals, (uint64_t)k * batchU);",
    "",
    "        c.offAT = 0;",
    "        c.offAT0 = (uint64_t)n * c.mp * batchU;          // 原始 A 的列主序副本（残差用）",
    "        c.offBT = c.offAT0 + (uint64_t)n * c.mp * batchU;",
    "        c.offBT0 = c.offBT + (uint64_t)k * c.mp * batchU; // 原始 B 的列主序副本（残差用）",
    "        c.offEnd = c.offBT0 + (uint64_t)k * c.mp * batchU;",
    "        c.ws.SetGlobalBuffer((__gm__ float *)workspace, c.offEnd);",
    "}",
    "",
]

# ---- 3) LstsqMain：原 Process，原 L54..L102 逐字搬运 ----
main_alias = [
    "        // 成员变量 -> 局部别名（仅去掉成员访问；下面每条语句与 V228 逐字一致）",
    "        const uint32_t mA = c.m, mN = c.n, mK = c.k, mBatch = c.batch, mMp = c.mp;",
    "        const uint32_t mUsed = c.used;",
]
body = seg(54, 101)   # L102 是原 Process 的右花括号，由生成器补
idx = next(i for i, ln in enumerate(body) if "const uint32_t R = 8u;" in ln)
body = body[:idx] + main_alias + body[idx:]
body = [ln.replace("SolveOne(b, ubRow", "SolveOneFlat(c, b, ubRow") for ln in body]

out += [
    "// ---- LstsqMain：原 Process，逐语句搬运 ----",
    "template <class DT_A>",
    "__aicore__ inline void LstsqMain(const LstsqCtx<DT_A> &c) {",
] + body + [
    "}",
    "",
    "// ---- SolveOneFlat：原 SolveOne，逐语句搬运（UB buffer 只由调用方分配一次）----",
    "template <class DT_A>",
    "__aicore__ inline void SolveOneFlat(const LstsqCtx<DT_A> &c, uint32_t b,",
    "                                    const AscendC::LocalTensor<float> &ubRow,",
    "                                    const AscendC::LocalTensor<float> &ubT,",
    "                                    const AscendC::LocalTensor<float> &ubCol,",
    "                                    const AscendC::LocalTensor<float> &ubC,",
    "                                    const AscendC::LocalTensor<float> &ubV,",
    "                                    const AscendC::LocalTensor<float> &ubX,",
    "                                    const AscendC::LocalTensor<float> &ubSol,",
    "                                    const AscendC::LocalTensor<float> &ubS) {",
]

# ---- 4) SolveOne 体：原 L114..L389 逐字搬运，前面插别名块 ----
solve_alias = [
    "        // 成员变量 -> 局部别名（仅去掉成员访问；下面每条语句与 V228 逐字一致）",
    "        const uint32_t mA = c.m, mN = c.n, mK = c.k, mBatch = c.batch, mMp = c.mp;",
    "        const uint64_t mOffAT = c.offAT, mOffAT0 = c.offAT0, mOffBT = c.offBT, mOffBT0 = c.offBT0;",
    "        const AscendC::GlobalTensor<DT_A> &mAinGm = c.ainGm;",
    "        const AscendC::GlobalTensor<DT_A> &mBinGm = c.binGm;",
    "        const AscendC::GlobalTensor<float> &mSolGm = c.solGm;",
    "        const AscendC::GlobalTensor<float> &mResGm = c.resGm;",
    "        const AscendC::GlobalTensor<float> &mWs = c.ws;",
    "",
]
out += solve_alias + seg(114, 389) + [""]

# ---- 5) kernel 入口 ----
out += [
    "template <typename DT_A>",
    "__global__ __aicore__ void linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,",
    "                                        GM_ADDR workspace, GM_ADDR tiling) {",
    "    REGISTER_TILING_DEFAULT(LinalgLstsqTilingData);",
    "    GET_TILING_DATA_WITH_STRUCT(LinalgLstsqTilingData, tiling_data, tiling);",
    "    LstsqCtx<DT_A> c;",
    "    LstsqInit(c, A, B, solution, residuals, workspace, tiling_data.length,",
    "              tiling_data.m, tiling_data.n, tiling_data.k, tiling_data.batch,",
    "              tiling_data.usedCores);",
    "    LstsqMain(c);",
    "}",
    "",
]

open(DST, "w", encoding="utf-8").write("\n".join(out))
print("wrote", DST, len(out), "lines")
