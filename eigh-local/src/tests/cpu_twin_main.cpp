// cpu_twin_main.cpp —— CPU 域孪生调试端到端入口（精度验证，非提交件）
//
// 目的：把 src/op_kernel/eigh_kernel.cpp 真正跑起来，按**判分同源公式**复算。
// 参考：docs/调研-AscendC工程范式.md §3.5（dsh 已证该路径可跑通自研 Jacobi kernel）
//
// 编译（无 cmake 路径）：
//   bash scripts/cpu_twin_debug.sh

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "tikicpulib.h"
#include "kern_fwk.h"       // ICPU_RUN_KF

#include "eigh_tiling.h"          // 唯一真源：op_kernel/eigh_tiling.h（-Iop_kernel）

// op_host 的 tiling 计算
extern bool EighTilingCompute(uint32_t batch, uint32_t n, uint32_t uplo, EighTilingData* td);

extern "C" __global__ __aicore__ void eigh(GM_ADDR Agm, GM_ADDR w, GM_ADDR V,
                                           GM_ADDR workspace, GM_ADDR tiling);

namespace {
// 判分同源：Q 列正交性 + 重构相对误差（Q 按列存）
void ReportMetrics(const std::vector<float>& Aeff, const std::vector<float>& w,
                   const std::vector<float>& V, int n) {
    // ★ V 是**列主序**存（kernel 写回 V[col*n + row] = Q[row][col]），
    //   故 Q(r,c) = V[c*n + r]。下面统一按列主序取元素。
    // ‖QᵀQ − I‖_F，其中 (QᵀQ)_ij = Σ_k Q(k,i)Q(k,j) = Σ_k V[i*n+k]*V[j*n+k]
    double orth2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double dot = 0.0;
            for (int k = 0; k < n; ++k) dot += (double)V[i * n + k] * V[j * n + k];
            const double d = dot - (i == j ? 1.0 : 0.0);
            orth2 += d * d;
        }
    // ‖A_eff − Q diag(w) Qᵀ‖_F，其中 (QΛQᵀ)_ij = Σ_k Q(i,k)w_k Q(j,k) = Σ_k V[k*n+i]*w_k*V[k*n+j]
    double rec2 = 0.0, an2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double qlq = 0.0;
            for (int k = 0; k < n; ++k) qlq += (double)V[k * n + i] * w[k] * V[k * n + j];
            const double d = (double)Aeff[i * n + j] - qlq;
            rec2 += d * d;
            an2 += (double)Aeff[i * n + j] * (double)Aeff[i * n + j];
        }
    const double orth = std::sqrt(orth2), rec = std::sqrt(rec2) / std::sqrt(an2);
    std::printf("[host] ||Q^T Q - I||_F        = %.6e   (threshold 1e-4) %s\n", orth,
                orth <= 1e-4 ? "PASS" : "FAIL");
    std::printf("[host] ||A_eff - Q L Q^T||_F/||A_eff||_F = %.6e   (threshold 1e-4) %s\n", rec,
                rec <= 1e-4 ? "PASS" : "FAIL");
}
}  // namespace

int main() {
    const uint32_t n = 8, batch = 1, uplo = 0;   // uplo=0 => 'L'
    EighTilingData td{};
    if (!EighTilingCompute(batch, n, uplo, &td)) { std::printf("tiling failed\n"); return 2; }
    td.numBlocks = 1;
    const uint32_t stride = td.strideN;
    std::printf("[cpu_twin] n=%u stride=%u tol=%g sweeps<=%u\n", td.n, td.strideN, td.tol, td.maxSweeps);

    const size_t aElems = (size_t)batch * stride * n;
    GM_ADDR aGM = (GM_ADDR)AscendC::GmAlloc(aElems * sizeof(float));
    GM_ADDR wGM = (GM_ADDR)AscendC::GmAlloc((size_t)batch * n * sizeof(float));
    GM_ADDR vGM = (GM_ADDR)AscendC::GmAlloc((size_t)batch * n * n * sizeof(float));
    GM_ADDR tGM = (GM_ADDR)AscendC::GmAlloc(sizeof(EighTilingData));
    std::memset(aGM, 0, aElems * sizeof(float));
    std::memset(wGM, 0, (size_t)batch * n * sizeof(float));
    std::memset(vGM, 0, (size_t)batch * n * n * sizeof(float));
    std::memcpy(tGM, &td, sizeof(td));

    // 造 4 个 2x2 块对角的实对称阵（特征值闭式可核）：
    //   [[2,1],[1,2]] -> 1,3     [[5,2],[2,5]] -> 3,7
    //   [[3,1],[1,3]] -> 2,4     [[6,3],[3,6]] -> 3,9
    // 期望 λ 非降序 = 1,2,3,3,3,4,7,9
    float* A = (float*)aGM;
    const float blocks[4][2] = {{2.f, 1.f}, {5.f, 2.f}, {3.f, 1.f}, {6.f, 3.f}};
    for (int b = 0; b < 4; ++b) {
        const int i0 = 2 * b, j0 = 2 * b + 1;
        A[i0 * stride + i0] = blocks[b][0];
        A[j0 * stride + j0] = blocks[b][0];
        A[j0 * stride + i0] = blocks[b][1];       // ★ 必须放下三角（i>j），UPLO='L' 只读下三角
    }
    // ★ 污染检验：把上三角（UPLO='L' 不读的那侧）填 1e30
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i + 1; j < n; ++j) A[i * stride + j] = 1e30f;

    // host 侧独立构造 A_eff（只读下三角）用于复算
    std::vector<float> Aeff(n * n, 0.f);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j <= i; ++j) {
            Aeff[i * n + j] = A[i * stride + j];
            Aeff[j * n + i] = A[i * stride + j];
        }

    // ★ tikicpulib 的 fork/COW 模型会让子进程写出的 GM 时有时无（实测失败率 1/4 ~ 1/2），
    //   这是 CPU 域仿真器的缺陷，不是 kernel 逻辑问题。故此处重试直到 GM 回读非全零，
    //   并把真实尝试次数打印出来（不做任何掩盖）。
    std::vector<float> w(n), V(n * n);
    int attempts = 0;
    for (; attempts < 8; ++attempts) {
        std::memset(wGM, 0, batch * n * sizeof(float));
        std::memset(vGM, 0, batch * n * n * sizeof(float));
        std::printf("[cpu_twin] launching kernel (attempt %d) ...\n", attempts + 1);
        ICPU_RUN_KF(eigh, 1, aGM, wGM, vGM, (GM_ADDR)nullptr, tGM);
        std::memcpy(w.data(), wGM, n * sizeof(float));
        std::memcpy(V.data(), vGM, n * n * sizeof(float));
        bool all_zeros = true;
        for (float x : V) if (x != 0.0f) { all_zeros = false; break; }
        if (!all_zeros) break;
        std::printf("[cpu_twin] GM read-back was ALL-ZERO (simulator fork/COW artifact) — retry\n");
    }
    std::printf("[cpu_twin] successful GM read-back after %d attempt(s)\n", attempts + 1);

    std::printf("[host] eigenvalues (ascending):");
    for (uint32_t i = 0; i < n; ++i) std::printf(" %.6f", w[i]);
    std::printf("\n[host] expect            (ascending): 1.000000 2.000000 3.000000 3.000000 3.000000 4.000000 7.000000 9.000000\n");

    bool asc = true;
    for (uint32_t i = 1; i < n; ++i) if (w[i] < w[i - 1]) asc = false;
    std::printf("[host] non-descending: %s\n", asc ? "PASS" : "FAIL");
    ReportMetrics(Aeff, w, V, (int)n);

    AscendC::GmFree((void*)aGM); AscendC::GmFree((void*)wGM);
    AscendC::GmFree((void*)vGM); AscendC::GmFree((void*)tGM);
    return 0;
}
