// probe_a.cpp — 在纯 PC 上编译并运行 hw-native-sys/pto-isa 的 A2/A3 CCE 成本模型
// 目的：确认该模型对 V_S(set_flag/wait_flag) 的记账方式，以及它是否随“向量队列在飞深度”变化。
// 编译：g++ -std=c++20 -O0 -I<repo>/include probe_a.cpp -o probe_a
#include <array>   // 垫片：arch_config.hpp 用了 std::array 但没 include <array>
#include <limits>  // 垫片：arch_config.hpp 用了 std::numeric_limits 但没 include <limits>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

// 垫片：arch_config.hpp:142 用了 kMicrosPerSecond 但全仓未定义（见报告 §2 编译失败记录）
constexpr long double kMicrosPerSecond = 1.0e6L;

// AscendC pipe_t 取值 —— 直接取自本仓 perf_sim/pipe_model_queue_impl.inl:122 的注释
// "PIPE_S=0, PIPE_V=1, PIPE_MTE1=2, PIPE_MTE2=3, PIPE_MTE3=4, PIPE_M=5, PIPE_ALL=6, PIPE_FIX=7"
constexpr int PIPE_S = 0;
constexpr int PIPE_V = 1;
constexpr int PIPE_MTE1 = 2;
constexpr int PIPE_MTE2 = 3;
constexpr int PIPE_MTE3 = 4;
constexpr int PIPE_M = 5;
constexpr int PIPE_ALL = 6;
constexpr int PIPE_FIX = 7;

struct half {
    uint16_t v;
};
using event_t = int;

#include <pto/costmodel/arch_config.hpp>
namespace ev = ::pto::mocker::evaluator;   // 垫片：arch_config.hpp 未提供该别名，但 core.hpp:77 直接用了 ev::
#include <pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp>
#include <pto/costmodel/a2a3/cce_costmodel/cce_costmodel_vector_compute.hpp>

using ::pto::mocker::BeginPtoInstr;
using ::pto::mocker::EndPtoInstr;
using ::pto::mocker::GetLastPtoInstrCycles;
using ::pto::mocker::IsPipeQueueEmpty;
using ::pto::mocker::evaluator::PipeKey;

static float g_dst[4096];
static float g_a[4096];
static float g_b[4096];

static uint64_t RunOnePair(int nVec, uint64_t* vecOnly, uint64_t* pairOnly)
{
    BeginPtoInstr("cell");
    for (int i = 0; i < nVec; ++i) {
        // 一条 fp32 向量 ALU 指令，repeat=1（≈ 一条 AIV 向量指令）
        vadd(g_dst, g_a, g_b, 1, 1, 1, 1, 8, 8, 8);
    }
    *vecOnly = GetLastPtoInstrCycles();
    set_flag(PIPE_V, PIPE_S, 0);
    wait_flag(PIPE_V, PIPE_S, 0);
    uint64_t total = GetLastPtoInstrCycles();
    *pairOnly = total - *vecOnly;
    EndPtoInstr();
    return total;
}

int main()
{
    printf("== pto-isa A2/A3 CCE costmodel, host-side probe ==\n");
    printf("kDefaultVectorHeadCycles = %llu, kDefaultVectorSlopeCycles = %llu, kDefaultVectorTailCycles = %llu\n",
           (unsigned long long)::kDefaultVectorHeadCycles, (unsigned long long)::kDefaultVectorSlopeCycles,
           (unsigned long long)::kDefaultVectorTailCycles);

    printf("\n-- [1] 空 cell 里只有一对 set_flag/wait_flag(V_S) --\n");
    {
        BeginPtoInstr("only_pair");
        set_flag(PIPE_V, PIPE_S, 0);
        wait_flag(PIPE_V, PIPE_S, 0);
        printf("   set_flag+wait_flag total_cycles = %llu\n", (unsigned long long)GetLastPtoInstrCycles());
        EndPtoInstr();
    }

    printf("\n-- [2] 在 V_S 前压入 N 条向量指令，看 wait_flag 记账是否随 N 变 --\n");
    printf("   %4s %10s %10s %10s %10s\n", "N", "vecCycles", "pairDelta", "total", "queueNonEmptyBeforeWait");
    for (int n : {0, 1, 2, 4, 8, 16, 32, 48, 63, 64, 128}) {
        // 先单独探一次“N 条向量指令后队列是否非空”
        BeginPtoInstr("q");
        for (int i = 0; i < n; ++i) vadd(g_dst, g_a, g_b, 1, 1, 1, 1, 8, 8, 8);
        bool nonEmpty = !IsPipeQueueEmpty(PipeKey::VECTOR);
        EndPtoInstr();
        uint64_t vec = 0, pair = 0;
        uint64_t total = RunOnePair(n, &vec, &pair);
        printf("   %4d %10llu %10llu %10llu %10d\n", n, (unsigned long long)vec, (unsigned long long)pair,
               (unsigned long long)total, (int)nonEmpty);
    }

    printf("\n-- [3] PipeBarrier<PIPE_V> 的二值开关（队列非空=16，空=0）--\n");
    for (int n : {0, 1, 8, 64}) {
        BeginPtoInstr("bar");
        for (int i = 0; i < n; ++i) vadd(g_dst, g_a, g_b, 1, 1, 1, 1, 8, 8, 8);
        uint64_t before = GetLastPtoInstrCycles();
        pto_costmodel_pipe_barrier(PIPE_V);
        uint64_t delta = GetLastPtoInstrCycles() - before;
        printf("   N=%3d  vecCycles=%llu  pipe_barrier(PIPE_V) charged = %llu\n", n, (unsigned long long)before,
               (unsigned long long)delta);
        EndPtoInstr();
    }

    printf("\n-- [4] 模型对“我们 n=16 形状”的同步账（48 对，[实测] 计数）--\n");
    {
        BeginPtoInstr("n16_model");
        uint64_t vecCycles = 0;
        for (int step = 0; step < 14; ++step) {   // 14 个扫程步
            for (int v = 0; v < 16; ++v) vadd(g_dst, g_a, g_b, 1, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_S, 0);
            wait_flag(PIPE_V, PIPE_S, 0);
            set_flag(PIPE_S, PIPE_V, 0);
            wait_flag(PIPE_S, PIPE_V, 0);
            set_flag(PIPE_V, PIPE_S, 0);
            wait_flag(PIPE_V, PIPE_S, 0);
        }
        vecCycles = GetLastPtoInstrCycles();
        // 纯向量部分：首条 8 拍（6+2），其后每条约 2 拍 ⇒ 每步 8 + 15*2 = 38 拍
        const uint64_t pureVec = (uint64_t)14 * (8 + 15 * 2);   // = 532
        const uint64_t syncPart = (uint64_t)3 * 14 * 2;         // = 84
        printf("   14 步 x (16 条向量 + 3 对同步) 的模型总拍 = %llu\n", (unsigned long long)vecCycles);
        printf("   纯向量部分 = %llu 拍（14 步 x (8 + 15x2) = 14 x 38）\n", (unsigned long long)pureVec);
        printf("   同步部分   = %llu 拍（3 对 x 14 步 x 2 拍）\n", (unsigned long long)syncPart);
        printf("   校验：纯向量 + 同步 = %llu（应等于总拍 %llu）\n",
               (unsigned long long)(pureVec + syncPart), (unsigned long long)vecCycles);
        if (vecCycles > 0) {
            printf("   同步占比   = %llu/%llu = %.1f%%（注：该占比来自模型 2 拍/条吞吐，"
                   "与真实 V_S 排空无关，不可作 P1 旁证）\n",
                   (unsigned long long)syncPart, (unsigned long long)vecCycles,
                   100.0 * (double)syncPart / (double)vecCycles);
        }
        EndPtoInstr();
    }

    printf("\n== done ==\n");
    return 0;
}
