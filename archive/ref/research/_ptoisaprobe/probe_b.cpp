// probe_b.cpp — 在纯 PC 上跑 pto-isa 的 perf_sim **时间轴**模拟器（RunPipeline），
// 看它能否给出“Scalar 卡在 WAIT_FLAG(V_S) 上等 Vector 排空”的拍数。
// 编译：g++ -std=c++20 -O0 -I<repo>/include probe_b.cpp -o probe_b
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

constexpr long double kMicrosPerSecond = 1.0e6L;

constexpr int PIPE_S = 0;
constexpr int PIPE_V = 1;
constexpr int PIPE_MTE1 = 2;
constexpr int PIPE_MTE2 = 3;
constexpr int PIPE_MTE3 = 4;
constexpr int PIPE_M = 5;
constexpr int PIPE_ALL = 6;
constexpr int PIPE_FIX = 7;

#include <pto/costmodel/perf_sim/pipe_model.hpp>

using namespace pto::perf_sim;

static void RecInstr(const char* op, PipeStage st, uint64_t cycles)
{
    InstrRecord r;
    r.opcode = op;
    r.dtype = "fp32";
    r.rows = 1;
    r.cols = 64;
    r.estimated_cycles = cycles;
    r.stage = st;
    PtoRecorder::Record(r);
}

struct Probe {
    uint64_t total = 0;
    uint64_t scalarBlockedAtWait = 0;
    uint64_t scalarBusy = 0;
    uint64_t vecBusy = 0;
};

// 记录一段“扫程步”：nVec 条向量指令 → set_flag(V,S) → 标量干活 → wait_flag(V,S) → 标量干活
static Probe RunCell(int nVec, uint64_t vecCyclesEach, int nScalarBefore, int nScalarAfter, bool dump)
{
    PtoRecorder::Clear();
    SyncRecorder::Clear();

    for (int i = 0; i < nVec; ++i) RecInstr("vadd", PipeStage::Vector, vecCyclesEach);
    SyncRecorder::Signal(0, PIPE_V, PIPE_S);          // set_flag<HardEvent::V_S>
    for (int i = 0; i < nScalarBefore; ++i) RecInstr("s_op", PipeStage::Scalar, 1);
    SyncRecorder::Wait(0, PIPE_V, PIPE_S);            // wait_flag<HardEvent::V_S>
    for (int i = 0; i < nScalarAfter; ++i) RecInstr("s_op2", PipeStage::Scalar, 1);

    PipeTimeline tl = RunPipeline();

    Probe p;
    p.total = tl.total_cycles;
    // 按 pipe 分桶，求 scalar 队列上的空闲/阻塞间隙
    std::vector<const PipeEvent*> scal, vec;
    for (auto& e : tl.events) {
        if (e.pipe_label == "Scalar") scal.push_back(&e);
        if (e.pipe_label == "VEC") vec.push_back(&e);
    }
    uint64_t prevEnd = 0;
    for (auto* e : scal) {
        if (e->start_cycle > prevEnd) {
            // 这段间隙就是 scalar 被挡住的时间
            if (e->name.rfind("WAIT(", 0) == 0)
                p.scalarBlockedAtWait += e->start_cycle - prevEnd;
        }
        p.scalarBusy += e->duration;
        prevEnd = e->end_cycle;
    }
    for (auto* e : vec) p.vecBusy += e->duration;

    if (dump) {
        printf("   事件表（total=%llu）：\n", (unsigned long long)tl.total_cycles);
        for (auto& e : tl.events) {
            printf("     %-8s %-16s start=%4llu end=%4llu dur=%llu%s\n", e.pipe_label.c_str(), e.name.c_str(),
                   (unsigned long long)e.start_cycle, (unsigned long long)e.end_cycle, (unsigned long long)e.duration,
                   e.is_sync ? "  [sync]" : "");
        }
    }
    return p;
}

int main()
{
    printf("== pto-isa perf_sim 时间轴（RunPipeline）在 PC 上的探针 ==\n");
    printf("注：本程序用 perf_sim 的通用时间轴，向量指令的 estimated_cycles 由外部给定，\n");
    printf("    以便单独观察“WAIT_FLAG 阻塞时间是否随在飞向量指令数变化”。\n");

    printf("\n-- [1] 单条 fp32 向量指令记 2 拍（模型吞吐口径），N 条在 V_S 前 --\n");
    printf("   %4s %10s %12s %12s %12s\n", "N", "total", "vecBusy", "scalarBusy", "scalarWaitAtVS");
    for (int n : {0, 1, 2, 4, 8, 16, 32, 63, 64, 128}) {
        Probe p = RunCell(n, 2, 2, 2, false);
        printf("   %4d %10llu %12llu %12llu %12llu\n", n, (unsigned long long)p.total,
               (unsigned long long)p.vecBusy, (unsigned long long)p.scalarBusy,
               (unsigned long long)p.scalarBlockedAtWait);
    }

    printf("\n-- [2] 同上，但每条向量指令记 16 拍（项目假设的单条成本）--\n");
    printf("   %4s %10s %12s %12s %12s\n", "N", "total", "vecBusy", "scalarBusy", "scalarWaitAtVS");
    for (int n : {0, 1, 2, 4, 8, 16, 32, 63, 64}) {
        Probe p = RunCell(n, 16, 2, 2, false);
        printf("   %4d %10llu %12llu %12llu %12llu\n", n, (unsigned long long)p.total,
               (unsigned long long)p.vecBusy, (unsigned long long)p.scalarBusy,
               (unsigned long long)p.scalarBlockedAtWait);
    }

    printf("\n-- [3] N=4, 每条 16 拍 的完整事件表 --\n");
    RunCell(4, 16, 2, 2, true);

    printf("\n-- [4] 三个扫程步串联（N=16, 每条 16 拍），看 scalar 累计等待 --\n");
    {
        PtoRecorder::Clear();
        SyncRecorder::Clear();
        for (int step = 0; step < 3; ++step) {
            for (int i = 0; i < 16; ++i) RecInstr("vadd", PipeStage::Vector, 16);
            SyncRecorder::Signal(0, PIPE_V, PIPE_S);
            for (int i = 0; i < 4; ++i) RecInstr("s_op", PipeStage::Scalar, 1);
            SyncRecorder::Wait(0, PIPE_V, PIPE_S);
            for (int i = 0; i < 4; ++i) RecInstr("s_op2", PipeStage::Scalar, 1);
        }
        PipeTimeline tl = RunPipeline();
        printf("   3 步 total = %llu\n", (unsigned long long)tl.total_cycles);
        uint64_t prevEnd = 0, blocked = 0, busy = 0;
        for (auto& e : tl.events) {
            if (e.pipe_label != "Scalar") continue;
            if (e.start_cycle > prevEnd && e.name.rfind("WAIT(", 0) == 0) blocked += e.start_cycle - prevEnd;
            busy += e.duration;
            prevEnd = e.end_cycle;
        }
        printf("   scalar busy=%llu, scalar 卡在 WAIT(V_S) 上的合计 = %llu\n", (unsigned long long)busy,
               (unsigned long long)blocked);
    }

    printf("\n== done ==\n");
    return 0;
}
