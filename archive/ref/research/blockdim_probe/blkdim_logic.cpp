// W571y-BLOCKDIM 施工图 · §2 代码逻辑的独立复刻 + 表驱动自检
//
// 目的：在没有 CANN 头文件的 PC 上，**逐字**编译施工图 H1–H4 那段代码，证明三件事：
//   (a) 语法/类型正确（SetBlockDim 取 uint32_t，无隐式窄化告警）；
//   (b) n = 65..200 **不动**（恒等于 num_cores_aiv）；n = 201..256 **不动**（恒等于 num_cores_aiv/2）；
//   (c) n = 1..64 恒等于 min(max(batch,1), num_cores_aiv/2)。
//
// 编译：g++ -O2 -std=c++17 -Wall -Wextra blkdim_logic.cpp -o blkdim_logic.exe
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct TilingStub { uint32_t n; uint32_t batch; };

struct CtxStub {
    uint32_t blk    = 0;
    int      sched  = -1;
    void SetBlockDim(uint32_t b) { blk = b; }
    void SetScheduleMode(int m)  { sched = m; }
};

static int32_t num_cores_aiv = 40;   // 910B：GetCoreNumAiv() = 40（§7.84.1 反推）

// ===== ↓↓↓ 下面这段与施工图 op_host/linalg_eigh.cpp :136-155 **逐字相同** ↓↓↓ =====
//   唯一差别：`context->SetBlockDim(...)` 写成 `ctx.SetBlockDim(...)`（换了接收者名字）。
static void ApplyTiling(CtxStub& ctx, const TilingStub* tiling) {
#if defined(EIGH_N200_BLOCKDIM20)
    const bool parWide = false;
#else
    const bool parWide = (tiling->n > 64 && tiling->n <= 200);
#endif
    // [W571y-BD] blockDim = min(batch, num_cores_aiv/2)，**只对 n = 1..64**
    uint32_t blkDim = static_cast<uint32_t>(num_cores_aiv / 2);
    if (tiling->n >= 1u && tiling->n <= 64u) {
        const uint32_t halfBlk = static_cast<uint32_t>(num_cores_aiv / 2);
        const uint32_t bWant   = (tiling->batch > 0u) ? tiling->batch : 1u;
        blkDim = (bWant < halfBlk) ? bWant : halfBlk;
#if defined(EIGH_BD_FLOOR2)
        if (blkDim < 2u) blkDim = 2u;     // 施工图 §4.5 的降级式（默认**不**编进来）
#endif
    }
    ctx.SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv) : blkDim);
    if (parWide) {
        ctx.SetScheduleMode(1);
    }
}
// ===== ↑↑↑ 施工图代码结束 ↑↑↑ =====

// 基线（改前 :136-145）的复刻，用作差分对照
static void ApplyBaseline(CtxStub& ctx, const TilingStub* tiling) {
    (void)tiling;   // -DEIGH_N200_BLOCKDIM20 下 parWide 是常量 false，用不到它
#if defined(EIGH_N200_BLOCKDIM20)
    const bool parWide = false;
#else
    const bool parWide = (tiling->n > 64 && tiling->n <= 200);
#endif
    ctx.SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv)
                            : static_cast<uint32_t>(num_cores_aiv / 2));
    if (parWide) {
        ctx.SetScheduleMode(1);
    }
}

int main() {
    int fails = 0;
    const uint32_t Ns[] = {0u, 1u, 2u, 3u, 8u, 15u, 16u, 24u, 40u, 50u, 56u, 63u, 64u,
                           65u, 66u, 100u, 128u, 199u, 200u, 201u, 256u, 300u};
    const uint32_t Bs[] = {0u, 1u, 2u, 3u, 4u, 5u, 19u, 20u, 21u, 40u, 64u, 1000u};

    std::printf("%4s %6s | %8s %8s | %s\n", "n", "batch", "改前", "改后", "判定");
    for (uint32_t n : Ns) {
        for (uint32_t b : Bs) {
            TilingStub t{n, b};
            CtxStub c0, c1;
            ApplyBaseline(c0, &t);
            ApplyTiling(c1, &t);

            // 期望值（与实现无关地独立算一遍）：
            //   n = 1..64  ⇒ min(max(batch,1), num_cores_aiv/2)
            //   其余一切 n  ⇒ **必须与改前逐值相同**（这就是「门」的硬要求；
            //                 在 -DEIGH_N200_BLOCKDIM20 下也是同一条判据）
            uint32_t want;
            if (n >= 1u && n <= 64u) {
                uint32_t bb = (b > 0u) ? b : 1u;
                want = (bb < 20u) ? bb : 20u;
#if defined(EIGH_BD_FLOOR2)
                if (want < 2u) want = 2u;
#endif
            } else {
                want = c0.blk;                        // 不动
            }
            const bool ok = (c1.blk == want);
            // sched 必须与改前一致：只有 n=65..200 打开
            const bool okSched = (c1.sched == c0.sched);
            if (!ok || !okSched) ++fails;
            std::printf("%4u %6u | %8u %8u | %s%s\n", n, b, c0.blk, c1.blk,
                        ok ? "OK" : "FAIL(want)", okSched ? "" : " FAIL(sched)");
        }
    }
    std::printf("\n失败项 = %d\n", fails);
    return fails == 0 ? 0 : 1;
}
