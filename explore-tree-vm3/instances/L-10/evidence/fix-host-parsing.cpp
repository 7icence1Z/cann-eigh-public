// 逐字复刻 submit/code/op_host/linalg_lstsq.cpp 第 33-42 行（含类型/强转原样）
// 并对照：origin shape 求逻辑维 + storage shape 求 stride/batch 乘积 的修法
#include <cstdint>
#include <cstdio>
#include <vector>
#include <string>

struct Shape {
  std::vector<int64_t> d;
  int64_t GetDimNum() const { return (int64_t)d.size(); }
  int64_t GetDim(int64_t i) const { return d[(size_t)i]; }
  uint64_t GetShapeSize() const { uint64_t s = 1; for (auto v : d) s *= (uint64_t)v; return s; }
};

struct Out { uint32_t mm, nn, kk, bb; };

// ---- 原始实现（逐字，用 storage shape）----
static Out host_orig(const Shape &shapeA, const Shape &shapeB) {
    Out o{};
    int64_t dn = shapeA.GetDimNum();
    uint32_t mm = (dn >= 2) ? (uint32_t)shapeA.GetDim(dn - 2) : 1u;
    uint32_t nn = (dn >= 1) ? (uint32_t)shapeA.GetDim(dn - 1) : 1u;
    uint32_t bb = 1u;
    for (int64_t i = 0; i < dn - 2; ++i) { bb *= (uint32_t)shapeA.GetDim(i); }
    int64_t db = shapeB.GetDimNum();
    uint32_t kk = (db >= 1) ? (uint32_t)shapeB.GetDim(db - 1) : 1u;
    o.mm = mm; o.nn = nn; o.kk = kk; o.bb = bb; return o;
}

// ---- 修法：dim 数分支 + origin 求逻辑维 + storage 求 batch 乘积/stride ----
struct Fixed { uint32_t m, n, k; uint64_t batch; uint64_t rowStride, batchStride; bool ok; const char *err; };
static Fixed host_fixed(const Shape &oA, const Shape &sA, const Shape &oB, const Shape &sB) {
    Fixed f{0, 0, 0, 0, 0, 0, false, ""};
    const int64_t dn = oA.GetDimNum();
    if (dn < 2) { f.err = "A rank<2"; return f; }
    if (oB.GetDimNum() != dn) { f.err = "B rank != A rank"; return f; }
    // 逻辑维一律取 origin
    f.m = (uint32_t)oA.GetDim(dn - 2);
    f.n = (uint32_t)oA.GetDim(dn - 1);
    f.k = (uint32_t)oB.GetDim(dn - 1);
    uint64_t batch = 1;
    for (int64_t i = 0; i + 2 < dn; ++i) batch *= (uint64_t)oA.GetDim(i);
    // storage 的 batch 乘积 = 除最后两维外 storage 各维之积（吸收对齐 pad / 附加维）
    uint64_t sBatch = 1;
    const int64_t sdn = sA.GetDimNum();
    for (int64_t i = 0; i + 2 < sdn; ++i) sBatch *= (uint64_t)sA.GetDim(i);
    // 行/批 stride 一律取 storage（有 pad 时 DMA 必须走 storage）
    f.rowStride = (uint64_t)sA.GetDim(sdn - 1);
    f.batchStride = sA.GetShapeSize() / (sBatch == 0 ? 1 : sBatch);
    f.batch = sBatch;   // 物理 batch 以 storage 为准
    if (batch != sBatch) { f.err = "origin/storage batch mismatch"; return f; }
    if (batch == 0 || batch > 32) { f.err = "batch out of [1,32]"; return f; }
    if (oA.GetDim(dn - 2) != oB.GetDim(dn - 2)) { f.err = "row mismatch A/B"; return f; }
    f.ok = true; return f;
}

int main() {
    struct Case { const char *name; Shape oA, sA, oB, sB; };
    std::vector<Case> cs = {
        {"C1 (m,n)      A=[512,256]        B=[512,8]",            {{512,256}}, {{512,256}}, {{512,8}}, {{512,8}}},
        {"C2 (b,m,n)    A=[3,512,256]      B=[3,512,8]",          {{3,512,256}}, {{3,512,256}}, {{3,512,8}}, {{3,512,8}}},
        {"C3 (m,n,1)    A=[512,256,1]      B=[512,8,1]",          {{512,256,1}}, {{512,256,1}}, {{512,8,1}}, {{512,8,1}}},
        {"C4 (b,m,1) n=1 真边界 A=[3,64,1] B=[3,64,1]",           {{3,64,1}}, {{3,64,1}}, {{3,64,1}}, {{3,64,1}}},
        {"C5 (1,b,m,n)  A=[1,3,512,256]    B=[1,3,512,8]",        {{1,3,512,256}}, {{1,3,512,256}}, {{1,3,512,8}}, {{1,3,512,8}}},
        // storage 被 pad：ND 正常不发生，仅作为 GetStorageShape 风险对照
        {"C6 storage n 被 pad 264 A=[3,512,264]",                 {{3,512,256}}, {{3,512,264}}, {{3,512,8}}, {{3,512,264}}},
        {"C7 storage 多一维 [3,512,256,8] (pad) ",                {{3,512,256}}, {{3,512,256,8}}, {{3,512,8}}, {{3,512,8}}},
    };
    for (auto &c : cs) {
        Out o = host_orig(c.sA, c.sB);          // 现实现读 storage
        Fixed f = host_fixed(c.oA, c.sA, c.oB, c.sB);
        printf("%-40s | orig(m,n,k,batch)=%u,%u,%u,%u | fixed=%s m=%u n=%u k=%u batch=%llu rowStride=%llu batchStride=%llu %s\n",
               c.name, o.mm, o.nn, o.kk, o.bb, f.ok ? "ok" : "ERR", f.m, f.n, f.k,
               (unsigned long long)f.batch, (unsigned long long)f.rowStride,
               (unsigned long long)f.batchStride, f.err);
    }
    return 0;
}
