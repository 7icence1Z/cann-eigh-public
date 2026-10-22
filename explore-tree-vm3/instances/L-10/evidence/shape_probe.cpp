// 逐字复刻 submit/code/op_host/linalg_lstsq.cpp 第 40-53 行（含类型/强转原样）
#include <cstdint>
#include <cstdio>
#include <vector>
#include <string>

struct Shape { std::vector<int64_t> d;
  int64_t GetDimNum() const { return (int64_t)d.size(); }
  int64_t GetDim(int64_t i) const { return d[(size_t)i]; } };

struct Out { uint32_t mm, nn, kk, bb; };

// ---- 原始实现（逐字）----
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

// ---- 修法（origin shape 求逻辑维 + 一致性校验 + uint64 乘积）----
static bool host_fixed(const Shape &A, const Shape &B, Out &o, std::string &err) {
    const int64_t dn = A.GetDimNum();
    if (dn < 2) { err = "A rank<2 unsupported"; return false; }
    const int64_t db = B.GetDimNum();
    if (db != dn) { err = "B rank != A rank"; return false; }
    uint64_t bb = 1;
    for (int64_t i = 0; i + 2 < dn; ++i) bb *= (uint64_t)A.GetDim(i);
    uint64_t bB = 1;
    for (int64_t i = 0; i + 2 < db; ++i) bB *= (uint64_t)B.GetDim(i);
    if (bb != bB) { err = "batch mismatch A/B"; return false; }
    if (bb == 0 || bb > 32) { err = "batch out of range [1,32]"; return false; }
    if (A.GetDim(dn - 2) != B.GetDim(db - 2)) { err = "row mismatch A/B"; return false; }
    o.bb = (uint32_t)bb; o.mm = (uint32_t)A.GetDim(dn - 2); o.nn = (uint32_t)A.GetDim(dn - 1);
    o.kk = (uint32_t)B.GetDim(db - 1);
    return true;
}

int main() {
    struct Case { const char *name; std::vector<int64_t> a, b; };
    Case cs[] = {
        {"(m,n)          A=[512,256]   B=[512,8]",   {512,256}, {512,8}},
        {"(b,m,n)        A=[3,512,256] B=[3,512,8]", {3,512,256}, {3,512,8}},
        {"(m,n,1)        A=[512,256,1] B=[512,8,1]", {512,256,1}, {512,8,1}},
        {"(b,m,1)真实n=1 A=[3,64,1]    B=[3,64,1]",  {3,64,1}, {3,64,1}},
        {"(1,b,m,n)      A=[1,3,512,256] B=[1,3,512,8]", {1,3,512,256}, {1,3,512,8}},
    };
    for (auto &c : cs) {
        Shape A{c.a}, B{c.b};
        Out o = host_orig(A, B);
        Out f{}; std::string err; bool ok = host_fixed(A, B, f, err);
        printf("%-42s orig: m=%u n=%u k=%u batch=%u | fixed(%s): m=%u n=%u k=%u batch=%u %s\n",
               c.name, o.mm, o.nn, o.kk, o.bb, ok ? "ok" : "ERR",
               f.mm, f.nn, f.kk, f.bb, ok ? "" : err.c_str());
    }
    printf("\n--- doc expectation (A [..., m, n]) ---\n");
    printf("(m,n)          -> batch=1   m=512 n=256\n");
    printf("(b,m,n)        -> batch=3   m=512 n=256\n");
    printf("(m,n,1) per doc -> batch=512 m=256 n=1   (batch>32, outside doc bound)\n");
    return 0;
}
