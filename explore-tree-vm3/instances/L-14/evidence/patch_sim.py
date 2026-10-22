#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对 /tmp 副本的 cpu_sim_main.cpp 打补丁（只作用于 /tmp/vm3-L-14，不动项目树）：
  1) --res-sentinel=1 : rGM 预填 NaN 哨兵，跑后按位检查是否被写过（m==n 时应 0 改动）
  2) --res-null=1     : residuals 传 nullptr（模拟"空张量"），验证 Init 不解引用
  3) --case-raw=PREFIX: 从 PREFIX.A.f32 / PREFIX.B.f32 读入 A/B（行主序 f32），用于与 numpy 对拍
  4) --sol-out=FILE   : 把 solution 写成 f32（行主序 n*k）供 numpy 比对
"""
import pathlib, sys

p = pathlib.Path("/tmp/vm3-L-14/lstsq/local/cpu_sim/cpu_sim_main.cpp")
s = p.read_text()

edits = []

def sub(old, new, tag):
    global s
    n = s.count(old)
    assert n == 1, f"[{tag}] 命中 {n} 次，需要唯一"
    s = s.replace(old, new)
    edits.append(tag)

# 1) Args 字段
sub("""    std::string mode = "aiv";
    bool quiet = false;
};""",
"""    std::string mode = "aiv";
    bool quiet = false;
    // ---- L-14 探针（只改 /tmp 副本，用于 residuals 写入行为取证）----
    bool resSentinel = false;   // rGM 预填 NaN，跑后按位核对是否被写
    bool resNull = false;       // residuals 传 nullptr（模拟 m==n 的空张量输出）
    std::string caseRaw;        // 从 <prefix>.A.f32 / <prefix>.B.f32 读输入
    std::string solOut;         // 把 solution 落盘，供 numpy 对拍
};

// 用同一个 NaN 位模式填/比，避免 NaN!=NaN 的语义干扰
constexpr uint32_t SENTINEL_BITS = 0x7fc00000u;
inline float SentinelF() { float f; std::memcpy(&f, &SENTINEL_BITS, 4); return f; }
inline void ResFill(GM_ADDR gm, size_t nflt, bool sentinel) {
    if (!gm) return;
    if (!sentinel) { std::memset(gm, 0, nflt * sizeof(float)); return; }
    const float v = SentinelF();
    float* p = (float*)gm;
    for (size_t i = 0; i < nflt; ++i) p[i] = v;
}""", "args")

# 2) 参数解析
sub("""        else if (s == "--quiet") a.quiet = true;""",
"""        else if (s == "--quiet") a.quiet = true;
        else if (s == "--res-sentinel=1") a.resSentinel = true;
        else if (s == "--res-null=1") a.resNull = true;
        else if (s.rfind("--case-raw=", 0) == 0) a.caseRaw = s.c_str() + 11;
        else if (s.rfind("--sol-out=", 0) == 0) a.solOut = s.c_str() + 10;""", "parse")

# 3) cfg 打印
sub("""    std::printf("[cfg] m=%u n=%u k=%u batch=%u cores=%u cond=%.0f mode=%s\\n",
                a.m, a.n, a.k, a.batch, cores, a.cond, a.mode.c_str());""",
"""    std::printf("[cfg] m=%u n=%u k=%u batch=%u cores=%u cond=%.0f mode=%s res_sentinel=%d res_null=%d raw=%s\\n",
                a.m, a.n, a.k, a.batch, cores, a.cond, a.mode.c_str(),
                (int)a.resSentinel, (int)a.resNull, a.caseRaw.c_str());""", "cfg")

# 4) 造数据：支持从 raw 文件读 A/B
sub("""        std::vector<double> A((size_t)aPer), B((size_t)bPer);
        MakeMatrix(rng, a.m, a.n, a.cond, A);
        for (auto& x : B) x = rng.sym();""",
"""        std::vector<double> A((size_t)aPer), B((size_t)bPer);
        if (!a.caseRaw.empty()) {
            // 行主序 f32：[A: batch*m*n][B: batch*m*k]
            std::string fa = a.caseRaw + ".A.f32", fb = a.caseRaw + ".B.f32";
            FILE* fA = std::fopen(fa.c_str(), "rb");
            FILE* fB = std::fopen(fb.c_str(), "rb");
            if (!fA || !fB) { std::printf("[error] 打不开 %s / %s\\n", fa.c_str(), fb.c_str()); return 2; }
            std::vector<float> Abuf((size_t)aPer), Bbuf((size_t)bPer);
            if (std::fread(Abuf.data(), sizeof(float), Abuf.size(), fA) != Abuf.size() ||
                std::fread(Bbuf.data(), sizeof(float), Bbuf.size(), fB) != Bbuf.size()) {
                std::printf("[error] raw 文件长度不符（需 m*n=%zu / m*k=%zu）\\n", aPer, bPer); return 2;
            }
            std::fclose(fA); std::fclose(fB);
            for (size_t q = 0; q < aPer; ++q) A[q] = (double)Abuf[q];
            for (size_t q = 0; q < bPer; ++q) B[q] = (double)Bbuf[q];
        } else {
            MakeMatrix(rng, a.m, a.n, a.cond, A);
            for (auto& x : B) x = rng.sym();
        }""", "raw-in")

# 5) rGM 分配（可空）
sub("""    GM_ADDR rGM = (GM_ADDR)AscendC::GmAlloc((size_t)(a.batch * rPer + 8) * sizeof(float));""",
"""    const size_t rN = (size_t)(a.batch * rPer + 8);
    GM_ADDR rGM = a.resNull ? (GM_ADDR)nullptr
                            : (GM_ADDR)AscendC::GmAlloc(rN * sizeof(float));""", "rgm-alloc")

sub("""    if (!aGM || !bGM || !sGM || !rGM || !wGM || !wsGM) { std::printf("[error] GmAlloc 失败\\n"); return 2; }""",
"""    if (!aGM || !bGM || !sGM || (!rGM && !a.resNull) || !wGM || !wsGM) {
        std::printf("[error] GmAlloc 失败\\n"); return 2;
    }""", "null-check")

# 6) 初始 memset
sub("""    std::memset(rGM, 0, (size_t)(a.batch * rPer + 8) * sizeof(float));
    std::memcpy(wGM, &td, sizeof(td));""",
"""    ResFill(rGM, rN, a.resSentinel);
    std::memcpy(wGM, &td, sizeof(td));""", "memset-init")

# 7) 重试内 memset
sub("""            std::memset(rGM, 0, (size_t)(a.batch * rPer + 8) * sizeof(float));""",
"""            ResFill(rGM, rN, a.resSentinel);""", "memset-retry")

# 8) 读回 Rf（可为空）
sub("""        std::memcpy(Rf.data(), rGM, Rf.size() * sizeof(float));""",
"""        if (rGM) std::memcpy(Rf.data(), rGM, Rf.size() * sizeof(float));""", "read-rf")

# 9) 哨兵守卫 + sol-out，插在 worst_sol 声明前
sub("""        double worst_sol = 0.0, worst_res = 0.0;""",
"""        if (a.resSentinel) {
            const float* rp = (const float*)rGM;
            const uint32_t want = SENTINEL_BITS;
            size_t changed = 0;
            for (size_t q = 0; q < rN; ++q) {
                uint32_t got; std::memcpy(&got, &rp[q], 4);
                if (got != want) ++changed;
            }
            std::printf("[res-guard] m=%u n=%u branch=%s checked=%zu changed=%zu => %s\\n",
                        a.m, a.n, (a.m > a.n) ? "m>n" : "m==n", rN, changed,
                        (changed == 0) ? "RES_UNTOUCHED" : "RES_WRITTEN");
        }
        if (!a.solOut.empty()) {
            FILE* fs = std::fopen(a.solOut.c_str(), "wb");
            if (!fs) { std::printf("[error] 无法写 %s\\n", a.solOut.c_str()); return 2; }
            std::fwrite(Xf.data(), sizeof(float), Xf.size(), fs);
            std::fclose(fs);
            std::printf("[sol-out] %s (%zu floats)\\n", a.solOut.c_str(), Xf.size());
        }

        double worst_sol = 0.0, worst_res = 0.0;""", "guard")

p.write_text(s)
print("patched OK:", ", ".join(edits))
