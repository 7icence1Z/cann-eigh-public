#!/usr/bin/env python3
# L-07 workspace 毒化实验：给 /tmp 副本的 harness 加两个开关
#   --ws-poison=<C整型字面量>  把 workspace 全部 float 预填成该 bit pattern（默认 0 = 原行为）
#   --dump=<path>             把 solution/residuals 以 %a（十六进制浮点）逐元素导出，便于 cmp 位级对拍
# 目的：workspace 的 [m, mMp) 尾部（m=33 时 7 个 float）在 kernel 里从未被写；若回代真的读了尾部，
#       预填 NaN 会让 solution 变成 NaN ⇒ 与零填充跑出的 dump 不位等。位等 ⇒ 尾部不参与计算。
SRC = "/tmp/vm3-L-07/work/local/cpu_sim/cpu_sim_main.cpp"
DST = "/tmp/vm3-L-07/poison/local/cpu_sim/cpu_sim_main.cpp"

s = open(SRC, encoding="utf-8").read()


def rep1(old, new):
    global s
    assert s.count(old) == 1, "anchor not unique: " + old[:70]
    s = s.replace(old, new)


# 1) Args 增加两个字段
rep1(
    '    std::string mode = "aiv";\n    bool quiet = false;\n',
    '    std::string mode = "aiv";\n    bool quiet = false;\n'
    '    uint32_t ws_poison_bits = 0;   // L-07: workspace 预填 bit pattern\n'
    '    std::string dump;              // L-07: solution/residuals 位级 dump 路径\n',
)

# 2) 参数解析
rep1(
    '        else if (s == "--quiet") a.quiet = true;\n',
    '        else if (s == "--quiet") a.quiet = true;\n'
    '        else if (s.rfind("--ws-poison=", 0) == 0) a.ws_poison_bits = (uint32_t)std::strtoul(s.c_str() + 12, nullptr, 0);\n'
    '        else if (s.rfind("--dump=", 0) == 0) a.dump = s.c_str() + 7;\n',
)

# 3) 毒化函数 + 两处 memset 后调用（首次 + 每次 attempt）
rep1(
    '    std::memset(wsGM, 0, wsBytes);\n\n    double ms = 0.0;\n',
    '    std::memset(wsGM, 0, wsBytes);\n'
    '    auto poison_ws = [&]() {\n'
    '        if (a.ws_poison_bits == 0) return;\n'
    '        float* wp = (float*)wsGM;\n'
    '        const size_t nf = wsBytes / sizeof(float);\n'
    '        uint32_t bits = a.ws_poison_bits;\n'
    '        float pv;\n'
    '        std::memcpy(&pv, &bits, 4);\n'
    '        for (size_t q = 0; q < nf; ++q) wp[q] = pv;\n'
    '    };\n'
    '    poison_ws();\n\n    double ms = 0.0;\n',
)
rep1(
    '            std::memset(wsGM, 0, wsBytes);\n        }\n',
    '            std::memset(wsGM, 0, wsBytes);\n            poison_ws();\n        }\n',
)

# 4) attempt 输出处加 dump（在 result 行之前）
rep1(
    '        const bool ok = (bad_sol == 0) && (bad_res == 0);\n',
    '        if (!a.dump.empty()) {\n'
    '            FILE* fp = std::fopen(a.dump.c_str(), "w");\n'
    '            if (fp) {\n'
    '                std::fprintf(fp, "# m=%u n=%u k=%u batch=%u seed=%llu ws_poison=0x%08x\\n",\n'
    '                             a.m, a.n, a.k, a.batch, (unsigned long long)a.seed, a.ws_poison_bits);\n'
    '                for (size_t q = 0; q < Xf.size(); ++q) std::fprintf(fp, "sol[%zu]=%a\\n", q, (double)Xf[q]);\n'
    '                for (size_t q = 0; q < (size_t)a.batch * rPer; ++q) std::fprintf(fp, "res[%zu]=%a\\n", q, (double)Rf[q]);\n'
    '                std::fclose(fp);\n'
    '                std::printf("[dump] %s  (%zu sol + %zu res)\\n", a.dump.c_str(), Xf.size(), (size_t)a.batch * rPer);\n'
    '            }\n'
    '        }\n'
    '        const bool ok = (bad_sol == 0) && (bad_res == 0);\n',
)

open(DST, "w", encoding="utf-8").write(s)
print("patched ->", DST)
