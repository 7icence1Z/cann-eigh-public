#!/usr/bin/env python3
"""VP-507: 给 cpu_sim harness 的 /tmp 副本加 --dump=<path>，落 solution/residuals
   以及 fp64 golden 的逐元素值（%a 十六进制浮点，位级无损），供 J4 逐元素对拍。
   参考 instances/L-07/evidence/patch_cpu_sim_harness.py 的做法；只改 /tmp 副本。"""
SRC = "/tmp/vm3-VP-507-dump/h/local/cpu_sim/cpu_sim_main.cpp"
DST = SRC
s = open(SRC, encoding="utf-8").read()


def rep1(old, new):
    global s
    assert s.count(old) == 1, "anchor not unique: " + old[:70]
    s = s.replace(old, new)


rep1('    std::string mode = "aiv";\n    bool quiet = false;\n',
     '    std::string mode = "aiv";\n    bool quiet = false;\n'
     '    std::string dump;   // VP-507: 逐元素 dump 路径\n')

rep1('        else if (s == "--quiet") a.quiet = true;\n',
     '        else if (s == "--quiet") a.quiet = true;\n'
     '        else if (s.rfind("--dump=", 0) == 0) a.dump = s.c_str() + 7;\n')

rep1('        const bool ok = (bad_sol == 0) && (bad_res == 0);\n',
     '        if (!a.dump.empty()) {\n'
     '            FILE* fp = std::fopen(a.dump.c_str(), "w");\n'
     '            if (fp) {\n'
     '                std::fprintf(fp, "# m=%u n=%u k=%u batch=%u seed=%llu\\n",\n'
     '                             a.m, a.n, a.k, a.batch, (unsigned long long)a.seed);\n'
     '                std::fprintf(fp, "# sPer=%zu rPer=%zu\\n", sPer, rPer);\n'
     '                for (size_t q = 0; q < Xf.size(); ++q)\n'
     '                    std::fprintf(fp, "sol[%zu] got=%a want=%a\\n", q, (double)Xf[q], Xgold[q]);\n'
     '                for (size_t q = 0; q < Xf.size(); ++q) {\n'
     '                    const double e = std::fabs((double)Xf[q] - Xgold[q]);\n'
     '                    const double l = ATOL + RTOL * std::fabs(Xgold[q]);\n'
     '                    std::fprintf(fp, "err[%zu] err=%.17g lim=%.17g ratio=%.17g\\n", q, e, l, e / l);\n'
     '                }\n'
     '                for (uint32_t bb = 0; bb < a.batch; ++bb)\n'
     '                    for (uint32_t cc = 0; cc < a.k; ++cc)\n'
     '                        std::fprintf(fp, "res[%u] got=%a want=%a\\n", bb * a.k + cc,\n'
     '                                     (double)Rf[(size_t)bb * rPer + cc], Rgold[(size_t)bb * rPer + cc]);\n'
     '                std::fclose(fp);\n'
     '                std::printf("[dump] %s (%zu sol)\\n", a.dump.c_str(), Xf.size());\n'
     '            }\n'
     '        }\n'
     '        const bool ok = (bad_sol == 0) && (bad_res == 0);\n')

open(DST, "w", encoding="utf-8").write(s)
print("patched ->", DST)
