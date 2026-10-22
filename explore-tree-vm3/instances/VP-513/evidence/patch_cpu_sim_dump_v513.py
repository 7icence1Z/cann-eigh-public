#!/usr/bin/env python3
"""VP-513: 给 cpu_sim harness 的 /tmp 副本加 --dump=<path>，落 solution/residuals
   的 %a（十六进制浮点，位级无损）逐元素值，供 J5 逐位对拍。

与 VP-507 的 evidence/patch_cpu_sim_dump.py 同一套 anchor（--dump 选项 + dump 落盘），
差别只有两处：
  1) SRC/DST 指向 VP-513 自己的 /tmp 副本（不改项目树）；
  2) 因为本实例 J5 只要求「变体 vs 基线」逐位相等，dump 里保留 golden 列以便定位。

用法：python3 patch_cpu_sim_dump_v513.py
"""
SRC = "/tmp/vm3-VP-513-dump/h/cpu_sim/cpu_sim_main.cpp"
DST = SRC
s = open(SRC, encoding="utf-8").read()


def rep1(old, new):
    global s
    assert s.count(old) == 1, "anchor not unique: " + old[:70]
    s = s.replace(old, new)


rep1('    std::string mode = "aiv";\n    bool quiet = false;\n',
     '    std::string mode = "aiv";\n    bool quiet = false;\n'
     '    std::string dump;   // VP-513: 逐元素 dump 路径\n')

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
     '                for (uint32_t bb = 0; bb < a.batch; ++bb)\n'
     '                    for (uint32_t cc = 0; cc < a.k; ++cc)\n'
     '                        std::fprintf(fp, "res[%u] got=%a want=%a\\n", bb * a.k + cc,\n'
     '                                     (double)Rf[(size_t)bb * a.k + cc], Rgold[(size_t)bb * a.k + cc]);\n'
     '                std::fclose(fp);\n'
     '                std::printf("[dump] %s (%zu sol)\\n", a.dump.c_str(), Xf.size());\n'
     '            }\n'
     '        }\n'
     '        const bool ok = (bad_sol == 0) && (bad_res == 0);\n')

open(DST, "w", encoding="utf-8").write(s)
print("patched ->", DST)
