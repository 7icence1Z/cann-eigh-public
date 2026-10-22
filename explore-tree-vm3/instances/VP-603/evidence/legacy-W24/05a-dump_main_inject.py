src = "/home/wzh/go/cannjudge/lstsq/local/cpu_sim/cpu_sim_main.cpp"
dst = "/tmp/vm3-VP-603-dump_main.cpp"
s = open(src, encoding="utf-8").read()
anchor = """        std::memcpy(Xf.data(), sGM, Xf.size() * sizeof(float));
        std::memcpy(Rf.data(), rGM, Rf.size() * sizeof(float));
"""
assert s.count(anchor) == 1
inject = anchor + """        // W24-V603: 逐位 dump（solution 全量 + residuals）到 VP_DUMP 指定的二进制文件
        if (const char* dp = std::getenv("VP_DUMP")) {
            if (FILE* f = std::fopen(dp, "wb")) {
                std::fwrite(sGM, 1, (size_t)a.batch * sPer * sizeof(float), f);
                std::fwrite(rGM, 1, (size_t)a.batch * rPer * sizeof(float), f);
                std::fclose(f);
                std::printf("[dump] wrote %s attempt=%d reason=%s\\n", dp, attempt + 1,
                            std::getenv("VP_DUMP_REASON") ? std::getenv("VP_DUMP_REASON") : "");
            }
        }
"""
s = s.replace(anchor, inject)
open(dst, "w", encoding="utf-8").write(s)
print("dump main written:", dst)
