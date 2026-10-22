// dump_sol.h — VP-406 专用：把 GM 里的 solution 以精确位模式落盘，供逐位比对。
// 不改项目树：cpu_sim_main.cpp 复制到 /tmp 后 #include 本头文件并调用 vm3_dump_sol(Xf)。
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

template <typename T>
inline void vm3_dump_sol(const std::vector<T>& xf) {
    const char* path = std::getenv("VM3_DUMP_SOL");
    if (!path || !*path) return;
    FILE* f = std::fopen(path, "a");
    if (!f) { std::fprintf(stderr, "[dump] 打不开 %s\n", path); return; }
    for (size_t i = 0; i < xf.size(); ++i) {
        unsigned int bits = 0;
        float v = (float)xf[i];
        std::memcpy(&bits, &v, sizeof(bits));
        std::fprintf(f, "%08x\n", bits);
    }
    std::fclose(f);
    std::fprintf(stderr, "[dump] sol %zu floats -> %s\n", xf.size(), path);
}
