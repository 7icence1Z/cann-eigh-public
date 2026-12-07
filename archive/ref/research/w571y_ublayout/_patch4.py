import io
p="hostprobe.cpp"
s=io.open(p,encoding="utf-8",newline="").read()
old="""        const int64_t endWritten = (written < 0) ? (m.virt32 + m.declared) : (m.virt32 + written);"""
new="""        // 尾部 16 个 float 的位模式（只在 HS_UB_DUMP 时打印），用于识别"谁越过末尾写了什么"
        if (canary && getenv("HS_UB_DUMP") != nullptr) {
            const float* b2 = (const float*)m.base;
            std::fprintf(stderr, "[UBPROBE][tail] ord=%d slack=%lld off_bytes=%lld : ", m.order,
                         (long long)m.slack, (long long)m.virt32);
            for (int64_t k = m.registered/4 - 4; k < m.registered/4 + m.slack/4; ++k) {
                uint32_t bb; std::memcpy(&bb, &b2[k], 4);
                std::fprintf(stderr, "%lld:%08x(%g) ", (long long)k, bb, (double)b2[k]);
            }
            std::fprintf(stderr, "\\n");
        }
        const int64_t endWritten = (written < 0) ? (m.virt32 + m.declared) : (m.virt32 + written);"""
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("ok")
