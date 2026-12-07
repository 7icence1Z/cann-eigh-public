import io
p="kernel_operator.h"
s=io.open(p,encoding="utf-8",newline="").read().replace("\r\n","\n")
old = '''template <typename T>
static inline void HsSizeChk(const LocalTensor<T>& t, uint64_t count, const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    if ((int64_t)count > t.GetSize()) {
        std::fprintf(stderr, "\\n[HOSTSIM][UB-OOB] %s: count=%llu but tensor has %lld elems (base=%p)\\n",
                     who, (unsigned long long)count, (long long)t.GetSize(), (void*)t.p_);
        std::fflush(stderr);
        std::abort();
    }
}'''
new = '''// 找到 p 落在哪块 UB 缓冲里（按 base 精确匹配），nullptr = 不是本表任何一块。
static inline HsUbMeta* HsUbOwnerOf(const void* p) {
    for (size_t i = 0; i < HsUbMetaList().size(); ++i)
        if (HsUbMetaList()[i].base == p) return &HsUbMetaList()[i];
    return nullptr;
}
// p 落在哪块缓冲的 [base, base+declared) 里（允许 p 是内部偏移）。
static inline HsUbMeta* HsUbOwnerContains(const void* p) {
    const char* c = (const char*)p;
    for (size_t i = 0; i < HsUbMetaList().size(); ++i) {
        const char* b = (const char*)HsUbMetaList()[i].base;
        if (c >= b && c < b + HsUbMetaList()[i].declared) return &HsUbMetaList()[i];
    }
    return nullptr;
}
template <typename T>
static inline void HsSizeChk(const LocalTensor<T>& t, uint64_t count, const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    if ((int64_t)count > t.GetSize()) {
        std::fprintf(stderr, "\\n[HOSTSIM][UB-OOB] %s: count=%llu but tensor has %lld elems (base=%p)\\n",
                     who, (unsigned long long)count, (long long)t.GetSize(), (void*)t.p_);
        std::fflush(stderr);
        std::abort();
    }
    // 末端越界哨（跨缓冲）：p_ + count*sizeof(T) 必须落在其所属缓冲的 declared 之内
    if (count == 0) return;
    const char* end = (const char*)t.p_ + (size_t)count * sizeof(T);
    HsUbMeta* o = HsUbOwnerContains((const void*)t.p_);
    if (o == nullptr) {
        std::fprintf(stderr, "\\n[HOSTSIM][UB-CROSS] %s: src/base %p not inside any UB buffer (count=%llu)\\n",
                     who, (void*)t.p_, (unsigned long long)count);
        std::fflush(stderr);
        std::abort();
    }
    if (end > (const char*)o->base + o->declared) {
        std::fprintf(stderr,
            "\\n[HOSTSIM][UB-OVEREND] %s: write/read [%p,%p) crosses the END of buffer ord=%d "
            "(declared=%lld B, overshoot=%lld B; buffer base=%p)\\n",
            who, (void*)t.p_, (void*)end, o->order, (long long)o->declared,
            (long long)(end - ((const char*)o->base + o->declared)), o->base);
        std::fflush(stderr);
        std::abort();
    }
}'''
assert old in s
s = s.replace(old,new,1)
io.open(p,"w",encoding="utf-8",newline="").write(s.replace("\n","\r\n"))
print("ok")
