import io,sys
p=r"D:\cann2026\ref\research\w571y_ublayout\kernel_operator.h"
s=io.open(p,encoding="utf-8",newline="").read().replace("\r\n","\n")
orig=s

helper = '''
// ===== [w571y_ublayout] 便宜但完整的越界哨：Level-2 count 版原语全部过这一道 =====
//   原 shim 只给「带 mask/repeatParams 的那一族」和一小部分 Level-2 加了 HsUbRange，
//   Axpy/Muls/Adds/Add/Sub/Mul/Div/Duplicate/MulAddDst 这些主力原语**不做任何检查**
//   （越界读、越界写都会静默落到堆上的别的缓冲区）。本副本补上，仅本目录生效。
//   EIGH_NO_UB_CHECK=1 可整体关掉（与原 shim 口径一致）。
template <typename T>
static inline void HsSizeChk(const LocalTensor<T>& t, uint64_t count, const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    if ((int64_t)count > t.GetSize()) {
        std::fprintf(stderr, "\\n[HOSTSIM][UB-OOB] %s: count=%llu but tensor has %lld elems (base=%p)\\n",
                     who, (unsigned long long)count, (long long)t.GetSize(), (void*)t.p_);
        std::fflush(stderr);
        std::abort();
    }
}

'''
anchor = "// ---------------------------------------------------------------- 向量原语\n"
assert anchor in s
s = s.replace(anchor, helper + anchor, 1)

subs = [
("static inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);",
 "static inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);\n    HsSizeChk(dst,count,\"Add\"); HsSizeChk(a,count,\"Add\"); HsSizeChk(b,count,\"Add\");"),
("static inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);",
 "static inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);\n    HsSizeChk(dst,count,\"Sub\"); HsSizeChk(a,count,\"Sub\"); HsSizeChk(b,count,\"Sub\");"),
("static inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);",
 "static inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);\n    HsSizeChk(dst,count,\"Mul\"); HsSizeChk(a,count,\"Mul\"); HsSizeChk(b,count,\"Mul\");"),
("static inline void Div(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);",
 "static inline void Div(const LocalTensor<T>& dst, const LocalTensor<T>& a,\n                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);\n    HsSizeChk(dst,count,\"Div\"); HsSizeChk(a,count,\"Div\"); HsSizeChk(b,count,\"Div\");"),
("static inline void Duplicate(const LocalTensor<T>& dst, T value, uint32_t count) { HsVec(count);",
 "static inline void Duplicate(const LocalTensor<T>& dst, T value, uint32_t count) { HsVec(count);\n    HsSizeChk(dst,count,\"Duplicate\");"),
("""                                    const T& diffValue, int32_t count) {
    HsVec(count);""",
 """                                    const T& diffValue, int32_t count) {
    HsVec(count);
    HsSizeChk(dstLocal,(uint64_t)count,"ArithProgression");"""),
("static inline void Axpy(const LocalTensor<T>& dst, const LocalTensor<T>& src,\n                        const T& scalar, uint32_t count) { HsVec(count);",
 "static inline void Axpy(const LocalTensor<T>& dst, const LocalTensor<T>& src,\n                        const T& scalar, uint32_t count) { HsVec(count);\n    HsSizeChk(dst,count,\"Axpy\"); HsSizeChk(src,count,\"Axpy\");"),
("""                             const LocalTensor<T>& src1, uint32_t count) { HsVec(count);
    T* d = HsRaw(dst);""",
 """                             const LocalTensor<T>& src1, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"MulAddDst"); HsSizeChk(src0,count,"MulAddDst"); HsSizeChk(src1,count,"MulAddDst");
    T* d = HsRaw(dst);"""),
("""                        const T& scalar, uint32_t count) { HsVec(count);
    T* d = HsRaw(dst); const T* s = HsRaw(src);
    for (uint32_t i = 0; i < count; ++i) d[i] = s[i] * scalar;""",
 """                        const T& scalar, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Muls"); HsSizeChk(src,count,"Muls");
    T* d = HsRaw(dst); const T* s = HsRaw(src);
    for (uint32_t i = 0; i < count; ++i) d[i] = s[i] * scalar;"""),
("""                        const T& scalar, uint32_t count) { HsVec(count);
    T* d = HsRaw(dst); const T* s = HsRaw(src);
    for (uint32_t i = 0; i < count; ++i) d[i] = s[i] + scalar;""",
 """                        const T& scalar, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Adds"); HsSizeChk(src,count,"Adds");
    T* d = HsRaw(dst); const T* s = HsRaw(src);
    for (uint32_t i = 0; i < count; ++i) d[i] = s[i] + scalar;"""),
]
for a,b in subs:
    assert a in s, a[:80]
    assert s.count(a)==1, a[:80]
    s = s.replace(a,b,1)
io.open(p,"w",encoding="utf-8",newline="").write(s.replace("\n","\r\n"))
print("patched, bytes", len(orig.encode()), "->", len(s.encode()))

