import io
p="kernel_operator.h"
s=io.open(p,encoding="utf-8",newline="").read().replace("\r\n","\n")
anchor="// ===== [w571y_ublayout] \u63a2\u9488\u8ba1\u6570\u5668"
assert anchor in s
add = '''// [w571y_ublayout] \u8fd4\u56de\u5df2\u88ab\u5199\u8fc7\u7684\u7f13\u51b2\u533a\u4f4d\u63a9\u7801\uff08bit i = order i\uff09\uff0c\u4ec5\u91d1\u4e1d\u96c0\u6a21\u5f0f\u6709\u6548
static inline int HsUbTouchedMask() {
    int mask = 0;
    const std::vector<HsUbMeta>& v = HsUbMetaList();
    const float can = HsUbCanary();
    for (size_t i = 0; i < v.size(); ++i) {
        const float* b = (const float*)(uintptr_t)v[i].base;
        const int64_t tot = (v[i].registered + v[i].slack) / 4;
        for (int64_t k = 0; k < tot; ++k)
            if (b[k] != can) { mask |= (1 << v[i].order); break; }
    }
    return mask;
}

'''
s=s.replace(anchor, add+anchor, 1)
io.open(p,"w",encoding="utf-8",newline="").write(s.replace("\n","\r\n"))
print("shim mask ok")
