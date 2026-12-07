import io
p="kernel_operator.h"
s=io.open(p,encoding="utf-8",newline="").read().replace("\r\n","\n")
anchor="// ===== [w571y_ublayout] \u63a2\u9488\u8ba1\u6570\u5668"
assert anchor in s
add = '''// ===== [w571y_ublayout] \u51fd\u6570\u5165\u53e3\u8ba1\u6570\uff08var_fns \u7248\u672c\u7528\uff09=====
struct HsFnEnt { const char* name; long long cnt; };
static inline std::vector<HsFnEnt>& HsFnTable() { static std::vector<HsFnEnt> v; return v; }
static inline void HsFnHit(const char* name) {
    std::vector<HsFnEnt>& v = HsFnTable();
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i].name == name) { v[i].cnt += 1; return; }
    HsFnEnt e{name, 1};
    v.push_back(e);
}

'''
s=s.replace(anchor, add+anchor, 1)
io.open(p,"w",encoding="utf-8",newline="").write(s.replace("\n","\r\n"))
print("shim HsFnHit ok")
