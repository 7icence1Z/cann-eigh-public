import io
p = r"D:\cann2026\tools\hostsim\kernel_operator.h"
s = open(p, encoding="utf-8").read()
old = """    if (cp.blockCount > 1 && cp.blockLen % 32 != 0) {
        std::fprintf(stderr, "[HOSTSIM][FATAL] multi-block DataCopyPad requires aligned blockLen\\n");
        std::abort();
    }"""
new = """    // [w522] DataCopyPad 的真实语义就是「块长按字节、可以不是 32B 的倍数」（这就是它与
    //   DataCopy 的区别）；原来的对齐断言把能力砍掉了一半，导致列块/尾巴列（b=6 ⇒ 24B）
    //   没法建模。现在按字节 memcpy，长度任意。"""
n = s.count(old)
print("occurrences:", n)
s = s.replace(old, new)
# 旧的 ldA_/ldC_ 成员补齐
old2 = "    int64_t ldB_ = 0;\n    bool trA_ = false;"
new2 = "    int64_t ldA_ = -1;\n    int64_t ldB_ = 0;\n    int64_t ldC_ = -1;\n    bool trA_ = false;"
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2)
open(p, "w", encoding="utf-8", newline="").write(s)
print("patched")
