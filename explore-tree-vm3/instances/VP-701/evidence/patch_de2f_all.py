#!/usr/bin/env python3
"""VP-701: 把 tsum_add / tsum_mul 两处补偿累加退回纯 f32（单变量实验）。

用法: python3 patch_de2f_all.py <variant-code-dir>
只改 op_kernel/linalg_lstsq.cpp 的两个函数体，其余（含注释）一行不动。
"""
import sys

TS_ADD_OLD = """__aicore__ inline void tsum_add(float &sum, float &comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}
"""

TS_ADD_NEW = """__aicore__ inline void tsum_add(float &sum, float &comp, float x) {
    sum += x;
    comp = 0.0f;
}
"""

TS_MUL_OLD = """__aicore__ inline void tsum_mul(float &sum, float &comp, float a, float b) {
    const float p = a * b;
    constexpr float SPLIT = 4097.0f;      // 2^12 + 1
    const float ca = SPLIT * a;
    const float ah = ca - (ca - a);
    const float al = a - ah;
    const float cb = SPLIT * b;
    const float bh = cb - (cb - b);
    const float bl = b - bh;
    const float e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    tsum_add(sum, comp, p);
    comp += e;
}
"""

TS_MUL_NEW = """__aicore__ inline void tsum_mul(float &sum, float &comp, float a, float b) {
    sum += a * b;
    comp = 0.0f;
}
"""


def main():
    code = sys.argv[1].rstrip("/")
    path = code + "/op_kernel/linalg_lstsq.cpp"
    s = open(path, encoding="utf-8").read()
    assert s.count(TS_ADD_OLD) == 1, "tsum_add anchor not unique/found: %d" % s.count(TS_ADD_OLD)
    assert s.count(TS_MUL_OLD) == 1, "tsum_mul anchor not unique/found: %d" % s.count(TS_MUL_OLD)
    s = s.replace(TS_ADD_OLD, TS_ADD_NEW).replace(TS_MUL_OLD, TS_MUL_NEW)
    open(path, "w", encoding="utf-8").write(s)
    print("patched:", path)


if __name__ == "__main__":
    main()
