p = "/tmp/vm3-VP-709-probe/code/op_kernel/linalg_lstsq.cpp"
s = open(p, encoding="utf-8").read()
old = """                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < mA; ++i) {
                    tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
                }
                w = tau * (w + wC);
"""
new = """                // PROBE: 纯 f32 顺序累加（复刻 LAPACK sdot 的累加方式，去掉 two-float 补偿）
                float w = 0.0f;
                for (uint32_t i = j; i < mA; ++i) {
                    w += ubV.GetValue(i) * ubC.GetValue(i);
                }
                w = tau * w;
"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("probe OK")
