import re, io
p = r"eigh_big.h"
s = open(p, encoding="utf-8").read()
steps = [
 ('    gemm.Mul(VcS, true, Ms + b, m, false, L, b, mr, m);', "R=L"),
 ('    gemm.Mul(TpC, true, L, mr, false, P, b, mr, b);', "P2"),
 ('    gemm.Mul(Ms, false, VcS, b, false, Y, m, b, m);', "Y"),
 ('    gemm.Mul(VcS, true, Y, b, false, G, b, b, m);', "G"),
 ('    gemm.Mul(TpC, false, VcsS, b, true, Q, b, mr, b);', "Q"),
 ('    gemm.Mul(VcS, false, P, mr, false, Acc, m, mr, b);', "Acc1"),
 ('    gemm.Mul(Y, false, Q, mr, false, Acc, m, mr, b);', "Acc2"),
 ('    gemm.Mul(G, false, Q, mr, false, L, b, mr, b);', "GQ"),
 ('    gemm.Mul(TpC, true, L, mr, false, P, b, mr, b);', "P3"),
 ('    gemm.Mul(VcS, false, P, mr, false, Acc, m, mr, b);', "Acc3"),
]
for line, tag in steps:
    assert line in s, tag
    s = s.replace(line, line + f'\n#ifdef EIGH_BIG_TRACE\n    std::printf("[trace]     pe {tag} done\\n"); std::fflush(stdout);\n#endif', 1)
open(p, "w", encoding="utf-8", newline="").write(s)
print("patched", len(steps))
