#!/usr/bin/env python3
# VP-303: 在 /tmp 生成 harness 副本
#   (a) [result] rel 打印 %.9e
#   (b) [errpos] 每元素最坏相对误差位置（c11 本地替身）
#   (c) [bits] solution 全量 hex（跨变体逐位对照）
#   (d) [Cerr] ★直测假设本体：kernel 的 BT（= C = Q^T B）对 f64 参考 C 的相对误差
import io

src = "/home/wzh/go/cannjudge/lstsq/local/cpu_sim/cpu_sim_main.cpp"
dst = "/tmp/vm3-VP-303-bits/main_bits.cpp"
s = io.open(src, encoding="utf-8").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:60])
    s = s.replace(old, new)


rep('std::printf("[result] attempt=%d wall_ms=%.1f  sol_worst_rel=%.3e margin=%.3f bad_sol=%u  res_worst_rel=%.3e margin=%.3f bad_res=%u  => %s\\n",',
    'std::printf("[result] attempt=%d wall_ms=%.1f  sol_worst_rel=%.9e margin=%.3f bad_sol=%u  res_worst_rel=%.9e margin=%.3f bad_res=%u  => %s\\n",')

# (d1) f64 参考函数多返回 C = Q^T B
rep("""void HouseholderLstsq64(const std::vector<double>& Ain, const std::vector<double>& Bin,
                        uint32_t m, uint32_t n, uint32_t k,
                        std::vector<double>& X, std::vector<double>& res) {""",
    """void HouseholderLstsq64(const std::vector<double>& Ain, const std::vector<double>& Bin,
                        uint32_t m, uint32_t n, uint32_t k,
                        std::vector<double>& X, std::vector<double>& res,
                        std::vector<double>* Cout = nullptr) {""")
rep("""    X.assign((size_t)n * k, 0.0);""",
    """    if (Cout) *Cout = B;  // ★C = Q^T B（f64 参考，回代前）
    X.assign((size_t)n * k, 0.0);""")

# (d2) 每个 batch 造 golden 时顺便留一份 batch0 的 C 参考
rep("""    double cond_est = 0.0;""", """    double cond_est = 0.0;
    std::vector<double> Cgold0;""")
rep("""        HouseholderLstsq64(Aq, Bq, a.m, a.n, a.k, X, res);""",
    """        HouseholderLstsq64(Aq, Bq, a.m, a.n, a.k, X, res);
        if (b == 0) { HouseholderLstsq64(Aq, Bq, a.m, a.n, a.k, X, res, &Cgold0); }""")

# (d3) 回测：kernel 写出的 BT 前 n 行 vs f64 参考 C
anchor = '        std::vector<float> Xf((size_t)a.batch * sPer), Rf((size_t)a.batch * rPer + 8);'
rep(anchor, anchor + """
        if (!Cgold0.empty() && a.batch == 1) {
            const float* wsp = (const float*)wsGM;
            const size_t mpl = ((size_t)a.m + 7u) & ~(size_t)7u;
            const size_t bt = 2 * (size_t)a.n * mpl;   // [AT][AT0][BT][BT0]
            double wC = 0.0, s2 = 0.0; size_t nC = 0, wi = 0;
            for (uint32_t c = 0; c < a.k; ++c) {
                for (uint32_t i = 0; i < a.n; ++i) {
                    const double got = (double)wsp[bt + (size_t)c * mpl + i];
                    const double want = Cgold0[(size_t)i * a.k + c];
                    const double rel = (std::fabs(want) > 1e-30) ? std::fabs(got - want) / std::fabs(want)
                                                                : std::fabs(got - want);
                    s2 += rel * rel; ++nC;
                    if (rel > wC) { wC = rel; wi = (size_t)c * a.n + i; }
                }
            }
            std::printf("[Cerr] nelem=%zu worst_rel=%.6e rms_rel=%.6e worst_row=%zu worst_col=%zu\\n",
                        nC, wC, std::sqrt(s2 / (double)nC), wi % a.n, wi / a.n);
        }""")

# (b) [bits] + [errpos]
anchor2 = '        if (ok) { std::printf("[summary] PASS\\n"); return 0; }'
rep(anchor2, (
    '        { std::printf("[bits]");\n'
    '          for (size_t q = 0; q < Xf.size(); ++q) { uint32_t u; std::memcpy(&u, &Xf[q], 4); std::printf(" %08x", u); }\n'
    '          std::printf("\\n"); }\n'
    '        { double wr = 0.0; size_t wi = 0;\n'
    '          for (size_t q = 0; q < Xf.size(); ++q) {\n'
    '            const double got = (double)Xf[q], want = Xgold[q];\n'
    '            const double err = std::fabs(got - want);\n'
    '            const double rel = (std::fabs(want) > 1e-30) ? err / std::fabs(want) : err;\n'
    '            if (rel > wr) { wr = rel; wi = q; }\n'
    '          }\n'
    '          std::printf("[errpos] worst_idx=%zu row=%zu col=%zu rel=%.6e (n=%u k=%u nelem=%zu)\\n",\n'
    '                      wi, wi / (size_t)a.k, wi % (size_t)a.k, wr, a.n, a.k, Xf.size()); }\n'
) + anchor2)

io.open(dst, "w", encoding="utf-8").write(s)
print("wrote", dst, len(s), "bytes")
