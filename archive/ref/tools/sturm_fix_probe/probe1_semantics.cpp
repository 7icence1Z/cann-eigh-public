// probe1_semantics.cpp -- EXPERIMENT 1: fp32 semantics the Sturm-count fix depends on,
// plus a bit-exact reproduction of the [x, 0, -inf] three-cycle on the trigger data.
//
// Build (MUST be -O2 without -ffast-math; -ffp-contract=off so the two-statement
// chain Div;Sub stays two roundings):
//   g++ -O2 -std=c++17 -ffp-contract=off -o probe1_semantics.exe probe1_semantics.cpp
// Run:
//   ./probe1_semantics.exe
//
// Everything is `float`; volatile is used so nothing is folded at compile time.

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static void show(const char* label, float v) {
    std::printf("  %-34s = %-14.7g  bits=0x%08X  signbit=%d  isinf=%d  isnan=%d\n",
                label, (double)v, bits(v), (int)(std::signbit(v) ? 1 : 0),
                (int)(std::isinf(v) ? 1 : 0), (int)(std::isnan(v) ? 1 : 0));
}

// ---------------------------------------------------------------------------
// The two recurrence forms that matter.
//   natural :  piv[i] = (d[i]-x) - e2[i-1]/piv[i-1]        count = #{piv < 0}
//   kernel  :  PM[i]  = (x - d[i]) - e2[i-1]/PM[i-1]       PM = -piv
//              count is recovered from the SIGNED SUM of +/-1:
//                 PM *= 1e30 ; PM = max(PM,-1) ; PM = min(PM,1) ; S = sum(PM)
//                 N = (S + n)/2      <-- "fold" conversion used at :4407-4420
// ---------------------------------------------------------------------------
static const float kSturmBias = 1.0e-20f;

enum Fam { TOEPLITZ, PATHLAP };
static void getde(Fam f, int n, float* d, float* e) {
    if (f == TOEPLITZ) {                       // d == 2, e == 1
        for (int i = 0; i < n; ++i) d[i] = 2.0f;
        for (int i = 0; i + 1 < n; ++i) e[i] = 1.0f;
    } else {                                   // path graph Laplacian
        for (int i = 0; i < n; ++i) d[i] = (i == 0 || i == n - 1) ? 1.0f : 2.0f;
        for (int i = 0; i + 1 < n; ++i) e[i] = -1.0f;
    }
}

// the kernel's +/-1 conversion (3 vector statements per scan, :4407-4409)
static float fold_legacy(float pm) {
    float t = pm * 1.0e30f;
    if (t < -1.0f) t = -1.0f;                  // Maxs
    if (t >  1.0f) t =  1.0f;                  // Mins
    return t;
}
// exact +/-1 conversion: compare(pm >= 0) then select(+1, -1)  (2 statements)
static float fold_exact(float pm) { return (pm >= 0.0f) ? 1.0f : -1.0f; }

static void dump_case(Fam fam, int n, float x) {
    static float d[256], e[256], pm[256], piv[256];
    getde(fam, n, d, e);
    std::printf("\n--- %s n=%d x=%.7g ---\n", fam == TOEPLITZ ? "Toeplitz(2,1)" : "path-Laplacian", n, (double)x);
    float e2[256];
    for (int i = 0; i + 1 < n; ++i) e2[i] = e[i] * e[i];

    // row 0:  PM[0] = x + cs[0] = x - (d[0] + bias)
    for (int i = 0; i < n; ++i) {
        const float cs = -(d[i] + kSturmBias);
        pm[i] = (i == 0) ? (x + cs) : (cs + x);           // same two roundings as :4398 / :4450
    }
    for (int i = 1; i < n; ++i) {
        const float wq = e2[i - 1] / pm[i - 1];           // :4403 Div
        pm[i] = pm[i] - wq;                              // :4404 Sub
    }
    for (int i = 0; i < n; ++i) piv[i] = -pm[i];

    std::printf("  i   PM(kernel form)      bits        signbit  piv=-PM      "
                "fold_legacy  fold_exact  cum<S_legacy>  #(PM<0)\n");
    float SL = 0.0f, SE = 0.0f;
    int neg = 0, neg_signbit = 0, zeros = 0, nz_minus = 0;
    float minabs = 1e30f;
    for (int i = 0; i < n; ++i) {
        const float fl = fold_legacy(pm[i]);
        const float fe = fold_exact(pm[i]);
        SL += fl; SE += fe;
        if (pm[i] < 0.0f) ++neg;
        if (std::signbit(pm[i])) ++neg_signbit;
        if (pm[i] == 0.0f) { ++zeros; if (std::signbit(pm[i])) ++nz_minus; }
        else { float a = std::fabs(pm[i]); if (a < minabs) minabs = a; }
        if (i < 10 || (i >= n - 3)) {
            std::printf("  %2d  %-18.8g  0x%08X    %d      %-12.8g %-12.8g %-12.8g %-14.8g %d\n",
                        i, (double)pm[i], bits(pm[i]), (int)std::signbit(pm[i]), (double)piv[i],
                        (double)fl, (double)fe, (double)SL, neg);
        } else if (i == 10) {
            std::printf("  ...\n");
        }
    }
    const float NL = (SL + (float)n) * 0.5f;                 // what :4484 reconstructs
    const float NE = (SE + (float)n) * 0.5f;
    std::printf("  ---\n");
    std::printf("  S_legacy = %g -> N=(S+n)/2 = %g -> int64 cast = %lld\n",
                (double)SL, (double)NL, (long long)(int64_t)(NL + 0.5f));
    std::printf("  S_exact  = %g -> N=(S+n)/2 = %g -> int64 cast = %lld\n",
                (double)SE, (double)NE, (long long)(int64_t)(NE + 0.5f));
    std::printf("  #{PM<0} = %d -> N = n-#neg = %d    |  #signbit = %d -> N = %d\n",
                neg, n - neg, neg_signbit, n - neg_signbit);
    std::printf("  #exact zeros = %d (of which -0.0f : %d)   min|PM| over nonzero = %.6g\n",
                zeros, nz_minus, (double)minabs);
    // three-cycle closure: is PM[i] == PM[i-3] bit for bit?
    int cyc = 1;
    for (int i = 3; i < n; ++i) {
        if (bits(pm[i]) != bits(pm[i - 3])) { cyc = 0; break; }
    }
    std::printf("  period-3 closure over rows 3..n-1 (bitwise): %s\n", cyc ? "YES" : "no");
}

int main() {
    std::printf("=== EXPERIMENT 1 : fp32 semantics ===\n");
    std::printf("compiler: g++ -O2 -std=c++17 -ffp-contract=off ; sizeof(float)=%d\n\n", (int)sizeof(float));

    {// ---- 1.1 division by zero -------------------------------------------------
        volatile float p = 0.0f, m = -0.0f, one = 1.0f, mone = -1.0f;
        std::printf("[1.1] division by zero\n");
        show("1.0f / +0.0f", one / p);
        show("1.0f / -0.0f", one / m);
        show("-1.0f / +0.0f", mone / p);
        show("-1.0f / -0.0f", mone / m);
        show("+0.0f / +0.0f", p / p);
        show("+0.0f / -0.0f", p / m);
    }
    {// ---- 1.2 the two zeros ---------------------------------------------------
        volatile float p = 0.0f, m = -0.0f;
        std::printf("\n[1.2] signed zero\n");
        show("-0.0f", m);
        std::printf("  signbit(-0.0f)                 = %d\n", (int)std::signbit(m));
        std::printf("  (-0.0f <  0.0f)               = %d\n", (int)(m < p));
        std::printf("  (-0.0f == 0.0f)               = %d\n", (int)(m == p));
        std::printf("  (1.0f + -0.0f) signbit        = %d   (x + (-x) -> +0)\n",
                    (int)std::signbit(1.0f + (-1.0f)));
        std::printf("  (-1.0f + 1.0f)  bits          = 0x%08X\n", bits(-1.0f + 1.0f));
        std::printf("  (-1.0f - 1.0f/-inf)           = %g  bits=0x%08X\n",
                    (double)(-1.0f - (1.0f / from_bits(0xFF800000u))),
                    bits(-1.0f - (1.0f / from_bits(0xFF800000u))));
    }
    {// ---- 1.3 subnormal behaviour ----------------------------------------------
        volatile float one = 1.0f, t38 = 1e-38f, t30 = 1e-30f, t12 = 1e-12f;
        std::printf("\n[1.3] subnormals (FLT_MIN = 1.17549435e-38, 1e-38 is SUBNORMAL)\n");
        show("1e-38f", t38);
        std::printf("  1.0f + 1e-38f == 1.0f ?        = %d\n", (int)((one + t38) == one));
        show("1e-38f / 1e-30f", t38 / t30);
        show("1e-38f * 1e30f", t38 * 1e30f);
        show("1.0f / 1e-38f", one / t38);
        show("1.17549435e-38f (FLT_MIN)", from_bits(0x00800000u));
        show("1e-45f (min subnormal)", from_bits(0x00000001u));
    }
    {// ---- 1.4 what a 1e-30 floor can and cannot do -----------------------------
        volatile float one = 1.0f, t30 = 1e-30f, t12 = 1e-12f, t20 = 1e-20f, two = 2.0f, zero = 0.0f;
        std::printf("\n[1.4] is 1e-30 a real perturbation or is it rounded away?\n");
        std::printf("  1.0f + 1e-30f  == 1.0f ?       = %d\n", (int)((one + t30) == one));
        std::printf("  1e-12f + 1e-30f == 1e-12f ?    = %d\n", (int)((t12 + t30) == t12));
        std::printf("  2.0f + 1e-20f  == 2.0f ?       = %d   (== the kernel's kSturmBias is a no-op)\n",
                    (int)((two + t20) == two));
        std::printf("  2.0f + 1e-30f  == 2.0f ?       = %d\n", (int)((two + t30) == two));
        std::printf("  0.0f + 1e-30f  == 0.0f ?       = %d   (the ONLY place it does something)\n",
                    (int)((zero + t30) == zero));
        show("0.0f + 1e-30f", zero + t30);
        show("1e-30f * 1e30f", t30 * 1e30f);
        std::printf("  ulp(2.0f)                     = %g\n",
                    (double)(from_bits(bits(two) + 1) - two));
    }
    // ---- 1.5 the trigger: three-cycle reproduction -----------------------------
    std::printf("\n=== EXPERIMENT 1.5 : reproduce [x, 0, -inf] on the trigger data ===\n");
    dump_case(TOEPLITZ, 64, 1.0f);
    dump_case(TOEPLITZ, 64, 2.0f);
    dump_case(TOEPLITZ, 64, 3.0f);
    dump_case(PATHLAP, 64, 1.0f);
    dump_case(TOEPLITZ, 50, 1.0f);
    dump_case(PATHLAP, 50, 1.0f);

    // ---- 1.6 what the floor does to the trigger --------------------------------
    std::printf("\n=== EXPERIMENT 1.6 : the same case after PM += 1e-30f / 1e-38f ===\n");
    for (int k = 0; k < 3; ++k) {
        const float fl = (k == 0) ? 0.0f : (k == 1 ? 1e-30f : 1e-38f);
        static float d[256], e[256], pm[256];
        const int n = 64;
        getde(TOEPLITZ, n, d, e);
        const float x = 1.0f;
        for (int i = 0; i < n; ++i) pm[i] = x - (d[i] + kSturmBias);
        for (int i = 1; i < n; ++i) pm[i] = pm[i] - (1.0f / pm[i - 1]);
        for (int i = 0; i < n; ++i) pm[i] += fl;
        float S = 0.0f; int neg = 0, zeros = 0;
        for (int i = 0; i < n; ++i) { S += fold_legacy(pm[i]); if (pm[i] < 0.0f) ++neg; if (pm[i] == 0.0f) ++zeros; }
        std::printf("  floor=%-8g  #(PM<0)=%-3d  #zeros=%-3d  S_legacy=%-8g  N_fold=%-6g  N_neg=%d  first6=[",
                    (double)fl, neg, zeros, (double)S, (double)((S + n) * 0.5f), n - neg);
        for (int i = 0; i < 6; ++i) std::printf("%s%.4g", i ? "," : "", (double)pm[i]);
        std::printf("]\n");
    }
    return 0;
}
