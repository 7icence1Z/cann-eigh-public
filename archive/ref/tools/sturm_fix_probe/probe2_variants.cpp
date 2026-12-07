// probe2_variants.cpp -- EXPERIMENTS 2/3/4 on the vectorised Sturm count.
//
// Build:
//   g++ -O2 -std=c++17 -ffp-contract=off -o probe2_variants.exe probe2_variants.cpp
// Run (tables):
//   ./probe2_variants.exe problems/toeplitz64.txt problems/pathlap64.txt ...
// Run (machine dump of counts, used to cross-check the numpy re-implementation):
//   ./probe2_variants.exe --dump problems/toeplitz64.txt > toeplitz64.dump
//
// All arithmetic is fp32.  The reference spectrum `wref` in the problem file is
// fp64 (scipy eigvalsh of the fp32 matrix), i.e. the exact spectrum of the
// matrix the algorithm actually sees.
//
// MODES -- how one row of PM is turned into a count --------------------------
//   M_LT          cnt += (PM < 0)                  the documented rule
//   M_SB          cnt += signbit(PM)               DDR ETNA'95 SignBit(x) := x<0 or (x==0 and -0)
//   M_FOLD_LEGACY S   += clamp(1e30*PM, -1, 1)     *** what the kernel does, :4407-4420 ***
//   M_FOLD_EXACT  S   += (PM >= 0 ? +1 : -1)       exact sign -> +/-1 (Compare+Select)
//   M_LT / M_SB report N = n - #negative (PM = -pivot), M_FOLD_* report N = (S+n)/2,
//   so every method is compared in the same currency the kernel uses.
//
// FLOORS -- what keeps a pivot off exact 0 -----------------------------------
//   F_NONE       nothing
//   F_1E30       PM += 1e-30f                                  (+1 stmt/row)
//   F_1E38       PM += 1e-38f   (subnormal -> lands in the fold's dead zone) (+1)
//   F_CLAMP_E    if (|PM| < pivmin) PM = -pivmin, pivmin = eps32*max|e|   [dlaebz] (+3)
//   F_CLAMP_D    same, pivmin = eps32*max|d|                              (+3)
//   F_CLAMP_EP   if (|PM| < pivmin) PM = +pivmin, pivmin = eps32*max|e|   (+3)
//   F_OUTSIDE_D  d'[i] = d[i] - pivmin computed once *outside* the scan   (+0)  [EXPERIMENT 3]
//
// Row-chain statement counts (what the per-row critical path pays):
//   base = Div + Sub = 2.  Each conversion costs 2-3 statements *per scan*
//   (amortised over n rows), not per row.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <cfloat>

#define MAXN 300

static uint32_t f2b(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float b2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static double ld2d(uint64_t u) { double d; std::memcpy(&d, &u, 8); return d; }

enum Method { M_LT = 0, M_SB = 1, M_FOLD_LEGACY = 2, M_FOLD_EXACT = 3, NMETH = 4 };
enum Floor  { F_NONE = 0, F_1E30 = 1, F_1E38 = 2, F_CLAMP_E = 3, F_CLAMP_D = 4,
              F_CLAMP_EP = 5, F_OUTSIDE_D = 6, NFLOOR = 7 };

static const char* mname[NMETH] = { "PM<0", "signbit", "FOLD_LEGACY", "FOLD_EXACT" };
static const char* fname[NFLOOR] = { "none", "+1e-30", "+1e-38", "clamp(-piv_e)",
                                     "clamp(-piv_d)", "clamp(+piv_e)", "d-=piv(outside)" };
static const int fstmt[NFLOOR] = { 0, 1, 1, 3, 3, 3, 0 };      // per-row statements

static const float kSturmBias = 1.0e-20f;
static const float EPS32 = 1.19209290e-07f;

struct Prob {
    char name[128];
    int n, nx;
    float d[MAXN], e[MAXN], e2[MAXN], x[MAXN * 64];
    double wref[MAXN];
};

static bool load(const char* path, Prob* p) {
    FILE* f = fopen(path, "r");
    if (!f) { std::printf("# cannot open %s\n", path); return false; }
    char tag[64];
    p->name[0] = 0;
    while (fscanf(f, "%63s", tag) == 1) {
        if (!strcmp(tag, "PROBLEM")) { fscanf(f, "%63s", tag); }
        else if (!strcmp(tag, "name")) { fscanf(f, "%127s", p->name); }
        else if (!strcmp(tag, "n")) { fscanf(f, "%d", &p->n); }
        else if (!strcmp(tag, "d")) { for (int i = 0; i < p->n; ++i) { uint32_t u; fscanf(f, "%x", &u); p->d[i] = b2f(u); } }
        else if (!strcmp(tag, "e")) { for (int i = 0; i + 1 < p->n; ++i) { uint32_t u; fscanf(f, "%x", &u); p->e[i] = b2f(u); } }
        else if (!strcmp(tag, "wref")) { for (int i = 0; i < p->n; ++i) { unsigned long long u; fscanf(f, "%llx", &u); uint64_t v = u; p->wref[i] = ld2d(v); } }
        else if (!strcmp(tag, "xgrid")) { fscanf(f, "%d", &p->nx); for (int i = 0; i < p->nx; ++i) { uint32_t u; fscanf(f, "%x", &u); p->x[i] = b2f(u); } }
        else if (!strcmp(tag, "END")) { break; }
        else { std::printf("# unknown tag %s\n", tag); break; }
    }
    fclose(f);
    for (int i = 0; i + 1 < p->n; ++i) p->e2[i] = p->e[i] * p->e[i];
    return true;
}

struct Scan {
    float S;              // fold sum, == 2N - n for a healthy scan
    int neg, sgnbit, zeros, ninf, nnan;
    float minabs;
    float Nfold;          // (S + n)/2
    int N;                // the count (kernel rounding)
};

static inline float fold_legacy(float pm) {
    float t = pm * 1.0e30f;
    if (t < -1.0f) t = -1.0f;                 // AscendC::Maxs
    if (t >  1.0f) t =  1.0f;                 // AscendC::Mins
    return t;
}

static void scan(const float* dd, const float* e2, int n, float x,
                 Method m, Floor fl, float pivmin, Scan* r) {
    float pm[MAXN];
    r->S = 0.0f; r->neg = r->sgnbit = r->zeros = r->ninf = r->nnan = 0;
    r->minabs = FLT_MAX;
    for (int i = 0; i < n; ++i) pm[i] = x + -(dd[i] + kSturmBias);      // :4398 :4450
    for (int i = 1; i < n; ++i) {
        pm[i] = pm[i] - e2[i - 1] / pm[i - 1];                          // :4403 Div :4404 Sub
        if (fl == F_1E30) pm[i] = pm[i] + 1.0e-30f;
        else if (fl == F_1E38) pm[i] = pm[i] + 1.0e-38f;
        else if (fl == F_CLAMP_E || fl == F_CLAMP_D || fl == F_CLAMP_EP) {
            const float a = (pm[i] < 0.0f) ? -pm[i] : pm[i];
            if (a < pivmin) pm[i] = (fl == F_CLAMP_EP) ? pivmin : -pivmin;
        }
    }
    if (fl == F_1E30) pm[0] = pm[0] + 1.0e-30f;
    else if (fl == F_1E38) pm[0] = pm[0] + 1.0e-38f;
    else if (fl == F_CLAMP_E || fl == F_CLAMP_D || fl == F_CLAMP_EP) {
        const float a = (pm[0] < 0.0f) ? -pm[0] : pm[0];
        if (a < pivmin) pm[0] = (fl == F_CLAMP_EP) ? pivmin : -pivmin;
    }
    for (int i = 0; i < n; ++i) {
        const float v = pm[i];
        if (v < 0.0f) ++r->neg;
        if (std::signbit(v)) ++r->sgnbit;
        if (v == 0.0f) ++r->zeros;
        else { const float a = std::fabs(v); if (a < r->minabs) r->minabs = a; }
        if (std::isinf(v)) ++r->ninf;
        if (std::isnan(v)) ++r->nnan;
        switch (m) {
            case M_LT:          r->S += (v < 0.0f) ? 1.0f : 0.0f; break;
            case M_SB:          r->S += std::signbit(v) ? 1.0f : 0.0f; break;
            case M_FOLD_LEGACY: r->S += fold_legacy(v); break;
            case M_FOLD_EXACT:  r->S += (v >= 0.0f) ? 1.0f : -1.0f; break;
        }
    }
    if (m == M_LT)       r->S = (float)(n - 2 * r->neg);
    else if (m == M_SB)  r->S = (float)(n - 2 * r->sgnbit);
    r->Nfold = (r->S + (float)n) * 0.5f;
    r->N = (int)(r->Nfold + 0.5f);                 // :4484 rounding
}

static const int kSturmRound = 16;

struct Bis {
    float lam[MAXN], lo[MAXN], hi[MAXN];
    bool ok, bracketOk;
    int  nonmono;
    float minabsSweep;
};

static void bisect(const float* dd, const float* e, const float* e2, int n, Method m, Floor fl,
                   float pivmin, Bis* B) {
    float loG = dd[0], hiG = dd[0];
    for (int i = 0; i < n; ++i) {
        float rad = 0.0f;
        if (i > 0)      rad += fabsf(e[i - 1]);       // |e_{i-1}|  -- off-diagonal, :4443-4453
        if (i + 1 < n)  rad += fabsf(e[i]);
        if (dd[i] - rad < loG) loG = dd[i] - rad;
        if (dd[i] + rad > hiG) hiG = dd[i] + rad;
    }
    const float wG = hiG - loG;
    B->minabsSweep = FLT_MAX; B->nonmono = 0;
    B->ok = false; B->bracketOk = false;
    for (int k = 0; k < n; ++k) B->lam[k] = 0.0f;
    if (!(loG < hiG)) return;
    float P[MAXN];
    for (int t = 0; t < n; ++t) P[t] = loG + ((float)t + 0.5f) * wG / (float)n;
    int cN[MAXN];
    for (int t = 0; t < n; ++t) {
        Scan s; scan(dd, e2, n, P[t], m, fl, pivmin, &s);
        if (s.minabs < B->minabsSweep) B->minabsSweep = s.minabs;
        cN[t] = (int)((s.S + (float)n) * 0.5f + 0.5f);
        if (t > 0 && cN[t] < cN[t - 1]) { B->nonmono = 1; return; }
    }
    int b = 0;
    for (int k = 0; k < n; ++k) {
        while (b < n && cN[b] < k + 1) ++b;
        B->lo[k] = (b >= 1) ? P[b - 1] : loG;
        B->hi[k] = (b < n) ? P[b] : hiG;
        if (!(B->lo[k] < B->hi[k])) return;
    }
    B->bracketOk = true;
    for (int r = 0; r < kSturmRound; ++r) {
        float mid[MAXN];
        for (int k = 0; k < n; ++k) mid[k] = (B->lo[k] + B->hi[k]) * 0.5f;
        for (int k = 0; k < n; ++k) {
            Scan s; scan(dd, e2, n, mid[k], m, fl, pivmin, &s);
            if (s.minabs < B->minabsSweep) B->minabsSweep = s.minabs;
            const float tgt = 2.0f * (float)(k + 1) - (float)n;
            if (s.S >= tgt) B->hi[k] = mid[k]; else B->lo[k] = mid[k];
        }
    }
    for (int k = 0; k < n; ++k) B->lam[k] = (B->lo[k] + B->hi[k]) * 0.5f;
    B->ok = true;
    for (int k = 0; k < n; ++k) {
        const float v = B->lam[k];
        if (!(v > -3.0e38f) || !(v < 3.0e38f)) { B->ok = false; break; }
        if (k > 0 && !(v > B->lam[k - 1])) { B->ok = false; break; }
    }
}

static void refcounts(const Prob* p, double x, int* nlt, int* nle, int* ambig) {
    int lt = 0, le = 0;
    for (int i = 0; i < p->n; ++i) { if (p->wref[i] < x) ++lt; if (p->wref[i] <= x) ++le; }
    *nlt = lt; *nle = le; *ambig = (lt != le);
}

// EXPERIMENT 4 --------------------------------------------------------------
// Natural LDL pivot convention: p_i = d_i - x - e_{i-1}^2/p_{i-1}, count = #{p<0}.
// reverse chain:               q_i = d_i - x - e_i^2/q_{i+1}   (start i = n-1)
// twist pivot at r:            delta_r = d_r - x - e_{r-1}^2/p_{r-1} - e_r^2/q_{r+1}
static void twoway(const Prob* p, double* mn, double* mt, int* bn, int* bt, int* nt) {
    const int n = p->n, r = n / 2;
    *mn = 0.0; *mt = 0.0; *bn = 0; *bt = 0; *nt = 0;
    for (int t = 0; t < p->nx; ++t) {
        const float x = p->x[t];
        float pm[MAXN], q[MAXN];
        pm[0] = p->d[0] - x;
        for (int i = 1; i < n; ++i) pm[i] = (p->d[i] - x) - p->e2[i - 1] / pm[i - 1];
        q[n - 1] = p->d[n - 1] - x;
        for (int i = n - 2; i >= 0; --i) q[i] = (p->d[i] - x) - p->e2[i] / q[i + 1];
        int nfull = 0, nf = 0, nb_seg = 0, nb_rest = 0;
        for (int i = 0; i < n; ++i) if (pm[i] < 0.0f) ++nfull;
        for (int i = 0; i < r; ++i) if (pm[i] < 0.0f) ++nf;
        for (int i = r; i < n; ++i) if (q[i] < 0.0f) ++nb_seg;
        for (int i = r + 1; i < n; ++i) if (q[i] < 0.0f) ++nb_rest;
        const float delta = (p->d[r] - x)
                          - (r > 0 ? p->e2[r - 1] / pm[r - 1] : 0.0f)
                          - (r + 1 < n ? p->e2[r] / q[r + 1] : 0.0f);
        const int naive = nf + nb_seg;
        const int twist = nf + (delta < 0.0f ? 1 : 0) + nb_rest;
        const int dn = std::abs(naive - nfull), dt = std::abs(twist - nfull);
        if (dn > *mn) *mn = dn;
        if (dt > *mt) *mt = dt;
        if (dn) ++*bn;
        if (dt) ++*bt;
        ++*nt;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: probe2_variants.exe [--dump] problem.txt ...\n"); return 1; }
    int dump = 0;
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--dump")) dump = 1;
    if (!dump)
        std::printf("# dev_max = worst |N_variant - N_true| over the x grid (ambiguous probes --\n"
                    "#   x exactly on an eigenvalue -- may use either #{l<x} or #{l<=x});\n"
                    "# nbad = #x wrong under BOTH conventions; maxdlam = max|lam - lam_ref| of the\n"
                    "#   kernel-faithful bisection (n probes + 16 rounds); o1bad = #lam violating\n"
                    "#   criterion 1 (1e-4 + 1e-4|lam|); zerorow = #PM rows exactly 0 over the grid;\n"
                    "# minpm = smallest nonzero |PM| over the whole bisection.\n");
    for (int ai = 1; ai < argc; ++ai) {
        if (!strcmp(argv[ai], "--dump")) continue;
        Prob p;
        if (!load(argv[ai], &p)) continue;
        float mxE = 0.0f, mxD = 0.0f;
        for (int i = 0; i + 1 < p.n; ++i) if (fabsf(p.e[i]) > mxE) mxE = fabsf(p.e[i]);
        for (int i = 0; i < p.n; ++i) if (fabsf(p.d[i]) > mxD) mxD = fabsf(p.d[i]);
        const float pivE = EPS32 * mxE, pivD = EPS32 * mxD;

        auto floorPiv = [&](Floor fl) { return (fl == F_CLAMP_D) ? pivD : pivE; };
        auto floorD = [&](Floor fl, float* buf) -> const float* {
            if (fl != F_OUTSIDE_D) return p.d;
            for (int i = 0; i < p.n; ++i) buf[i] = p.d[i] - pivE;
            return buf;
        };

        if (dump) {
            static const int combos[8][2] = { {0,0},{1,0},{2,0},{3,0},{2,1},{3,1},{0,3},{0,6} };
            for (int ci = 0; ci < 8; ++ci) {
                const Method m = (Method)combos[ci][0];
                const Floor fl = (Floor)combos[ci][1];
                float buf[MAXN];
                const float* dd = floorD(fl, buf);
                for (int t = 0; t < p.nx; ++t) {
                    Scan s;
                    scan(dd, p.e2, p.n, p.x[t], m, fl, floorPiv(fl), &s);
                    std::printf("D %d %d %08X %d\n", combos[ci][0], combos[ci][1],
                                f2b(p.x[t]), s.N);
                }
            }
            continue;
        }

        std::printf("\n=== %s  n=%d  nx=%d  piv_e=%.6g  piv_d=%.6g ===\n",
                    p.name, p.n, p.nx, (double)pivE, (double)pivD);
        std::printf("%-12s %-16s %7s %5s %10s %6s %7s %8s %6s %6s %5s %5s\n",
                    "method", "floor", "dev_max", "nbad", "maxdlam", "o1bad", "zerorow",
                    "minpm", "check", "stmts", "ninf", "nnan");
        for (int mi = 0; mi < NMETH; ++mi) {
            for (int fi = 0; fi < NFLOOR; ++fi) {
                const Method m = (Method)mi;
                const Floor fl = (Floor)fi;
                const float pivmin = floorPiv(fl);
                float buf[MAXN];
                const float* usedD = floorD(fl, buf);
                int devmax = 0, nbad = 0, zerorow = 0, ninf = 0, nnan = 0;
                double worstx = 0.0; int wlt = 0, wle = 0, wN = 0;
                float minpm = FLT_MAX;
                for (int t = 0; t < p.nx; ++t) {
                    Scan s;
                    scan(usedD, p.e2, p.n, p.x[t], m, fl, pivmin, &s);
                    zerorow += s.zeros;
                    ninf += s.ninf; nnan += s.nnan;
                    if (s.minabs < minpm) minpm = s.minabs;
                    int nlt, nle, amb;
                    refcounts(&p, (double)p.x[t], &nlt, &nle, &amb);
                    const int d1 = std::abs(s.N - nlt), d2 = std::abs(s.N - nle);
                    const int d = (amb ? (d1 < d2 ? d1 : d2) : d1);
                    if (d > devmax) { devmax = d; worstx = (double)p.x[t]; wlt = nlt; wle = nle; wN = s.N; }
                    if (amb ? (d1 != 0 && d2 != 0) : (d1 != 0)) ++nbad;
                }
                Bis B;
                bisect(usedD, p.e, p.e2, p.n, m, fl, pivmin, &B);
                double maxd = 0.0; int o1bad = 0, nonfin = 0;
                for (int k = 0; k < p.n; ++k) {
                    if (!std::isfinite((double)B.lam[k])) { ++nonfin; maxd = 1e300; continue; }
                    const double dl = fabs((double)B.lam[k] - p.wref[k]);
                    if (dl > maxd) maxd = dl;
                    if (dl > 1e-4 + 1e-4 * fabs(p.wref[k])) ++o1bad;
                }
                if (B.minabsSweep < minpm) minpm = B.minabsSweep;
                std::printf("%-12s %-16s %7d %5d %10.2e %6d %7d %8.2e %6s %6d %6d %6d%s\n",
                            mname[mi], fname[fi], devmax, nbad, maxd, o1bad, zerorow,
                            (double)minpm, B.ok ? (B.bracketOk ? "PASS" : "PASS*") : "FAIL",
                            fstmt[fi] + 2, ninf, nnan, nonfin ? "  <-- NONFINITE" : "");
                if (devmax > 0)
                    std::printf("      worst x=%.9g  N_variant=%d  true #{l<x}=%d #{l<=x}=%d\n",
                                worstx, wN, wlt, wle);
            }
        }
        // ---- EXPERIMENT 3: is "floor folded into d, outside the scan" bit-equal? ----
        {
            const char* nm[3] = { "+1e-30", "clamp(-piv_e)", "clamp(+piv_e)" };
            const Floor f3[3] = { F_1E30, F_CLAMP_E, F_CLAMP_EP };
            Bis Bo; { float buf[MAXN]; bisect(floorD(F_OUTSIDE_D, buf), p.e, p.e2, p.n,
                                              M_FOLD_EXACT, F_OUTSIDE_D, pivE, &Bo); }
            for (int j = 0; j < 3; ++j) {
                Bis Ba; bisect(p.d, p.e, p.e2, p.n, M_FOLD_EXACT, f3[j], floorPiv(f3[j]), &Ba);
                int ldiff = 0, cdiff = 0; float dmax = 0.0f;
                if (Bo.ok && Ba.ok) {
                    for (int k = 0; k < p.n; ++k)
                        if (f2b(Bo.lam[k]) != f2b(Ba.lam[k])) {
                            ++ldiff;
                            const float d = fabsf(Bo.lam[k] - Ba.lam[k]);
                            if (d > dmax) dmax = d;
                        }
                }
                for (int t = 0; t < p.nx; ++t) {
                    float buf[MAXN];
                    Scan a, b;
                    scan(p.d, p.e2, p.n, p.x[t], M_FOLD_EXACT, f3[j], floorPiv(f3[j]), &a);
                    scan(floorD(F_OUTSIDE_D, buf), p.e2, p.n, p.x[t], M_FOLD_EXACT, F_OUTSIDE_D, pivE, &b);
                    if (a.N != b.N) ++cdiff;
                }
                std::printf("EX3 outside-vs-%-14s : count differs at %d/%d x ; lam differs at %d/%d"
                            " (max|dlam| %.2e)\n", nm[j], cdiff, p.nx, ldiff, p.n, (double)dmax);
            }
        }
        // ---- EXPERIMENT 4 ----
        double mn, mt; int bn, bt, nt;
        twoway(&p, &mn, &mt, &bn, &bt, &nt);
        std::printf("EX4 split r=n/2 over %d x: naive max|sum-N|=%g (#mismatch %d/%d) | "
                    "twisted max|sum-N|=%g (#mismatch %d/%d)\n", nt, mn, bn, nt, mt, bt, nt);
        // ---- per-x detail at the trigger points ----
        if (p.n <= 64) {
            static const float XD[4] = { 1.0f, 2.0f, 3.0f, 1.5f };
            for (int xi = 0; xi < 4; ++xi) {
                int nlt, nle, amb;
                refcounts(&p, (double)XD[xi], &nlt, &nle, &amb);
                std::printf("XDET x=%-5.4g true=%-3d |", (double)XD[xi], nlt);
                for (int mi = 0; mi < NMETH; ++mi) {
                    std::printf(" %s[", mname[mi]);
                    for (int fi = 0; fi < NFLOOR; ++fi) {
                        float buf[MAXN];
                        Scan s;
                        scan(floorD((Floor)fi, buf), p.e2, p.n, XD[xi], (Method)mi, (Floor)fi, floorPiv((Floor)fi), &s);
                        std::printf("%s%d", fi ? "," : "", s.N);
                    }
                    std::printf("]");
                }
                std::printf("  floors: none,+1e-30,+1e-38,clampE-,clampD-,clampE+,outside\n");
            }
        }
    }
    return 0;
}
