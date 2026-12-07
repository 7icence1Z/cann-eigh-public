// _dce_probe.cpp -- W571y dead-`.lo` DCE probe.
// REFERENCE ONLY: g++ is NOT ccec. Purpose: show the generic optimiser behaviour
// for the exact shape of tf_get (:455-465) with only `.hi` consumed.
// Mirrors: struct TwoFloat {float hi, lo;}  +  interleaved gm[2*idx] / gm[2*idx+1]
#include <cstdint>

struct TwoFloat { float hi, lo; };
struct Ctx { const float* ub; const float* gm; };

// A: exactly as in kernel -- aicore inline
static inline TwoFloat tf_get_inline(const Ctx& c, long idx) {
    TwoFloat r;
    if (c.ub != nullptr) { r.hi = c.ub[2*idx]; r.lo = c.ub[2*idx+1]; }
    else                 { r.hi = c.gm[2*idx]; r.lo = c.gm[2*idx+1]; }
    return r;
}
// B: same body but opaque to the optimiser (models "not inlined" / cross-TU)
__attribute__((noinline)) TwoFloat tf_get_noinline(const Ctx& c, long idx) {
    TwoFloat r;
    if (c.ub != nullptr) { r.hi = c.ub[2*idx]; r.lo = c.ub[2*idx+1]; }
    else                 { r.hi = c.gm[2*idx]; r.lo = c.gm[2*idx+1]; }
    return r;
}

extern "C" float sum_hi_inline(const Ctx& c, long n) {
    float s = 0.0f;
    for (long i = 0; i < n; ++i) s += tf_get_inline(c, i).hi;
    return s;
}
extern "C" float sum_hi_noinline(const Ctx& c, long n) {
    float s = 0.0f;
    for (long i = 0; i < n; ++i) s += tf_get_noinline(c, i).hi;
    return s;
}
// C: control -- both components consumed, so no load may be removed
extern "C" float sum_both(const Ctx& c, long n) {
    float s = 0.0f;
    for (long i = 0; i < n; ++i) { TwoFloat v = tf_get_inline(c, i); s += v.hi + v.lo; }
    return s;
}
