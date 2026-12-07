
// ---- instrumentation inserted by bign/gmbuild.py -------------------------
extern "C" long long HsTfCall(int line, int isGm, int isSet);
__aicore__ inline TwoFloat hstf_get_x(const TfCtx& c, int64_t idx) {
    TwoFloat r;
    if (c.ub != nullptr) { r.hi = c.ub->GetValue(2 * idx); r.lo = c.ub->GetValue(2 * idx + 1); }
    else { r.hi = c.gm[2 * idx]; r.lo = c.gm[2 * idx + 1]; }
    return r;
}
__aicore__ inline void hstf_set_x(const TfCtx& c, int64_t idx, TwoFloat v) {
    if (c.ub != nullptr) { c.ub->SetValue(2 * idx, v.hi); c.ub->SetValue(2 * idx + 1, v.lo); }
    else { c.gm[2 * idx] = v.hi; c.gm[2 * idx + 1] = v.lo; }
}
#define HSTFG(c, i)    (HsTfCall(__builtin_LINE(), ((c).ub == nullptr) ? 1 : 0, 0), hstf_get_x((c), (i)))
#define HSTFS(c, i, v) (HsTfCall(__builtin_LINE(), ((c).ub == nullptr) ? 1 : 0, 1), hstf_set_x((c), (i), (v)))
// ---- end instrumentation -------------------------------------------------
