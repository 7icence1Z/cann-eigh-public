






#include "kernel_operator.h"
#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"

#ifndef GET_TILING_DATA
#define GET_TILING_DATA(tilingData, tiling)                       \
    LinalgEighTilingData tilingData;                              \
    do {                                                          \
        const LinalgEighTilingData* __tp =                        \
            reinterpret_cast<const LinalgEighTilingData*>(tiling);\
        tilingData = *__tp;                                       \
    } while (0)
#endif

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(STRUCT, name, tiling)         \
    STRUCT name;                                                  \
    do {                                                          \
        const STRUCT* __tp =                                      \
            reinterpret_cast<const STRUCT*>(tiling);              \
        name = *__tp;                                             \
    } while (0)
#endif

#ifndef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(STRUCT) do {} while (0)
#endif



__aicore__ inline float SqrtScalar(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = sqrt(x);
    return 0.5f * (y + x / y);
}

using namespace AscendC;



namespace {



struct TwoFloat { float hi, lo; };




struct TfCtx {
    LocalTensor<float>* ub;
    __gm__ float*       gm;
};


__aicore__ inline TwoFloat tf_get(const TfCtx& c, int64_t idx);
__aicore__ inline void tf_set(const TfCtx& c, int64_t idx, TwoFloat v);









__aicore__ inline void Dlamrg(int64_t n1, int64_t n2, const TfCtx& a,
                              int64_t aBase, int64_t valueStride,
                              int32_t dtrd1, int32_t dtrd2,
                              LocalTensor<int32_t>& index, int64_t indexBase) {


    const int64_t aSlot = aBase / 2;
    const int64_t vs    = valueStride / 2;
    const bool    lex   = (valueStride == 2);
    int64_t n1sv = n1, n2sv = n2;
    int64_t ind1 = (dtrd1 > 0) ? 1 : n1;
    int64_t ind2 = (dtrd2 > 0) ? (1 + n1) : (n1 + n2);
    int64_t out = 0;
    while (n1sv > 0 && n2sv > 0) {
        const TwoFloat t1 = tf_get(a, aSlot + (ind1 - 1) * vs);
        const TwoFloat t2 = tf_get(a, aSlot + (ind2 - 1) * vs);
        const float v1 = t1.hi, v2 = t2.hi;
        const float lo1 = lex ? t1.lo : 0.0f;
        const float lo2 = lex ? t2.lo : 0.0f;
        const bool firstLe = (v1 < v2) || (v1 == v2
            && (!lex || lo1 <= lo2));
        if (firstLe) {
            index.SetValue(indexBase + out, static_cast<int32_t>(ind1));
            ++out;
            ind1 += dtrd1;
            --n1sv;
        } else {
            index.SetValue(indexBase + out, static_cast<int32_t>(ind2));
            ++out;
            ind2 += dtrd2;
            --n2sv;
        }
    }
    while (n1sv > 0) {
        index.SetValue(indexBase + out, static_cast<int32_t>(ind1));
        ++out;
        ind1 += dtrd1;
        --n1sv;
    }
    while (n2sv > 0) {
        index.SetValue(indexBase + out, static_cast<int32_t>(ind2));
        ++out;
        ind2 += dtrd2;
        --n2sv;
    }
}







__aicore__ inline void ComputeRotation(float app, float aqq, float apq,
                                       float& t, float& c, float& s) {
    if (apq == 0.0f) { t = 0.0f; c = 1.0f; s = 0.0f; return; }
    const float tau = (aqq - app) / (2.0f * apq);
    const float at  = (tau >= 0.0f) ? tau : -tau;

    const float h   = (at > 1.0f) ? at * SqrtScalar(1.0f + (1.0f / at) * (1.0f / at))
                                  : SqrtScalar(1.0f + at * at);
    t = 1.0f / (at + h);
    if (tau < 0.0f) t = -t;
    c = 1.0f / SqrtScalar(1.0f + t * t);
    s = t * c;
}

__aicore__ inline void ApplyRotationSym(LocalTensor<float>& A, int64_t n,
                                        int64_t p, int64_t q, float t, float c, float s) {
    const float app = A.GetValue(p * n + p);
    const float aqq = A.GetValue(q * n + q);
    const float apq = A.GetValue(p * n + q);
    A.SetValue(p * n + p, app - t * apq);
    A.SetValue(q * n + q, aqq + t * apq);
    for (int64_t k = 0; k < n; ++k) {
        if (k == p || k == q) continue;
        const float akp = A.GetValue(k * n + p);
        const float akq = A.GetValue(k * n + q);
        const float nkp = c * akp - s * akq;
        const float nkq = s * akp + c * akq;
        A.SetValue(k * n + p, nkp); A.SetValue(p * n + k, nkp);
        A.SetValue(k * n + q, nkq); A.SetValue(q * n + k, nkq);
    }
    A.SetValue(p * n + q, 0.0f);
    A.SetValue(q * n + p, 0.0f);
}

__aicore__ inline void AccumQ(LocalTensor<float>& Q, int64_t n,
                              int64_t p, int64_t q, float c, float s) {
    for (int64_t k = 0; k < n; ++k) {
        const float vkp = Q.GetValue(k * n + p);
        const float vkq = Q.GetValue(k * n + q);
        Q.SetValue(k * n + p, c * vkp - s * vkq);
        Q.SetValue(k * n + q, s * vkp + c * vkq);
    }
}

__aicore__ inline void ReorthQ(LocalTensor<float>& Q, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < j; ++k) {
            float dot = 0.0f;
            for (int64_t i = 0; i < n; ++i)
                dot += Q.GetValue(i * n + k) * Q.GetValue(i * n + j);
            for (int64_t i = 0; i < n; ++i)
                Q.SetValue(i * n + j, Q.GetValue(i * n + j) - dot * Q.GetValue(i * n + k));
        }
        float nrm = 0.0f;
        for (int64_t i = 0; i < n; ++i) { const float v = Q.GetValue(i * n + j); nrm += v * v; }
        nrm = SqrtScalar(nrm);
        if (nrm > 0.0f)
            for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + j, Q.GetValue(i * n + j) / nrm);
    }
}

__aicore__ inline void SortAscendingWithQ(LocalTensor<float>& w, LocalTensor<float>& Q, int64_t n) {
    for (int64_t i = 0; i < n - 1; ++i) {
        int64_t m = i;
        for (int64_t j = i + 1; j < n; ++j)
            if (w.GetValue(j) < w.GetValue(m)) m = j;
        if (m != i) {
            const float tw = w.GetValue(i); w.SetValue(i, w.GetValue(m)); w.SetValue(m, tw);
            for (int64_t k = 0; k < n; ++k) {
                const float a = Q.GetValue(k * n + i), b = Q.GetValue(k * n + m);
                Q.SetValue(k * n + i, b); Q.SetValue(k * n + m, a);
            }
        }
    }
}

__aicore__ inline float LoadAeff(GM_ADDR Agm, int64_t i, int64_t j, int64_t n,
                                 int64_t stride, uint32_t uplo) {

    const float aij = ((__gm__ float*)Agm)[i * stride + j];
    const float aji = ((__gm__ float*)Agm)[j * stride + i];
    if (uplo == 0) {
        return (i >= j) ? aij : aji;
    }
    return (i <= j) ? aij : aji;
}















struct TwoFloat;

__aicore__ inline float tf_hi(TwoFloat a) { return a.hi; }
__aicore__ inline TwoFloat tf_mk(float h) { TwoFloat r; r.hi = h; r.lo = 0.0f; return r; }



__aicore__ inline TwoFloat tf_two_sum(float a, float b) {
    TwoFloat r;
    r.hi = a + b;
    const float bv = r.hi - a;
    const float av = r.hi - bv;
    r.lo = (a - av) + (b - bv);
    return r;
}



__aicore__ inline TwoFloat tf_two_prod(float a, float b) {
    const float SPLIT = 4097.0f;
    TwoFloat r;
    r.hi = a * b;
    float ca = SPLIT * a, da = ca - a, ah = ca - da, al = a - ah;
    float cb = SPLIT * b, db = cb - b, bh = cb - db, bl = b - bh;
    r.lo = (((ah * bh - r.hi) + ah * bl + al * bh) + al * bl);
    return r;
}


__aicore__ inline TwoFloat tf_quick_two_sum(float a, float b) {
    TwoFloat r;
    r.hi = a + b;
    r.lo = b - (r.hi - a);
    return r;
}



__aicore__ inline TwoFloat tf_add(TwoFloat a, TwoFloat b) {
    TwoFloat s = tf_two_sum(a.hi, b.hi);
    TwoFloat t = tf_two_sum(a.lo, b.lo);
    float s2 = s.lo + t.hi;
    TwoFloat q1 = tf_quick_two_sum(s.hi, s2);
    float s3 = q1.lo + t.lo;
    return tf_quick_two_sum(q1.hi, s3);
}

__aicore__ inline TwoFloat tf_add_f(TwoFloat a, float b) {



    TwoFloat s = tf_two_sum(a.hi, b);
    return tf_two_sum(s.hi, s.lo + a.lo);
}

__aicore__ inline TwoFloat tf_sub(TwoFloat a, TwoFloat b) {
    TwoFloat nb; nb.hi = -b.hi; nb.lo = -b.lo;
    return tf_add(a, nb);
}

__aicore__ inline TwoFloat tf_sub_f(TwoFloat a, float b) { return tf_add_f(a, -b); }

__aicore__ inline TwoFloat tf_neg(TwoFloat a) { TwoFloat r; r.hi = -a.hi; r.lo = -a.lo; return r; }

__aicore__ inline TwoFloat tf_mul(TwoFloat a, TwoFloat b) {


    TwoFloat p  = tf_two_prod(a.hi, b.hi);
    TwoFloat t1 = tf_two_prod(a.hi, b.lo);
    TwoFloat t2 = tf_two_prod(a.lo, b.hi);
    TwoFloat u  = tf_add(t1, t2);
    TwoFloat s  = tf_add_f(p, u.hi);
    TwoFloat r;
    r.hi = s.hi;
    r.lo = s.lo + u.lo;
    return tf_two_sum(r.hi, r.lo);
}

__aicore__ inline TwoFloat tf_mul_f(TwoFloat a, float b) {

    TwoFloat p = tf_two_prod(a.hi, b);
    return tf_two_sum(p.hi, p.lo + a.lo * b);
}



__aicore__ inline TwoFloat tf_sqrt(TwoFloat a) {


    TwoFloat r;




    if (a.hi == 0.0f && a.lo == 0.0f) { TwoFloat z; z.hi = 0.0f; z.lo = 0.0f; return z; }
    const float y0 = SqrtScalar(a.hi);
    const float num = a.hi + a.lo;
    const float y1 = 0.5f * (y0 + num / y0);
    const float y2 = 0.5f * (y1 + num / y1);
    TwoFloat r1 = tf_two_prod(y2, y2);
    TwoFloat resid = tf_sub(a, r1);
    (void)r;

    return tf_two_sum(y2, resid.hi / (2.0f * y2));
}

__aicore__ inline float tf_abs(TwoFloat a) { return (a.hi >= 0.0f) ? a.hi : -a.hi; }
__aicore__ inline float tf_abs_lo(TwoFloat a) { return (a.hi < 0.0f) ? -a.hi : a.hi; }

__aicore__ inline TwoFloat tf_abs2(TwoFloat a) {
    TwoFloat r; r.hi = (a.hi >= 0.0f) ? a.hi : -a.hi; r.lo = (a.hi >= 0.0f) ? a.lo : -a.lo; return r;
}








__aicore__ inline TwoFloat tf_div(TwoFloat a, TwoFloat b) {


    const float q0 = a.hi / b.hi;
    TwoFloat r = tf_sub(a, tf_mul_f(b, q0));
    const float c = r.hi / b.hi;
    return tf_two_sum(q0, c);
}
__aicore__ inline TwoFloat tf_div_f(TwoFloat a, float b) { return tf_div(a, tf_mk(b)); }
__aicore__ inline TwoFloat tf_inv(TwoFloat a)            { return tf_div(tf_mk(1.0f), a); }
__aicore__ inline TwoFloat tf_asqrt_f(TwoFloat a)        { return tf_sqrt(a); }

struct Df { TwoFloat h, l; };


__aicore__ inline void qw_ts(float a, float b, float& s, float& e) {
    s = a + b;
    const float bv = s - a;
    const float av = s - bv;
    e = (a - av) + (b - bv);
}

__aicore__ inline void qw_tp(float a, float b, float& p, float& e) {
    const float SPLIT = 4097.0f;
    const float ca = SPLIT * a, cb = SPLIT * b;
    const float ah = ca - (ca - a), al = a - ah;
    const float bh = cb - (cb - b), bl = b - bh;
    p = a * b;
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}



__aicore__ inline void qw_ts2(TwoFloat a, TwoFloat b, TwoFloat& s, TwoFloat& e) {
    float h0, t0, h1, t1, Q, r0, r1, sl;
    qw_ts(a.hi, b.hi, h0, t0);
    qw_ts(a.lo, b.lo, h1, t1);
    Q = t1;
    qw_ts(h1, Q, Q, r0);
    qw_ts(t0, Q, Q, r1);
    qw_ts(h0, Q, Q, sl);
    s.hi = Q; s.lo = sl;
    e.hi = r1; e.lo = r0;
}

__aicore__ inline Df df_mk(float v) { Df r; r.h = tf_mk(v); r.l = tf_mk(0.0f); return r; }
__aicore__ inline Df df_mk2(TwoFloat v) { Df r; r.h = v; r.l = tf_mk(0.0f); return r; }

__aicore__ inline Df df_mk3(float a, float b) {
    Df r; r.h.hi = a; r.h.lo = b; r.l = tf_mk(0.0f); return r;
}
__aicore__ inline Df df_neg(Df a) { Df r; r.h = tf_neg(a.h); r.l = tf_neg(a.l); return r; }

__aicore__ inline Df df_add(Df a, Df b) {
    TwoFloat s, e;
    qw_ts2(a.h, b.h, s, e);
    TwoFloat t  = tf_add(a.l, b.l);
    TwoFloat lo = tf_add(e, t);
    TwoFloat hi = tf_add(s, lo);
    Df r; r.h = hi; r.l = tf_sub(lo, tf_sub(hi, s));
    return r;
}
__aicore__ inline Df df_sub(Df a, Df b) { return df_add(a, df_neg(b)); }
__aicore__ inline Df df_add_f(Df a, float v) { return df_add(a, df_mk(v)); }

__aicore__ inline Df df_mul(Df a, Df b) {

    float p, pe, c1, c1e, c2, c2e, c3, c3e;
    qw_tp(a.h.hi, b.h.hi, p, pe);
    qw_tp(a.h.hi, b.h.lo, c1, c1e);
    qw_tp(a.h.lo, b.h.hi, c2, c2e);
    qw_tp(a.h.lo, b.h.lo, c3, c3e);
    Df C = df_mk3(c1, c1e);
    C = df_add(C, df_mk3(c2, c2e));
    C = df_add(C, df_mk3(c3, c3e));
    C = df_add(C, df_mk2(tf_mul(a.h, b.l)));
    C = df_add(C, df_mk2(tf_mul(a.l, b.h)));
    return df_add(df_mk3(p, pe), C);
}
__aicore__ inline Df df_mul_f(Df a, float v) { return df_mul(a, df_mk(v)); }


__aicore__ inline Df df_div(Df a, Df b) {
    TwoFloat q0 = tf_div(a.h, b.h);
    Df r = df_sub(a, df_mul(df_mk2(q0), b));
    TwoFloat c = tf_div(r.h, b.h);
    return df_add(df_mk2(q0), df_mk2(c));
}
__aicore__ inline Df df_sqrt(Df a) {
    if (a.h.hi == 0.0f && a.h.lo == 0.0f && a.l.hi == 0.0f && a.l.lo == 0.0f) return df_mk(0.0f);
    TwoFloat s0 = tf_sqrt(a.h);
    Df r = df_sub(a, df_mul(df_mk2(s0), df_mk2(s0)));
    TwoFloat c = tf_div(r.h, tf_mul_f(s0, 2.0f));
    return df_add(df_mk2(s0), df_mk2(c));
}


__aicore__ inline Df df_get(const TfCtx& t, int64_t hb, int64_t lb, int64_t idx) {
    Df r; r.h = tf_get(t, hb + idx); r.l = tf_get(t, lb + idx); return r;
}
__aicore__ inline void df_set(const TfCtx& t, int64_t hb, int64_t lb, int64_t idx, Df v) {
    tf_set(t, hb + idx, v.h); tf_set(t, lb + idx, v.l);
}


__aicore__ inline TwoFloat tf_copysign(TwoFloat mag, TwoFloat sign) {
    TwoFloat m; m.hi = (mag.hi >= 0.0f) ? mag.hi : -mag.hi;
    m.lo = (mag.hi >= 0.0f) ? mag.lo : -mag.lo;
    if (sign.hi >= 0.0f) return m;
    TwoFloat r; r.hi = -m.hi; r.lo = -m.lo; return r;
}





__aicore__ inline bool tf_lt(const TwoFloat& a, const TwoFloat& b) {
    if (a.hi < b.hi) return true;
    if (a.hi > b.hi) return false;
    return a.lo < b.lo;
}
__aicore__ inline bool tf_le(const TwoFloat& a, const TwoFloat& b) {
    if (a.hi < b.hi) return true;
    if (a.hi > b.hi) return false;
    return a.lo <= b.lo;
}





__aicore__ inline TwoFloat tf_get(const TfCtx& c, int64_t idx) {
    TwoFloat r;
    if (c.ub != nullptr) {
        r.hi = c.ub->GetValue(2 * idx);
        r.lo = c.ub->GetValue(2 * idx + 1);
    } else {
        r.hi = c.gm[2 * idx];
        r.lo = c.gm[2 * idx + 1];
    }
    return r;
}
__aicore__ inline void tf_set(const TfCtx& c, int64_t idx, TwoFloat v) {
    if (c.ub != nullptr) {
        c.ub->SetValue(2 * idx, v.hi);
        c.ub->SetValue(2 * idx + 1, v.lo);
    } else {
        c.gm[2 * idx] = v.hi;
        c.gm[2 * idx + 1] = v.lo;
    }
}




__aicore__ inline TwoFloat M1DDlapy2(TwoFloat x, TwoFloat y) {
    return tf_sqrt(tf_add(tf_mul(x, x), tf_mul(y, y)));
}




__aicore__ inline void M1DDlartg(TwoFloat f, TwoFloat g, TwoFloat& c, TwoFloat& s, TwoFloat& rr) {
    if (g.hi == 0.0f) { c = tf_mk(1.0f); s = tf_mk(0.0f); rr = f; return; }
    if (f.hi == 0.0f) {
        c  = tf_mk(0.0f);
        s  = tf_mk(g.hi >= 0.0f ? 1.0f : -1.0f);
        rr = tf_mk(tf_abs(g));
        return;
    }
    const float f1 = tf_abs(f);
    TwoFloat d = tf_sqrt(tf_add(tf_mul(f, f), tf_mul(g, g)));

    c  = tf_div(tf_copysign(f, tf_mk(1.0f)), d);
    rr = tf_mul_f(d, (f.hi >= 0.0f) ? 1.0f : -1.0f);
    s  = tf_div(g, rr);
    (void)f1;
}




__aicore__ inline void M1DDlaev2(TwoFloat a, TwoFloat b, TwoFloat cc,
                                 TwoFloat& rt1, TwoFloat& rt2, TwoFloat& cs1, TwoFloat& sn1) {
    TwoFloat sm = tf_add(a, cc);
    TwoFloat df = tf_sub(a, cc);
    TwoFloat adf2f = tf_copysign(df, tf_mk(1.0f));
    TwoFloat tb = tf_add(b, b);
    TwoFloat ab2f = tf_copysign(tb, tf_mk(1.0f));
    const float adf = adf2f.hi;
    const float ab  = ab2f.hi;
    TwoFloat acmx, acmn;
    if (tf_abs(a) > tf_abs(cc)) { acmx = a; acmn = cc; } else { acmx = cc; acmn = a; }

    TwoFloat rt;
    if (adf > ab) {
        TwoFloat r0 = tf_div(ab2f, adf2f);
        rt = tf_mul(adf2f, tf_sqrt(tf_add_f(tf_mul(r0, r0), 1.0f)));
    } else if (adf < ab) {
        TwoFloat r0 = tf_div(adf2f, ab2f);
        rt = tf_mul(ab2f, tf_sqrt(tf_add_f(tf_mul(r0, r0), 1.0f)));
    } else {
        rt = tf_mul_f(ab2f, 1.41421356f);
    }

    int sgn1;
    if (sm.hi < 0.0f)      { rt1 = tf_mul_f(tf_sub(sm, rt), 0.5f); sgn1 = -1; }
    else if (sm.hi > 0.0f) { rt1 = tf_mul_f(tf_add(sm, rt), 0.5f); sgn1 =  1; }
    else                   { rt1 = tf_mul_f(rt, 0.5f);             sgn1 =  1; }

    if (sm.hi != 0.0f) {
        TwoFloat x1 = tf_div(acmx, rt1);
        TwoFloat x3 = tf_div(b, rt1);
        rt2 = tf_sub(tf_mul(x1, acmn), tf_mul(x3, b));
    } else {
        rt2 = tf_mul_f(rt, -0.5f);
    }

    int sgn2;
    TwoFloat cs;
    if (df.hi >= 0.0f) { cs = tf_add(df, rt); sgn2 =  1; }
    else               { cs = tf_sub(df, rt); sgn2 = -1; }
    const float acs = tf_abs(cs);
    if (acs > ab) {
        TwoFloat ct = tf_div(tf_neg(tb), cs);
        sn1 = tf_inv(tf_sqrt(tf_add_f(tf_mul(ct, ct), 1.0f)));
        cs1 = tf_mul(ct, sn1);
    } else {
        if (ab == 0.0f) { cs1 = tf_mk(1.0f); sn1 = tf_mk(0.0f); }
        else {
            TwoFloat tn = tf_div(tf_neg(cs), tb);
            cs1 = tf_inv(tf_sqrt(tf_add_f(tf_mul(tn, tn), 1.0f)));
            sn1 = tf_mul(tn, cs1);
        }
    }
    if (sgn1 == sgn2) { TwoFloat tmp = cs1; cs1 = tf_neg(sn1); sn1 = tmp; }
}







__aicore__ inline void M1DDlaed5(int64_t I, const TfCtx& t, int64_t DB, int64_t ZB,
                                 TwoFloat rho, TwoFloat& dlam, TwoFloat& delta1, TwoFloat& delta2) {
    const TwoFloat d1   = tf_get(t, DB + 1);
    const TwoFloat d2   = tf_get(t, DB + 2);
    const TwoFloat z1   = tf_get(t, ZB + 1);
    const TwoFloat z2   = tf_get(t, ZB + 2);
    const TwoFloat z1sq = tf_mul(z1, z1);
    const TwoFloat z2sq = tf_mul(z2, z2);
    const TwoFloat del  = tf_sub(d2, d1);
    TwoFloat tau, dd1, dd2;
    if (I == 1) {
        const TwoFloat w = tf_add(tf_mk(1.0f),
            tf_div(tf_mul(tf_mul_f(rho, 2.0f), tf_sub(z2sq, z1sq)), del));
        if (w.hi > 0.0f) {
            const TwoFloat b  = tf_add(del, tf_mul(rho, tf_add(z1sq, z2sq)));
            const TwoFloat cc = tf_mul(tf_mul(rho, z1sq), del);
            const TwoFloat rt = tf_sqrt(tf_abs2(tf_sub(tf_mul(b, b), tf_mul_f(cc, 4.0f))));
            tau  = tf_div(tf_mul_f(cc, 2.0f), tf_add(b, rt));
            dlam = tf_add(d1, tau);
            dd1  = tf_div(tf_neg(z1), tau);
            dd2  = tf_div(z2, tf_sub(del, tau));
        } else {
            const TwoFloat b  = tf_add(tf_neg(del), tf_mul(rho, tf_add(z1sq, z2sq)));
            const TwoFloat cc = tf_mul(tf_mul(rho, z2sq), del);
            const TwoFloat rt = tf_sqrt(tf_add(tf_mul(b, b), tf_mul_f(cc, 4.0f)));
            tau  = (b.hi > 0.0f) ? tf_div(tf_mul_f(tf_neg(cc), 2.0f), tf_add(b, rt))
                                 : tf_div_f(tf_sub(b, rt), 2.0f);
            dlam = tf_add(d2, tau);
            dd1  = tf_div(tf_neg(z1), tf_add(del, tau));
            dd2  = tf_div(tf_neg(z2), tau);
        }
    } else {
        const TwoFloat b  = tf_add(tf_neg(del), tf_mul(rho, tf_add(z1sq, z2sq)));
        const TwoFloat cc = tf_mul(tf_mul(rho, z2sq), del);
        const TwoFloat rt = tf_sqrt(tf_add(tf_mul(b, b), tf_mul_f(cc, 4.0f)));
        tau  = (b.hi > 0.0f) ? tf_div_f(tf_add(b, rt), 2.0f)
                             : tf_div(tf_mul_f(cc, 2.0f), tf_add(tf_neg(b), rt));
        dlam = tf_add(d2, tau);
        dd1  = tf_div(tf_neg(z1), tf_add(del, tau));
        dd2  = tf_div(tf_neg(z2), tau);
    }
    const TwoFloat nrm = tf_sqrt(tf_add(tf_mul(dd1, dd1), tf_mul(dd2, dd2)));
    delta1 = tf_div(dd1, nrm);
    delta2 = tf_div(dd2, nrm);
}


__aicore__ inline void M1DDlasr(const TfCtx& t, int64_t ZB, int64_t CB, int64_t SB,
                                int64_t l, int64_t mm, int64_t ldZ, bool backward) {
    const int64_t kkStart = backward ? (mm - 2) : 0;
    const int64_t kkEnd   = backward ? -1 : (mm - 1);
    const int64_t kkStep  = backward ? -1 : 1;
    for (int64_t kk = kkStart; kk != kkEnd; kk += kkStep) {
        const int64_t i1 = l + kk;
        const int64_t i2 = i1 + 1;
        TwoFloat c  = tf_get(t, CB + i1);
        TwoFloat sn = tf_get(t, SB + i1);
        if (t.ub != nullptr && (ldZ == 15 || ldZ == 16) && ZB == ldZ * ldZ) {

            LocalTensor<float> x = (*t.ub)[0], y = (*t.ub)[16];
            LocalTensor<float> ax = (*t.ub)[32], by = (*t.ub)[48];
            for (int64_t k = 0; k < ldZ; ++k) {
                const float av = tf_get(t, ZB + k * ldZ + i1 - 1).hi;
                const float bv = tf_get(t, ZB + k * ldZ + i2 - 1).hi;
                x.SetValue(k, av); y.SetValue(k, bv);
                ax.SetValue(k, c.hi * av); by.SetValue(k, c.hi * bv);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
            AscendC::Axpy(ax, y, sn.hi, (uint32_t)ldZ);
            AscendC::Axpy(by, x, -sn.hi, (uint32_t)ldZ);
            SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
            for (int64_t k = 0; k < ldZ; ++k) {
                tf_set(t, ZB + k * ldZ + i1 - 1, tf_mk(ax.GetValue(k)));
                tf_set(t, ZB + k * ldZ + i2 - 1, tf_mk(by.GetValue(k)));
            }
            continue;
        }
        for (int64_t k = 1; k <= ldZ; ++k) {
            TwoFloat a = tf_get(t, ZB + (k - 1) * ldZ + (i1 - 1));
            TwoFloat b = tf_get(t, ZB + (k - 1) * ldZ + (i2 - 1));
            tf_set(t, ZB + (k - 1) * ldZ + (i1 - 1), tf_add(tf_mul(c, a), tf_mul(sn, b)));
            tf_set(t, ZB + (k - 1) * ldZ + (i2 - 1), tf_add(tf_mul(tf_neg(sn), a), tf_mul(c, b)));
        }
    }
}


__aicore__ inline void M1DDsteqr(const TfCtx& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ) {
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, ZB + (i - 1) * ldZ + (j - 1), tf_mk(i == j ? 1.0f : 0.0f));

    const float EPS_F   = 1.1102230246251565e-16f;
    const float EPS2F   = 1.2325951644078309e-32f;
    const float SAFMIN  = 1.1754944e-38f;

    const int64_t NMAXIT = n * 30;
    int64_t JTOT = 0;
    int64_t L1 = 1;
    const int64_t NM1 = n - 1;

    while (true) {

        if (L1 > n) break;
        if (L1 > 1) tf_set(t, EB + (L1 - 1), tf_mk(0.0f));
        int64_t M = n;
        if (L1 <= NM1) {
            for (int64_t m = L1; m <= NM1; ++m) {
                float tst = tf_abs(tf_get(t, EB + m));
                if (tst == 0.0f) { M = m; break; }
                float dm  = tf_abs(tf_get(t, DB + m));
                float dm1 = tf_abs(tf_get(t, DB + m + 1));
                if (tst <= SqrtScalar(dm) * SqrtScalar(dm1) * EPS_F) {
                    tf_set(t, EB + m, tf_mk(0.0f)); M = m; break;
                }
            }
        }

        int64_t L = L1, LSV = L, LEND = M, LENDSV = LEND;
        L1 = M + 1;
        if (LEND == L) continue;
        if (tf_abs(tf_get(t, DB + LEND)) < tf_abs(tf_get(t, DB + L))) {
            LEND = LSV; L = LENDSV;
        }
        if (LEND > L) {

            while (true) {
                M = LEND;
                if (L != LEND) {
                    for (int64_t m = L; m < LEND; ++m) {
                        TwoFloat em = tf_get(t, EB + m);
                        float tst = tf_mul(em, em).hi;
                        float dm  = tf_abs(tf_get(t, DB + m));
                        float dm1 = tf_abs(tf_get(t, DB + m + 1));
                        if (tst <= EPS2F * dm * dm1 + SAFMIN) { M = m; break; }
                    }
                }
                if (M < LEND) tf_set(t, EB + M, tf_mk(0.0f));
                TwoFloat P = tf_get(t, DB + L);
                if (M == L) {
                    tf_set(t, DB + L, P);
                    L += 1;
                    if (L <= LEND) continue;
                    break;
                }
                if (M == L + 1) {
                    TwoFloat RT1, RT2, Cc, Ss_;
                    M1DDlaev2(tf_get(t, DB + L), tf_get(t, EB + L),
                              tf_get(t, DB + L + 1), RT1, RT2, Cc, Ss_);
                    tf_set(t, CB + L, Cc); tf_set(t, SB + L, Ss_);
                    M1DDlasr(t, ZB, CB, SB, L, 2, ldZ, true);
                    tf_set(t, DB + L, RT1); tf_set(t, DB + L + 1, RT2);
                    tf_set(t, EB + L, tf_mk(0.0f));
                    L += 2;
                    if (L <= LEND) continue;
                    break;
                }
                if (JTOT == NMAXIT) break;
                JTOT += 1;
                TwoFloat G = tf_div(tf_sub(tf_get(t, DB + L + 1), P),
                                    tf_mul_f(tf_get(t, EB + L), 2.0f));
                TwoFloat RR = M1DDlapy2(G, tf_mk(1.0f));
                G = tf_add(tf_sub(tf_get(t, DB + M), P),
                           tf_div(tf_get(t, EB + L), tf_add(G, tf_copysign(RR, G))));
                TwoFloat S_ = tf_mk(1.0f), C_ = tf_mk(1.0f);
                P = tf_mk(0.0f);
                for (int64_t I = M - 1; I >= L; --I) {
                    TwoFloat F = tf_mul(S_, tf_get(t, EB + I));
                    TwoFloat B = tf_mul(C_, tf_get(t, EB + I));
                    M1DDlartg(G, F, C_, S_, RR);
                    if (I != M - 1) tf_set(t, EB + I + 1, RR);
                    G = tf_sub(tf_get(t, DB + I + 1), P);
                    TwoFloat R2 = tf_add(tf_mul(tf_sub(tf_get(t, DB + I), G), S_),
                                         tf_mul_f(tf_mul(C_, B), 2.0f));
                    P = tf_mul(S_, R2);
                    tf_set(t, DB + I + 1, tf_add(G, P));
                    G = tf_sub(tf_mul(C_, R2), B);
                    tf_set(t, CB + I, C_); tf_set(t, SB + I, tf_neg(S_));
                }
                M1DDlasr(t, ZB, CB, SB, L, M - L + 1, ldZ, true);
                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L, G);
            }
        } else {

            while (true) {
                M = LEND;
                if (L != LEND) {

                    for (int64_t m = L; m > LEND; --m) {
                        TwoFloat em1 = tf_get(t, EB + m - 1);
                        float tst = tf_mul(em1, em1).hi;
                        float dm  = tf_abs(tf_get(t, DB + m));
                        float dm1 = tf_abs(tf_get(t, DB + m - 1));
                        if (tst <= EPS2F * dm * dm1 + SAFMIN) { M = m; break; }
                    }
                }
                if (M > LEND) tf_set(t, EB + M - 1, tf_mk(0.0f));
                TwoFloat P = tf_get(t, DB + L);
                if (M == L) {
                    tf_set(t, DB + L, P);
                    L -= 1;
                    if (L >= LEND) continue;
                    break;
                }
                if (M == L - 1) {
                    TwoFloat RT1, RT2, Cc, Ss_;
                    M1DDlaev2(tf_get(t, DB + L - 1), tf_get(t, EB + L - 1),
                              tf_get(t, DB + L), RT1, RT2, Cc, Ss_);
                    tf_set(t, CB + M, Cc); tf_set(t, SB + M, Ss_);
                    M1DDlasr(t, ZB, CB, SB, L - 1, 2, ldZ, false);
                    tf_set(t, DB + L - 1, RT1); tf_set(t, DB + L, RT2);
                    tf_set(t, EB + L - 1, tf_mk(0.0f));
                    L -= 2;
                    if (L >= LEND) continue;
                    break;
                }
                if (JTOT == NMAXIT) break;
                JTOT += 1;
                TwoFloat G = tf_div(tf_sub(tf_get(t, DB + L - 1), P),
                                    tf_mul_f(tf_get(t, EB + L - 1), 2.0f));
                TwoFloat RR = M1DDlapy2(G, tf_mk(1.0f));
                G = tf_add(tf_sub(tf_get(t, DB + M), P),
                           tf_div(tf_get(t, EB + L - 1), tf_add(G, tf_copysign(RR, G))));
                TwoFloat S_ = tf_mk(1.0f), C_ = tf_mk(1.0f);
                P = tf_mk(0.0f);
                for (int64_t I = M; I < L; ++I) {
                    TwoFloat F = tf_mul(S_, tf_get(t, EB + I));
                    TwoFloat B = tf_mul(C_, tf_get(t, EB + I));
                    M1DDlartg(G, F, C_, S_, RR);
                    if (I != M) tf_set(t, EB + I - 1, RR);
                    G = tf_sub(tf_get(t, DB + I), P);
                    TwoFloat R2 = tf_add(tf_mul(tf_sub(tf_get(t, DB + I + 1), G), S_),
                                         tf_mul_f(tf_mul(C_, B), 2.0f));
                    P = tf_mul(S_, R2);
                    tf_set(t, DB + I, tf_add(G, P));
                    G = tf_sub(tf_mul(C_, R2), B);
                    tf_set(t, CB + I, C_); tf_set(t, SB + I, S_);
                }
                M1DDlasr(t, ZB, CB, SB, M, L - M + 1, ldZ, false);
                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L - 1, G);
            }
        }
    }
}








__aicore__ inline void M1DDlaed6(int64_t kniter, bool orgati, TwoFloat rho,
                                 const TfCtx& t, int64_t DB, int64_t ZB,
                                 TwoFloat finit, TwoFloat& tauOut, int64_t& infoOut) {

    const TwoFloat eps = tf_mk(2.220446049250313e-16f);

    TwoFloat lbd, ubd;
    if (orgati) { lbd = tf_get(t, DB + 2); ubd = tf_get(t, DB + 3); }
    else        { lbd = tf_get(t, DB + 1); ubd = tf_get(t, DB + 2); }
    if (finit.hi < 0.0f) lbd = tf_mk(0.0f);
    else                 ubd = tf_mk(0.0f);

    int64_t niter = 1;
    TwoFloat tau = tf_mk(0.0f);
    TwoFloat temp;

    if (kniter == 2) {
        const TwoFloat d1 = tf_get(t, DB + 1);
        const TwoFloat d2 = tf_get(t, DB + 2);
        const TwoFloat d3 = tf_get(t, DB + 3);
        const TwoFloat z1 = tf_get(t, ZB + 1);
        const TwoFloat z2 = tf_get(t, ZB + 2);
        const TwoFloat z3 = tf_get(t, ZB + 3);
        TwoFloat cc, a, b;
        if (orgati) {
            temp = tf_div_f(tf_sub(d3, d2), 2.0f);
            cc = tf_add(rho, tf_div(z1, tf_sub(tf_sub(d1, d2), temp)));
            a  = tf_add(tf_mul(cc, tf_add(d2, d3)), tf_add(z2, z3));
            b  = tf_add(tf_mul(tf_mul(cc, d2), d3),
                        tf_add(tf_mul(z2, d3), tf_mul(z3, d2)));
        } else {
            temp = tf_div_f(tf_sub(d1, d2), 2.0f);
            cc = tf_add(rho, tf_div(z3, tf_sub(tf_sub(d3, d2), temp)));
            a  = tf_add(tf_mul(cc, tf_add(d1, d2)), tf_add(z1, z2));
            b  = tf_add(tf_mul(tf_mul(cc, d1), d2),
                        tf_add(tf_mul(z1, d2), tf_mul(z2, d1)));
        }

        temp = tf_abs2(a);
        const TwoFloat babs = tf_abs2(b);
        const TwoFloat cabs = tf_abs2(cc);
        if (babs.hi > temp.hi) temp = babs;
        if (cabs.hi > temp.hi) temp = cabs;
        a  = tf_div(a, temp);
        b  = tf_div(b, temp);
        cc = tf_div(cc, temp);
        if (cc.hi == 0.0f) {
            tau = tf_div(b, a);
        } else if (a.hi <= 0.0f) {
            tau = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                        tf_mul(tf_mul_f(b, 4.0f), cc))))),
                        tf_mul_f(cc, 2.0f));
        } else {
            tau = tf_div(tf_mul_f(b, 2.0f),
                        tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                        tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
        if (tau.hi < lbd.hi || tau.hi > ubd.hi) {
            tau = tf_div_f(tf_add(lbd, ubd), 2.0f);
        }
        if (d1.hi == tau.hi || d2.hi == tau.hi || d3.hi == tau.hi) {
            tau = tf_mk(0.0f);
        } else {
            temp = tf_add(tf_add(tf_add(finit,
                        tf_div(tf_mul(tau, z1), tf_mul(d1, tf_sub(d1, tau)))),
                        tf_div(tf_mul(tau, z2), tf_mul(d2, tf_sub(d2, tau)))),
                        tf_div(tf_mul(tau, z3), tf_mul(d3, tf_sub(d3, tau))));
            if (temp.hi <= 0.0f) lbd = tau;
            else                 ubd = tau;
            if (tf_abs2(finit).hi <= tf_abs2(temp).hi) tau = tf_mk(0.0f);
        }
    }






    const float small1 = 7.523163e-37f;
    const float sminv1 = 1.329228e36f;
    const float small2 = 0.0f;
    const float sminv2 = 3.402823e38f;

    if (orgati) {
        const TwoFloat t2 = tf_abs2(tf_sub(tf_get(t, DB + 2), tau));
        const TwoFloat t3 = tf_abs2(tf_sub(tf_get(t, DB + 3), tau));
        temp = (t2.hi <= t3.hi) ? t2 : t3;
    } else {
        const TwoFloat t1 = tf_abs2(tf_sub(tf_get(t, DB + 1), tau));
        const TwoFloat t2 = tf_abs2(tf_sub(tf_get(t, DB + 2), tau));
        temp = (t1.hi <= t2.hi) ? t1 : t2;
    }

    bool scale = false;
    TwoFloat dscale[4];
    TwoFloat zscale[4];
    float sclfac = 1.0f;
    float sclinv = 1.0f;
    if (temp.hi <= small1) {
        scale = true;
        if (temp.hi <= small2) { sclfac = sminv2; sclinv = small2; }
        else                   { sclfac = sminv1; sclinv = small1; }
        for (int64_t i = 1; i <= 3; ++i) {
            dscale[i] = tf_mul_f(tf_get(t, DB + i), sclfac);
            zscale[i] = tf_mul_f(tf_get(t, ZB + i), sclfac);
        }
        tau = tf_mul_f(tau, sclfac);
        lbd = tf_mul_f(lbd, sclfac);
        ubd = tf_mul_f(ubd, sclfac);
    } else {
        for (int64_t i = 1; i <= 3; ++i) {
            dscale[i] = tf_get(t, DB + i);
            zscale[i] = tf_get(t, ZB + i);
        }
    }


    int64_t info = 0;
    TwoFloat fc = tf_mk(0.0f);
    TwoFloat df = tf_mk(0.0f);
    TwoFloat ddf = tf_mk(0.0f);
    for (int64_t i = 1; i <= 3; ++i) {
        const TwoFloat t0 = tf_div(tf_mk(1.0f), tf_sub(dscale[i], tau));
        const TwoFloat t1 = tf_mul(zscale[i], t0);
        const TwoFloat t2 = tf_mul(t1, t0);
        const TwoFloat t3 = tf_mul(t2, t0);
        fc  = tf_add(fc, tf_div(t1, dscale[i]));
        df  = tf_add(df, t2);
        ddf = tf_add(ddf, t3);
    }
    TwoFloat f = tf_add(finit, tf_mul(tau, fc));
    if (tf_abs2(f).hi <= 0.0f) {
        if (scale) tau = tf_mul_f(tau, sclinv);
        tauOut = tau;
        infoOut = info;
        return;
    }
    if (f.hi <= 0.0f) lbd = tau;
    else              ubd = tau;

    const int64_t iter = niter + 1;
    bool converged = false;
    for (int64_t niter = iter; niter <= 40; ++niter) {
        TwoFloat tp1, tp2;
        if (orgati) {
            tp1 = tf_sub(dscale[2], tau);
            tp2 = tf_sub(dscale[3], tau);
        } else {
            tp1 = tf_sub(dscale[1], tau);
            tp2 = tf_sub(dscale[2], tau);
        }
        TwoFloat a  = tf_sub(tf_mul(tf_add(tp1, tp2), f), tf_mul(tf_mul(tp1, tp2), df));
        TwoFloat b  = tf_mul(tf_mul(tp1, tp2), f);
        TwoFloat cc = tf_add(tf_sub(f, tf_mul(tf_add(tp1, tp2), df)),
                             tf_mul(tf_mul(tp1, tp2), ddf));
        temp = tf_abs2(a);
        const TwoFloat babs = tf_abs2(b);
        const TwoFloat cabs = tf_abs2(cc);
        if (babs.hi > temp.hi) temp = babs;
        if (cabs.hi > temp.hi) temp = cabs;
        a  = tf_div(a, temp);
        b  = tf_div(b, temp);
        cc = tf_div(cc, temp);
        TwoFloat eta;
        if (cc.hi == 0.0f) {
            eta = tf_div(b, a);
        } else if (a.hi <= 0.0f) {
            eta = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                         tf_mul(tf_mul_f(b, 4.0f), cc))))),
                         tf_mul_f(cc, 2.0f));
        } else {
            eta = tf_div(tf_mul_f(b, 2.0f),
                         tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                         tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
        if (tf_mul(f, eta).hi >= 0.0f) eta = tf_div(tf_neg(f), df);
        tau = tf_add(tau, eta);
        if (tau.hi < lbd.hi || tau.hi > ubd.hi) tau = tf_div_f(tf_add(lbd, ubd), 2.0f);

        fc = tf_mk(0.0f);
        TwoFloat erretm = tf_mk(0.0f);
        df = tf_mk(0.0f);
        ddf = tf_mk(0.0f);
        bool hit = false;
        for (int64_t i = 1; i <= 3; ++i) {
            if (tf_sub(dscale[i], tau).hi != 0.0f) {
                const TwoFloat t0 = tf_div(tf_mk(1.0f), tf_sub(dscale[i], tau));
                const TwoFloat t1 = tf_mul(zscale[i], t0);
                const TwoFloat t2 = tf_mul(t1, t0);
                const TwoFloat t3 = tf_mul(t2, t0);
                const TwoFloat t4 = tf_div(t1, dscale[i]);
                fc     = tf_add(fc, t4);
                erretm = tf_add(erretm, tf_abs2(t4));
                df     = tf_add(df, t2);
                ddf    = tf_add(ddf, t3);
            } else {
                hit = true;
                break;
            }
        }
        if (hit) { converged = true; break; }

        f = tf_add(finit, tf_mul(tau, fc));
        erretm = tf_add(tf_mul_f(tf_add(tf_abs2(finit),
                        tf_mul(tf_abs2(tau), erretm)), 8.0f),
                        tf_mul(tf_abs2(tau), df));
        const TwoFloat tolr = tf_mul(tf_mul_f(eps, 4.0f), erretm);
        if (tf_abs2(f).hi <= tolr.hi ||
            tf_sub(ubd, lbd).hi <= tf_mul(tf_mul_f(eps, 4.0f), tf_abs2(tau)).hi) {
            converged = true;
            break;
        }
        if (f.hi <= 0.0f) lbd = tau;
        else              ubd = tau;
    }
    if (!converged) info = 1;
    if (scale) tau = tf_mul_f(tau, sclinv);
    tauOut = tau;
    infoOut = info;
}










































// [W434] W392 secular-sum machinery, verbatim from w392-secular-vec
// ===== w388: planar two-float mirror of DELTAB (dedicated UB tile) + vectorised Newton step =====
// The Newton step of M1DDlaed4 is `DELTAB[j] -= eta` for every pole j: 4n scalar
// tensor accesses per iteration, once per column.  The subtract is elementwise
// and tf_sub(a,b) is a pure function of (a,b), so running it as vector ops over
// a planar (hi / lo) copy of DELTAB is bit-identical to the scalar loop -- only
// the access width changes.  The summation loops stay scalar on purpose, so the
// summation order (and therefore the converged tau) is untouched.
constexpr int64_t kDvChunk = 64;   // one 256 B vector op

struct DeltaV {
    LocalTensor<float>* ub;   // dedicated planar tile; nullptr => legacy scalar path
    TfCtx ctx;                // fallback: interleaved view of the same slots
    int64_t base;             // fallback base
    int64_t hi, lo;           // planar DELTAB[j], slot j (j = 1..n)
    int64_t dHi, dLo;         // planar snapshot of the (constant) poles D[j]
    int64_t tmp;              // 14 chunk-sized scratch vectors (M1DDvSubConst needs 10)
    // [w392] the secular sums reuse the SAME scratch (never live together with
    // M1DDvSubConst): 30 body planes at tmp.., then 6 accumulators, the weight ramp and
    // the lane index.  zHi/zLo = planar mirror of the eigenvector column, next to tmp.
    int64_t zHi, zLo;
    int64_t aPH, aPL, aDSH, aDSL, aEH, aEL;
    int64_t wt, lid;

    __aicore__ inline TwoFloat get(int64_t j) const {
        if (ub == nullptr) return tf_get(ctx, base + j);
        TwoFloat r;
        r.hi = ub->GetValue(hi + j);
        r.lo = ub->GetValue(lo + j);
        return r;
    }
    __aicore__ inline void set(int64_t j, TwoFloat v) const {
        if (ub == nullptr) { tf_set(ctx, base + j, v); return; }
        ub->SetValue(hi + j, v.hi);
        ub->SetValue(lo + j, v.lo);
    }
};

// dst[0..count) = tf_sub(src[0..count), c), on planar hi / lo planes.
__aicore__ inline void M1DDvSubConst(const LocalTensor<float>& ub,
                                     int64_t dHi, int64_t dLo,
                                     int64_t sHi, int64_t sLo,
                                     TwoFloat c, int64_t tmp, int64_t count) {
    const int64_t C1 = tmp, C2 = tmp + kDvChunk;
    const int64_t S0 = tmp + 2 * kDvChunk, S1 = S0 + kDvChunk, S2 = S1 + kDvChunk,
                  S3 = S2 + kDvChunk, S4 = S3 + kDvChunk, S5 = S4 + kDvChunk,
                  S6 = S5 + kDvChunk, S7 = S6 + kDvChunk;
    const float nh = -c.hi, nl = -c.lo;      // nb = -c, exactly as tf_sub does
    int64_t done = 0;
    while (done < count) {
        const int64_t rem = count - done;
        const uint32_t cnt = static_cast<uint32_t>(rem < kDvChunk ? rem : kDvChunk);
        const int64_t xh = sHi + done, xl = sLo + done;
        Duplicate(ub[C1], nh, cnt);
        Duplicate(ub[C2], nl, cnt);
        // s = tf_two_sum(src.hi, -c.hi)
        Add(ub[S0], ub[xh], ub[C1], cnt);
        Sub(ub[S4], ub[S0], ub[xh], cnt);
        Sub(ub[S5], ub[S0], ub[S4], cnt);
        Sub(ub[S1], ub[xh], ub[S5], cnt);
        Sub(ub[S6], ub[C1], ub[S4], cnt);
        Add(ub[S1], ub[S1], ub[S6], cnt);
        // t = tf_two_sum(src.lo, -c.lo)
        Add(ub[S2], ub[xl], ub[C2], cnt);
        Sub(ub[S6], ub[S2], ub[xl], cnt);
        Sub(ub[S7], ub[S2], ub[S6], cnt);
        Sub(ub[S3], ub[xl], ub[S7], cnt);
        Sub(ub[S7], ub[C2], ub[S6], cnt);
        Add(ub[S3], ub[S3], ub[S7], cnt);
        // tf_add(a, nb) tail
        Add(ub[S4], ub[S1], ub[S2], cnt);          // s2    = s.lo + t.hi
        Add(ub[S5], ub[S0], ub[S4], cnt);          // q1.hi = s.hi + s2
        Sub(ub[S6], ub[S5], ub[S0], cnt);          // u     = q1.hi - s.hi
        Sub(ub[S7], ub[S4], ub[S6], cnt);          // q1.lo = s2 - u
        Add(ub[S6], ub[S7], ub[S3], cnt);          // s3    = q1.lo + t.lo
        Add(ub[dHi + done], ub[S5], ub[S6], cnt);  // r.hi  = q1.hi + s3
        Sub(ub[S7], ub[dHi + done], ub[S5], cnt);  // u2    = r.hi - q1.hi
        Sub(ub[dLo + done], ub[S6], ub[S7], cnt);  // r.lo  = s3 - u2
        done += static_cast<int64_t>(cnt);
    }
}

// [W434] DELTAB[j] -= eta.  VEC operands must start 32 B aligned (W266), so the
// 7-pole 4 B head that W392 handed to M1DDvSubConst is folded scalar and the aligned
// remainder [8, n] stays on the vector unit -- bit-identical per element.
__aicore__ inline void dvUpdate(const DeltaV& dv, int64_t n, TwoFloat eta) {
    if (dv.ub == nullptr) {
        for (int64_t j = 1; j <= n; ++j) dv.set(j, tf_sub(dv.get(j), eta));
        return;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID7);
    WaitFlag<HardEvent::S_V>(EVENT_ID7);
    const int64_t h = (n < 7) ? n : 7;
    for (int64_t j = 1; j <= h; ++j) dv.set(j, tf_sub(dv.get(j), eta));
    if (n > h)
        M1DDvSubConst(*dv.ub, dv.hi + h + 1, dv.lo + h + 1, dv.hi + h + 1, dv.lo + h + 1,
                      eta, dv.tmp, n - h);
    SetFlag<HardEvent::V_S>(EVENT_ID7);
    WaitFlag<HardEvent::V_S>(EVENT_ID7);
}

// DELTAB[j] = tf_sub(tf_sub(D[j], d1), d2)   (D[j] from the planar pole snapshot)
// DELTAB[j] = tf_sub(tf_sub(D[j], d1), d2)   (D[j] from the planar pole snapshot)
// [W434] same 32 B alignment split as dvUpdate.
__aicore__ inline void dvInit(const DeltaV& dv, int64_t n, const TfCtx& t,
                              int64_t DB, TwoFloat d1, TwoFloat d2) {
    if (dv.ub == nullptr) {
        for (int64_t j = 1; j <= n; ++j)
            dv.set(j, tf_sub(tf_sub(tf_get(t, DB + j), d1), d2));
        return;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID7);
    WaitFlag<HardEvent::S_V>(EVENT_ID7);
    const int64_t h = (n < 7) ? n : 7;
    for (int64_t j = 1; j <= h; ++j)
        dv.set(j, tf_sub(tf_sub(tf_get(t, DB + j), d1), d2));
    if (n > h) {
        M1DDvSubConst(*dv.ub, dv.hi + h + 1, dv.lo + h + 1, dv.dHi + h + 1, dv.dLo + h + 1,
                      d1, dv.tmp, n - h);
        M1DDvSubConst(*dv.ub, dv.hi + h + 1, dv.lo + h + 1, dv.hi + h + 1, dv.lo + h + 1,
                      d2, dv.tmp, n - h);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID7);
    WaitFlag<HardEvent::V_S>(EVENT_ID7);
}
// t = z/dv; psi += z*t; dpsi += t*t; err += w*(z*t)   (w = weight plane, lo == 0)
// 296 vector ops (2 Div), 30 scratch planes of 64 floats; same op order as the
// scalar TwoFloat expression => per-lane bit-identical.
// [W437] low-compensation f32 pole term: 28 vector ops instead of 296.
//   t = z.hi / delta.hi    ONE vector Div per element (no two_div / two_prod DAG)
//   p = z.hi * t           psi  term  z*t
//   q = t * t              dpsi term  t*t
//   e = p * w              err  term  w*(z*t)   (w = exact integer weight ramp)
// Each term is folded into its own (hi, lo) accumulator pair with the branchless
// Knuth two_sum => ONE level of compensation: hi carries the running sum, lo
// collects the truncation, exactly the (hi, lo) shape M1DDsecReduce merges.
// What is left is the two f32 roundings of t and p (<= 1.2e-7 relative).
// Scratch: 4 term planes + 4 two_sum temporaries out of the 30-plane block.
__aicore__ inline void M1DDsecChunk3(const LocalTensor<float>& m, int64_t zh, int64_t zl, int64_t dh, int64_t dl, int64_t w, int64_t ph, int64_t pl, int64_t dsh, int64_t dsl, int64_t eh, int64_t el, int64_t s, uint32_t cnt) {
    AscendC::Div(m[s+0], m[zh], m[dh], cnt);
    AscendC::Mul(m[s+64], m[zh], m[s+0], cnt);
    AscendC::Mul(m[s+128], m[s+0], m[s+0], cnt);
    AscendC::Mul(m[s+192], m[s+64], m[w], cnt);
    AscendC::Add(m[s+256], m[ph], m[s+64], cnt);
    AscendC::Sub(m[s+320], m[s+256], m[ph], cnt);
    AscendC::Sub(m[s+384], m[s+256], m[s+320], cnt);
    AscendC::Sub(m[s+384], m[ph], m[s+384], cnt);
    AscendC::Sub(m[s+448], m[s+64], m[s+320], cnt);
    AscendC::Add(m[s+384], m[s+384], m[s+448], cnt);
    AscendC::Add(m[pl], m[pl], m[s+384], cnt);
    AscendC::Muls(m[ph], m[s+256], 1.0f, cnt);
    AscendC::Add(m[s+256], m[dsh], m[s+128], cnt);
    AscendC::Sub(m[s+320], m[s+256], m[dsh], cnt);
    AscendC::Sub(m[s+384], m[s+256], m[s+320], cnt);
    AscendC::Sub(m[s+384], m[dsh], m[s+384], cnt);
    AscendC::Sub(m[s+448], m[s+128], m[s+320], cnt);
    AscendC::Add(m[s+384], m[s+384], m[s+448], cnt);
    AscendC::Add(m[dsl], m[dsl], m[s+384], cnt);
    AscendC::Muls(m[dsh], m[s+256], 1.0f, cnt);
    AscendC::Add(m[s+256], m[eh], m[s+192], cnt);
    AscendC::Sub(m[s+320], m[s+256], m[eh], cnt);
    AscendC::Sub(m[s+384], m[s+256], m[s+320], cnt);
    AscendC::Sub(m[s+384], m[eh], m[s+384], cnt);
    AscendC::Sub(m[s+448], m[s+192], m[s+320], cnt);
    AscendC::Add(m[s+384], m[s+384], m[s+448], cnt);
    AscendC::Add(m[el], m[el], m[s+384], cnt);
    AscendC::Muls(m[eh], m[s+256], 1.0f, cnt);
}

// psi += (z*z)/dv
// 152 vector ops (2 Div), 24 scratch planes of 64 floats; same op order as the
// scalar TwoFloat expression => per-lane bit-identical.
// [W437] low-compensation f32 pole term for psi = sum (z*z)/delta: 10 vector ops
// instead of 152.  t = z.hi/delta.hi, p = z.hi*t, then the same one-level
// Knuth two_sum fold into the (ph, pl) accumulator pair.
__aicore__ inline void M1DDsecChunk1(const LocalTensor<float>& m, int64_t zh, int64_t zl, int64_t dh, int64_t dl, int64_t ph, int64_t pl, int64_t s, uint32_t cnt) {
    AscendC::Div(m[s+0], m[zh], m[dh], cnt);
    AscendC::Mul(m[s+64], m[zh], m[s+0], cnt);
    AscendC::Add(m[s+128], m[ph], m[s+64], cnt);
    AscendC::Sub(m[s+192], m[s+128], m[ph], cnt);
    AscendC::Sub(m[s+256], m[s+128], m[s+192], cnt);
    AscendC::Sub(m[s+256], m[ph], m[s+256], cnt);
    AscendC::Sub(m[s+320], m[s+64], m[s+192], cnt);
    AscendC::Add(m[s+256], m[s+256], m[s+320], cnt);
    AscendC::Add(m[pl], m[pl], m[s+256], cnt);
    AscendC::Muls(m[ph], m[s+128], 1.0f, cnt);
}

// ===== w392: reorder-only vectorised secular sums (64-lane chunks) =====
// The eight summation loops of M1DDlaed4 / M1DDlaed4EvalILess are the same geometry:
//   t = z/DELTAB[j]; psi += z*t; dpsi += t*t; err += running psi   (or psi += z*z/DELTAB[j])
// Each lane of a chunk is evaluated with the *scalar* TwoFloat RTL sequence (same op
// order => bit-identical per lane); the chunk sums are folded lane-wise over chunks and
// then reduced by a 6-level tree, so only the SUMMATION order changes (w391 sec 4:
// worst relative |dlambda| = 2.6e-13 over 800 trials, 10.3 orders inside the tolerance).
// `err` is the running (prefix) sum: sum_{j<=m} psi_j = sum_l (m-l+1) a_l, so it becomes a
// weighted dot with an exact small-integer weight plane -- no prefix scan, no extra pass.
// Barrier-free: the chunk bodies are straight-line AscendC Add/Sub/Mul/Div/Muls runs and
// the only synchronisation is one S_V .. V_S pair per call site (the M1DDvSubConst shape).
constexpr int64_t kSecChunk   = 64;    // lanes per vector op
constexpr int64_t kSecPlanes  = 38;    // 30 body scratch + 6 accumulators + weight + lane idx
constexpr int64_t kSecMinLen  = 16;    // shorter ranges keep the scalar loop (break-even)

// 6-level tree over the 64 lanes of one (hi,lo) plane pair, in place -- COMPENSATED:
// every level is exactly the scalar tf_add sequence (two_sum of the hi parts, the
// rounding error folded into lo, quick_two_sum to renormalise), i.e. the M1DDvSubConst
// shape. An uncompensated Add/Add tree would leak ~1e-7 relative per level and perturb
// the Newton termination test by ~0.2 ulp(eps), which costs ~8x the iterations.
// Scratch t0..t3 = the chunk-body planes (dead by now, never live together).
// 6-level tree over the 64 lanes of one (hi,lo) plane pair, in place -- COMPENSATED:
// every level is exactly the scalar TwoFloat sequence (two_sum of the hi parts, the
// rounding error folded into lo, quick_two_sum to renormalise).  An uncompensated
// Add/Add tree would leak ~1e-7 relative per level and perturb the Newton termination
// test by ~0.2 ulp(eps), which costs ~8x the iterations.
// Scratch t0..t3 = the chunk-body planes (dead by now, never live together).
// [W434] only s = 32/16/8 are VEC levels (aligned); the last three levels (s = 4/2/1)
// would touch +4/+8/+16 B offsets, so the 8 surviving lanes are folded with the very
// same 12-op sequence in scalar and returned directly.
__aicore__ inline TwoFloat M1DDsecReduce(LocalTensor<float>& m, int64_t sc, int64_t ph,
                                         int64_t pl) {
    const int64_t t0 = sc, t1 = sc + kSecChunk, t2 = t1 + kSecChunk, t3 = t2 + kSecChunk;
    for (int64_t s = kSecChunk / 2; s >= 8; s >>= 1) {
        const uint32_t c = static_cast<uint32_t>(s);
        Add(m[t0], m[ph], m[ph + s], c);          // s  = a.hi + b.hi
        Sub(m[t1], m[t0], m[ph], c);              // bb = s - a.hi
        Sub(m[t2], m[t0], m[t1], c);              // s - bb
        Sub(m[t2], m[ph], m[t2], c);              // a.hi - (s - bb)
        Sub(m[t3], m[ph + s], m[t1], c);          // b.hi - bb
        Add(m[t2], m[t2], m[t3], c);              // err = both rounding terms
        Add(m[pl], m[pl], m[pl + s], c);          // t  = a.lo + b.lo
        Add(m[pl], m[pl], m[t2], c);              // t += err
        Add(m[t3], m[t0], m[pl], c);              // q  = s + t
        Sub(m[t1], m[t3], m[t0], c);              // u  = q - s
        Sub(m[pl], m[pl], m[t1], c);              // t -= u
        Muls(m[ph], m[t3], 1.0f, c);              // a  = (q, t)
    }
    SetFlag<HardEvent::V_S>(EVENT_ID7); WaitFlag<HardEvent::V_S>(EVENT_ID7);
    float vh[8], vl[8];
    for (int64_t l = 0; l < 8; ++l) { vh[l] = m.GetValue(ph + l); vl[l] = m.GetValue(pl + l); }
    for (int64_t s = 1; s < 8; s <<= 1) {
        for (int64_t l = 0; l < 8; l += 2 * s) {
            const float ah = vh[l], al = vl[l], bh = vh[l + s], bl = vl[l + s];
            const float s0 = ah + bh;
            const float bb = s0 - ah;
            const float d1 = s0 - bb;
            const float e1 = ah - d1;
            const float e2 = bh - bb;
            const float slo = e1 + e2;
            const float thi = al + bl;
            const float s2 = thi + slo;
            const float q = s0 + s2;
            const float u = q - s0;
            vh[l] = q; vl[l] = s2 - u;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID7); WaitFlag<HardEvent::S_V>(EVENT_ID7);
    return tf_two_sum(vh[0], vl[0]);
}

// lid[i] = i for i in [0,64); used to build the weight ramp.
// lid[i] = i for i in [0,64); used to build the weight ramp.
// [W434] built with scalar stores: W392's Duplicate/Add ramp used counts 1/2/4 at
// +1/+2/+4-float offsets, i.e. unaligned VEC operands.
__aicore__ inline void M1DDsecBuildIndex(const DeltaV& dv) {
    LocalTensor<float>& m = *dv.ub;
    for (int64_t i = 0; i < kSecChunk; ++i) m.SetValue(dv.lid + i, (float)i);
}

// Planar mirror of the eigenvector column z (planar because the sums want hi/lo as planes).
// 4 scalar accesses per element, ONCE per column: the ~9 Newton steps of that column then
// need no per-element scalar access at all.
__aicore__ inline void M1DDsecZMirror(const DeltaV& dv, const TfCtx& t, int64_t ZB, int64_t n) {
    LocalTensor<float>& m = *dv.ub;
    for (int64_t j = 1; j <= n; ++j) {
        const TwoFloat zj = tf_get(t, ZB + j);
        m.SetValue(dv.zHi + j, zj.hi);
        m.SetValue(dv.zLo + j, zj.lo);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID7); WaitFlag<HardEvent::S_V>(EVENT_ID7);
    M1DDsecBuildIndex(dv);
    SetFlag<HardEvent::V_S>(EVENT_ID7); WaitFlag<HardEvent::V_S>(EVENT_ID7);
}

// psi = sum z*t, dpsi = sum t*t, err = sum (wA*j + wB)*(z*t), over j in [jLo, jHi].
// psi = sum z*t, dpsi = sum t*t, err = sum (wA*j + wB)*(z*t), over j in [jLo, jHi].
// [W434] 32 B alignment: the VEC body starts at the first 8-float-aligned pole; the
// <= 7 leading poles are folded first with the same scalar TwoFloat terms (W392 fed
// them to the vector unit at a +4 B offset).
__aicore__ inline void M1DDsecSum3(const DeltaV& dv, int64_t jLo, int64_t jHi,
                                   int64_t wA, int64_t wB,
                                   TwoFloat& psi, TwoFloat& dpsi, TwoFloat& err) {
    LocalTensor<float>& m = *dv.ub;
    const int64_t a0 = ((jLo + 7) / 8) * 8;
    TwoFloat hpsi = tf_mk(0.0f), hdpsi = tf_mk(0.0f), herr = tf_mk(0.0f);
    for (int64_t j = jLo; j < a0 && j <= jHi; ++j) {
        TwoFloat zj;
        zj.hi = m.GetValue(dv.zHi + j);
        zj.lo = m.GetValue(dv.zLo + j);
        TwoFloat wtf;
        wtf.hi = (float)(wA * j + wB);            // exact: |w| <= n <= 256
        wtf.lo = 0.0f;
        const TwoFloat temp = tf_div(zj, dv.get(j));
        const TwoFloat aj   = tf_mul(zj, temp);
        hpsi  = tf_add(hpsi, aj);
        hdpsi = tf_add(hdpsi, tf_mul(temp, temp));
        herr  = tf_add(herr, tf_mul(aj, wtf));
    }
    if (a0 > jHi) { psi = hpsi; dpsi = hdpsi; err = herr; return; }
    AscendC::Duplicate(m[dv.aPH], 0.0f, (uint32_t)kSecChunk);
    AscendC::Duplicate(m[dv.aPL], 0.0f, (uint32_t)kSecChunk);
    AscendC::Duplicate(m[dv.aDSH], 0.0f, (uint32_t)kSecChunk);
    AscendC::Duplicate(m[dv.aDSL], 0.0f, (uint32_t)kSecChunk);
    AscendC::Duplicate(m[dv.aEH], 0.0f, (uint32_t)kSecChunk);
    AscendC::Duplicate(m[dv.aEL], 0.0f, (uint32_t)kSecChunk);
    for (int64_t j0 = a0; j0 <= jHi; j0 += kSecChunk) {
        const int64_t rem = jHi - j0 + 1;
        const uint32_t cnt = (uint32_t)((rem < kSecChunk) ? rem : kSecChunk);
        const float w0 = (float)(wA * j0 + wB);          // exact: |w| <= n <= 256
        AscendC::Duplicate(m[dv.wt], w0, cnt);
        if (wA > 0) AscendC::Add(m[dv.wt], m[dv.wt], m[dv.lid], cnt);
        else        AscendC::Sub(m[dv.wt], m[dv.wt], m[dv.lid], cnt);
        M1DDsecChunk3(m, dv.zHi + j0, dv.zLo + j0, dv.hi + j0, dv.lo + j0, dv.wt,
                      dv.aPH, dv.aPL, dv.aDSH, dv.aDSL, dv.aEH, dv.aEL, dv.tmp, cnt);
    }
    psi  = tf_add(hpsi,  M1DDsecReduce(m, dv.tmp, dv.aPH,  dv.aPL));
    dpsi = tf_add(hdpsi, M1DDsecReduce(m, dv.tmp, dv.aDSH, dv.aDSL));
    err  = tf_add(herr,  M1DDsecReduce(m, dv.tmp, dv.aEH,  dv.aEL));
}

// psi = sum (z*z)/DELTAB[j], over j in [jLo, jHi] (order irrelevant: no running term).
// psi = sum (z*z)/DELTAB[j], over j in [jLo, jHi] (order irrelevant: no running term).
// [W434] same 32 B alignment split as Sum3.
__aicore__ inline TwoFloat M1DDsecSum1(const DeltaV& dv, int64_t jLo, int64_t jHi) {
    LocalTensor<float>& m = *dv.ub;
    const int64_t a0 = ((jLo + 7) / 8) * 8;
    TwoFloat hpsi = tf_mk(0.0f);
    for (int64_t j = jLo; j < a0 && j <= jHi; ++j) {
        TwoFloat zj;
        zj.hi = m.GetValue(dv.zHi + j);
        zj.lo = m.GetValue(dv.zLo + j);
        hpsi = tf_add(hpsi, tf_div(tf_mul(zj, zj), dv.get(j)));
    }
    if (a0 > jHi) return hpsi;
    AscendC::Duplicate(m[dv.aPH], 0.0f, (uint32_t)kSecChunk);
    AscendC::Duplicate(m[dv.aPL], 0.0f, (uint32_t)kSecChunk);
    for (int64_t j0 = a0; j0 <= jHi; j0 += kSecChunk) {
        const int64_t rem = jHi - j0 + 1;
        const uint32_t cnt = (uint32_t)((rem < kSecChunk) ? rem : kSecChunk);
        M1DDsecChunk1(m, dv.zHi + j0, dv.zLo + j0, dv.hi + j0, dv.lo + j0,
                      dv.aPH, dv.aPL, dv.tmp, cnt);
    }
    return tf_add(hpsi, M1DDsecReduce(m, dv.tmp, dv.aPH, dv.aPL));
}

__aicore__ inline void M1DDlaed4EvalILess(int64_t n, int64_t ii, int64_t iim1, int64_t iip1,
                                          const DeltaV& dv, const TfCtx& t, int64_t zb,
                                          TwoFloat tau, TwoFloat rhoinv,
                                          TwoFloat& w, TwoFloat& dpsi, TwoFloat& dphi,
                                          TwoFloat& phi, TwoFloat& psi, TwoFloat& erretm,
                                          TwoFloat& dwOut) {
    TwoFloat dpsiL = tf_mk(0.0f), psiL = tf_mk(0.0f), errL = tf_mk(0.0f);
    TwoFloat dphiL = tf_mk(0.0f), phiL = tf_mk(0.0f);
    if (dv.ub != nullptr && (iim1 >= kSecMinLen || (n - iip1 + 1) >= kSecMinLen)) {
        // [w392] chunked, same terms; err keeps the scalar shape |sum_low| + sum_high
        M1DDsecSum3(dv, 1, iim1, -1, iim1 + 1, psiL, dpsiL, errL);
        errL = tf_abs2(errL);
        TwoFloat errHi = tf_mk(0.0f);
        M1DDsecSum3(dv, iip1, n, 1, 1 - iip1, phiL, dphiL, errHi);
        errL = tf_add(errL, errHi);
    } else {
        for (int64_t j = 1; j <= iim1; ++j) {
            const TwoFloat zj = tf_get(t, zb + j);
            const TwoFloat temp = tf_div(zj, dv.get(j));
            psiL  = tf_add(psiL, tf_mul(zj, temp));
            dpsiL = tf_add(dpsiL, tf_mul(temp, temp));
            errL  = tf_add(errL, psiL);
        }
        errL = tf_abs2(errL);

        for (int64_t j = n; j >= iip1; --j) {
            const TwoFloat zj = tf_get(t, zb + j);
            const TwoFloat temp = tf_div(zj, dv.get(j));
            phiL  = tf_add(phiL, tf_mul(zj, temp));
            dphiL = tf_add(dphiL, tf_mul(temp, temp));
            errL  = tf_add(errL, phiL);
        }
    }
    const TwoFloat zii   = tf_get(t, zb + ii);
    const TwoFloat temp  = tf_div(zii, dv.get(ii));
    const TwoFloat dw    = tf_add(tf_add(dpsiL, dphiL), tf_mul(temp, temp));
    const TwoFloat temp2 = tf_mul(zii, temp);
    w = tf_add(tf_add(tf_add(rhoinv, phiL), psiL), temp2);

    TwoFloat e = tf_mul_f(tf_sub(phiL, psiL), 8.0f);
    e = tf_add(e, errL);
    e = tf_add(e, tf_mul_f(rhoinv, 2.0f));
    e = tf_add(e, tf_add(tf_mul_f(tf_abs2(temp2), 3.0f), tf_mul(tf_abs2(tau), dw)));
    erretm = e;

    dpsi = dpsiL; dphi = dphiL; phi = phiL; psi = psiL; dwOut = dw;
}











__aicore__ inline void M1DDlaed4Call6(int64_t niter, bool orgati, TwoFloat cc,
                                      const DeltaV& dv, const TfCtx& t, int64_t iim1,
                                      int64_t zb, TwoFloat w, int64_t unitTmp, int64_t& info) {

    for (int64_t k = 1; k <= 3; ++k)
        tf_set(t, unitTmp + k, dv.get(iim1 + (k - 1)));

    for (int64_t k = 1; k <= 3; ++k)
        tf_set(t, unitTmp + 3 + k, tf_get(t, zb + k));

    int64_t info6 = 0;
    TwoFloat tau6;
    M1DDlaed6(niter, orgati, cc, t, unitTmp, unitTmp + 3, w, tau6, info6);
    info = info6;
    tf_set(t, unitTmp + 7, tau6);
}




// [W437] termination for the low-compensation f32 sums.
// The W392/W434 vector path could drive |w| down to ~1e-15*erretm because every
// element term was a full TwoFloat; the f32 pole term resolves z*t to ~1.2e-7
// relative, so |w| floors at ~1e-7*(|psi|+|phi|) ~ 1e-8*erretm and the strict
// `|w| <= eps*erretm` test (eps = 2.2e-16) can never fire -- the Newton loop would
// run all 300 iterations.  Accept the (already bracketed) iterate once the residual
// is below the measured f32 noise floor of this path: a tolerance sweep over
// {4.5e-8, 1.5e-8, 4.5e-9, 4.5e-10} shows 4.5e-10 spins to the cap while 4.5e-9
// settles in 9.4 Newton steps/column, and it is the tightest tolerance that still
// settles, i.e. the best accuracy the fast path can give.  dv.ub == nullptr (every
// root problem with n < 128, the w436 gate) => false => the w436 TwoFloat path is
// bit-identical.
constexpr float kSecF32Tol = 4.5e-9f;   // tightest tolerance that still settles

__aicore__ inline bool M1DDsecConverged(const DeltaV& dv, TwoFloat w, TwoFloat erretm) {
    if (dv.ub == nullptr) return false;
    return tf_abs2(w).hi <= kSecF32Tol * tf_abs2(erretm).hi;
}

// [W437] Newton-iteration cap for the fast path.  With the f32 residual test the
// loop settles in <= 10 steps (measured 7.5-9.4 per column on n=256/200/128), so 64
// is pure insurance against a pathological column spinning to the 300-step cap: even
// 64 steps cost less than w436's measured ~40 steps x 296-op chunk bodies.
// The scalar (n < 128) path keeps the untouched 300.
__aicore__ inline int64_t M1DDsecMaxIter(const DeltaV& dv) {
    return (dv.ub == nullptr) ? 300 : 64;
}

__aicore__ inline void M1DDlaed4(int64_t n, int64_t i, const TfCtx& t,
                                 int64_t DB, int64_t ZB, TwoFloat rho, int64_t DELTAB, const DeltaV& dv,
                                 TwoFloat& dlamOut, int64_t& infoOut) {
    const TwoFloat eps = tf_mk(2.220446049250313e-16f);


    if (n == 1) {
        const TwoFloat z1 = tf_get(t, ZB + 1);
        dlamOut = tf_add(tf_get(t, DB + 1), tf_mul(rho, tf_mul(z1, z1)));
        dv.set(1, tf_mk(1.0f));
        infoOut = 0;
        return;
    }

    if (n == 2) {
        TwoFloat d1, d2;
        M1DDlaed5(i, t, DB, ZB, rho, dlamOut, d1, d2);
        dv.set(1, d1);
        dv.set(2, d2);
        infoOut = 0;
        return;
    }

    const TwoFloat rhoinv = tf_div(tf_mk(1.0f), rho);

    const int64_t unitTmp = DELTAB + n + 4;
    const int64_t zzStg   = unitTmp + 8;
    int64_t info = 0;
    // [w392] planar z mirror, once per column (_not_ per Newton step); the chunked sums
    // then read z as planes and cost 0 scalar accesses per element.
    const bool secVec = (dv.ub != nullptr) && (dv.zHi > 0);
    if (secVec) M1DDsecZMirror(dv, t, ZB, n);


    if (i == n) {
        const int64_t ii = n - 1;
        int64_t niter = 1;
        const TwoFloat di    = tf_get(t, DB + i);
        const TwoFloat midpt = tf_mul_f(rho, 0.5f);
                    dvInit(dv, n, t, DB, di, midpt);

        TwoFloat psi = tf_mk(0.0f);
        if (secVec && (n - 2) >= kSecMinLen) {
            psi = M1DDsecSum1(dv, 1, n - 2);
        } else {
            for (int64_t j = 1; j <= n - 2; ++j) {
                const TwoFloat zj = tf_get(t, ZB + j);
                psi = tf_add(psi, tf_div(tf_mul(zj, zj), dv.get(j)));
            }
        }
        const TwoFloat cc0  = tf_add(rhoinv, psi);
        const TwoFloat zii  = tf_get(t, ZB + ii);
        const TwoFloat zn   = tf_get(t, ZB + n);
        const TwoFloat znm1 = tf_get(t, ZB + n - 1);

        TwoFloat w = tf_add(tf_add(cc0, tf_div(tf_mul(zii, zii), dv.get(ii))),
                            tf_div(tf_mul(zn, zn), dv.get(n)));

        TwoFloat tau, dltlb, dltub;
        if (w.hi <= 0.0f) {

            const TwoFloat temp = tf_add(
                tf_div(tf_mul(znm1, znm1),
                       tf_add(tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1)), rho)),
                tf_div(tf_mul(zn, zn), rho));
            if (cc0.hi <= temp.hi) {
                tau = rho;
            } else {
                const TwoFloat del  = tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1));
                const TwoFloat a    = tf_add(tf_neg(tf_mul(cc0, del)),
                                             tf_add(tf_mul(znm1, znm1), tf_mul(zn, zn)));
                const TwoFloat b    = tf_mul(tf_mul(zn, zn), del);
                const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
                if (a.hi < 0.0f)
                    tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(tf_sqrt(disc), a));
                else
                    tau = tf_div(tf_add(a, tf_sqrt(disc)), tf_mul_f(cc0, 2.0f));
            }
            dltlb = midpt; dltub = rho;
        } else {
            const TwoFloat del  = tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1));
            const TwoFloat a    = tf_add(tf_neg(tf_mul(cc0, del)),
                                         tf_add(tf_mul(znm1, znm1), tf_mul(zn, zn)));
            const TwoFloat b    = tf_mul(tf_mul(zn, zn), del);
            const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
            if (a.hi < 0.0f)
                tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(tf_sqrt(disc), a));
            else
                tau = tf_div(tf_add(a, tf_sqrt(disc)), tf_mul_f(cc0, 2.0f));
            dltlb = tf_mk(0.0f); dltub = midpt;
        }

                    dvInit(dv, n, t, DB, di, tau);


        TwoFloat dpsi = tf_mk(0.0f), phi = tf_mk(0.0f), dphi = tf_mk(0.0f), erretm = tf_mk(0.0f);
        psi = tf_mk(0.0f);
        if (secVec && ii >= kSecMinLen) {
            M1DDsecSum3(dv, 1, ii, -1, ii + 1, psi, dpsi, erretm);
        } else {
            for (int64_t j = 1; j <= ii; ++j) {
                const TwoFloat zj   = tf_get(t, ZB + j);
                const TwoFloat temp = tf_div(zj, dv.get(j));
                psi  = tf_add(psi, tf_mul(zj, temp));
                dpsi = tf_add(dpsi, tf_mul(temp, temp));
                erretm = tf_add(erretm, psi);
            }
        }
        erretm = tf_abs2(erretm);
        {
            const TwoFloat temp = tf_div(zn, dv.get(n));
            phi  = tf_mul(zn, temp);
            dphi = tf_mul(temp, temp);
        }

        erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                      phi), rhoinv),
                        tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
        w = tf_add(tf_add(rhoinv, phi), psi);

        if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi || M1DDsecConverged(dv, w, erretm)) {
            dlamOut = tf_add(di, tau);
            infoOut = info;
            return;
        }
        if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }
        else              { if (tau.hi < dltub.hi) dltub = tau; }
        niter = niter + 1;


        TwoFloat cc = tf_sub(tf_sub(w, tf_mul(dv.get(n - 1), dpsi)),
                             tf_mul(dv.get(n), dphi));
        TwoFloat a = tf_sub(tf_mul(tf_add(dv.get(n - 1), dv.get(n)), w),
                            tf_mul(tf_mul(dv.get(n - 1), dv.get(n)),
                                   tf_add(dpsi, dphi)));
        TwoFloat b = tf_mul(tf_mul(dv.get(n - 1), dv.get(n)), w);
        if (cc.hi < 0.0f) cc = tf_abs2(cc);
        TwoFloat eta;
        if (cc.hi == 0.0f) {
            eta = tf_div(tf_neg(w), tf_add(dpsi, dphi));
        } else if (a.hi >= 0.0f) {
            eta = tf_div(tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                          tf_mul(tf_mul_f(b, 4.0f), cc))))),
                         tf_mul_f(cc, 2.0f));
        } else {
            eta = tf_div(tf_mul_f(b, 2.0f),
                         tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                           tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
        if (tf_mul(w, eta).hi > 0.0f) eta = tf_div(tf_neg(w), tf_add(dpsi, dphi));
        TwoFloat temp = tf_add(tau, eta);
        if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {
            const TwoFloat eta1 = tf_div(tf_neg(w), tf_add(dpsi, dphi));
            temp = tf_add(tau, eta1);
            TwoFloat eta2;
            if (w.hi < 0.0f) eta2 = tf_mul_f(tf_sub(dltub, tau), 0.5f);
            else             eta2 = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            if (dltlb.hi <= temp.hi && temp.hi <= dltub.hi) {
                TwoFloat sgnEta1;
                sgnEta1.hi = (eta1.hi > 0.0f) ? 1.0f : (eta1.hi < 0.0f ? -1.0f : 0.0f);
                sgnEta1.lo = 0.0f;
                eta = tf_mul(sgnEta1, tf_mul(tf_sqrt(tf_abs2(eta1)), tf_sqrt(tf_abs2(eta2))));
            } else {
                eta = eta2;
            }
        }
                    dvUpdate(dv, n, eta);
        tau = tf_add(tau, eta);


        dpsi = tf_mk(0.0f); psi = tf_mk(0.0f); erretm = tf_mk(0.0f);
            if (secVec && ii >= kSecMinLen) {
                M1DDsecSum3(dv, 1, ii, -1, ii + 1, psi, dpsi, erretm);
            } else {
                for (int64_t j = 1; j <= ii; ++j) {
                    const TwoFloat zj   = tf_get(t, ZB + j);
                    const TwoFloat tdiv = tf_div(zj, dv.get(j));
                    psi  = tf_add(psi, tf_mul(zj, tdiv));
                    dpsi = tf_add(dpsi, tf_mul(tdiv, tdiv));
                    erretm = tf_add(erretm, psi);
                }
            }
        erretm = tf_abs2(erretm);
        {
            const TwoFloat tdiv = tf_div(zn, dv.get(n));
            phi  = tf_mul(zn, tdiv);
            dphi = tf_mul(tdiv, tdiv);
        }
        erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                      phi), rhoinv),
                        tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
        w = tf_add(tf_add(rhoinv, phi), psi);

        int64_t iter = niter + 1;

        for (int64_t niter2 = iter; niter2 <= M1DDsecMaxIter(dv); ++niter2) {
            if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi || M1DDsecConverged(dv, w, erretm)) {
                dlamOut = tf_add(di, tau);
                infoOut = info;
                return;
            }
            if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }
            else              { if (tau.hi < dltub.hi) dltub = tau; }
            cc = tf_sub(tf_sub(w, tf_mul(dv.get(n - 1), dpsi)),
                        tf_mul(dv.get(n), dphi));
            a = tf_sub(tf_mul(tf_add(dv.get(n - 1), dv.get(n)), w),
                       tf_mul(tf_mul(dv.get(n - 1), dv.get(n)),
                              tf_add(dpsi, dphi)));
            b = tf_mul(tf_mul(dv.get(n - 1), dv.get(n)), w);
            if (a.hi >= 0.0f)
                eta = tf_div(tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                              tf_mul(tf_mul_f(b, 4.0f), cc))))),
                             tf_mul_f(cc, 2.0f));
            else
                eta = tf_div(tf_mul_f(b, 2.0f),
                             tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                               tf_mul(tf_mul_f(b, 4.0f), cc))))));
            if (tf_mul(w, eta).hi > 0.0f) eta = tf_div(tf_neg(w), tf_add(dpsi, dphi));
            temp = tf_add(tau, eta);
            if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {
                if (w.hi < 0.0f) eta = tf_mul_f(tf_sub(dltub, tau), 0.5f);
                else             eta = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            }
                            dvUpdate(dv, n, eta);
            tau = tf_add(tau, eta);


            dpsi = tf_mk(0.0f); psi = tf_mk(0.0f); erretm = tf_mk(0.0f);
            if (secVec && ii >= kSecMinLen) {
                M1DDsecSum3(dv, 1, ii, -1, ii + 1, psi, dpsi, erretm);
            } else {
                for (int64_t j = 1; j <= ii; ++j) {
                    const TwoFloat zj   = tf_get(t, ZB + j);
                    const TwoFloat tdiv = tf_div(zj, dv.get(j));
                    psi  = tf_add(psi, tf_mul(zj, tdiv));
                    dpsi = tf_add(dpsi, tf_mul(tdiv, tdiv));
                    erretm = tf_add(erretm, psi);
                }
            }
            erretm = tf_abs2(erretm);
            {
                const TwoFloat tdiv = tf_div(zn, dv.get(n));
                phi  = tf_mul(zn, tdiv);
                dphi = tf_mul(tdiv, tdiv);
            }
            erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                          phi), rhoinv),
                            tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
            w = tf_add(tf_add(rhoinv, phi), psi);
        }
        info = 1;
        dlamOut = tf_add(di, tau);
        infoOut = info;
        return;
    }


    int64_t niter = 1;
    const int64_t ip1  = i + 1;
    const TwoFloat di   = tf_get(t, DB + i);
    const TwoFloat dip1 = tf_get(t, DB + ip1);
    const TwoFloat zi   = tf_get(t, ZB + i);
    const TwoFloat zip1 = tf_get(t, ZB + ip1);
    const TwoFloat del    = tf_sub(dip1, di);
    const TwoFloat midpt  = tf_mul_f(del, 0.5f);
            dvInit(dv, n, t, DB, di, midpt);

    TwoFloat psi = tf_mk(0.0f);
    if (secVec && (i - 1) >= kSecMinLen) {
        psi = M1DDsecSum1(dv, 1, i - 1);
    } else {
        for (int64_t j = 1; j <= i - 1; ++j)
            psi = tf_add(psi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),
                                     dv.get(j)));
    }
    TwoFloat phi = tf_mk(0.0f);
    if (secVec && (n - i - 1) >= kSecMinLen) {
        phi = M1DDsecSum1(dv, i + 2, n);
    } else {
        for (int64_t j = n; j > i + 1; --j)
            phi = tf_add(phi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),
                                     dv.get(j)));
    }
    const TwoFloat cc0 = tf_add(tf_add(rhoinv, psi), phi);
    TwoFloat w = tf_add(tf_add(cc0, tf_div(tf_mul(zi, zi), dv.get(i))),
                        tf_div(tf_mul(zip1, zip1), dv.get(ip1)));

    bool orgati;
    TwoFloat a, b, tau, dltlb, dltub;
    if (w.hi > 0.0f) {
        orgati = true;
        a = tf_add(tf_mul(cc0, del), tf_add(tf_mul(zi, zi), tf_mul(zip1, zip1)));
        b = tf_mul(tf_mul(zi, zi), del);
        const TwoFloat disc = tf_sub(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
        if (a.hi > 0.0f)
            tau = tf_div(tf_mul_f(b, 2.0f), tf_add(a, tf_sqrt(tf_abs2(disc))));
        else
            tau = tf_div(tf_sub(a, tf_sqrt(tf_abs2(disc))), tf_mul_f(cc0, 2.0f));
        dltlb = tf_mk(0.0f); dltub = midpt;
    } else {
        orgati = false;
        a = tf_sub(tf_mul(cc0, del), tf_add(tf_mul(zi, zi), tf_mul(zip1, zip1)));
        b = tf_mul(tf_mul(zip1, zip1), del);
        const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
        if (a.hi < 0.0f)
            tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(a, tf_sqrt(tf_abs2(disc))));
        else
            tau = tf_div(tf_neg(tf_add(a, tf_sqrt(tf_abs2(disc)))), tf_mul_f(cc0, 2.0f));
        dltlb = tf_neg(midpt); dltub = tf_mk(0.0f);
    }
    if (orgati) {
                    dvInit(dv, n, t, DB, di, tau);
    } else {
                    dvInit(dv, n, t, DB, dip1, tau);
    }
    const int64_t ii   = orgati ? i : (i + 1);
    const int64_t iim1 = ii - 1;
    const int64_t iip1 = ii + 1;
    const TwoFloat zii = tf_get(t, ZB + ii);

    TwoFloat dpsi = tf_mk(0.0f), dphi = tf_mk(0.0f), erretm = tf_mk(0.0f);
    psi = tf_mk(0.0f);
    if (secVec && iim1 >= kSecMinLen) {
        M1DDsecSum3(dv, 1, iim1, -1, iim1 + 1, psi, dpsi, erretm);
    } else {
        for (int64_t j = 1; j <= iim1; ++j) {
            const TwoFloat zj   = tf_get(t, ZB + j);
            const TwoFloat temp = tf_div(zj, dv.get(j));
            psi  = tf_add(psi, tf_mul(zj, temp));
            dpsi = tf_add(dpsi, tf_mul(temp, temp));
            erretm = tf_add(erretm, psi);
        }
    }
    erretm = tf_abs2(erretm);
    phi = tf_mk(0.0f);
    if (secVec && (n - iip1 + 1) >= kSecMinLen) {
        TwoFloat errHi = tf_mk(0.0f);
        M1DDsecSum3(dv, iip1, n, 1, 1 - iip1, phi, dphi, errHi);
        erretm = tf_add(erretm, errHi);
    } else {
        for (int64_t j = n; j >= iip1; --j) {
            const TwoFloat zj   = tf_get(t, ZB + j);
            const TwoFloat temp = tf_div(zj, dv.get(j));
            phi  = tf_add(phi, tf_mul(zj, temp));
            dphi = tf_add(dphi, tf_mul(temp, temp));
            erretm = tf_add(erretm, phi);
        }
    }
    w = tf_add(tf_add(rhoinv, phi), psi);

    bool swtch3 = false;
    if (orgati) { if (w.hi < 0.0f) swtch3 = true; }
    else        { if (w.hi > 0.0f) swtch3 = true; }
    if (ii == 1 || ii == n) swtch3 = false;

    const TwoFloat tempii  = tf_div(zii, dv.get(ii));
    TwoFloat dw            = tf_add(tf_add(dpsi, dphi), tf_mul(tempii, tempii));
    const TwoFloat tempii2 = tf_mul(zii, tempii);
    w = tf_add(w, tempii2);
    erretm = tf_add(tf_add(tf_add(tf_mul_f(tf_sub(phi, psi), 8.0f), erretm), tf_mul_f(rhoinv, 2.0f)),
                    tf_add(tf_mul_f(tf_abs2(tempii2), 3.0f), tf_mul(tf_abs2(tau), dw)));

    if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi || M1DDsecConverged(dv, w, erretm)) {
        dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
        infoOut = info;
        return;
    }
    if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }
    else              { if (tau.hi < dltub.hi) dltub = tau; }
    niter = niter + 1;

    TwoFloat eta;
    TwoFloat cc;

    if (!swtch3) {
        if (orgati) {
            const TwoFloat q = tf_div(zi, dv.get(i));
            cc = tf_sub(tf_sub(w, tf_mul(dv.get(ip1), dw)),
                        tf_mul(tf_sub(di, dip1), tf_mul(q, q)));
        } else {
            const TwoFloat q = tf_div(zip1, dv.get(ip1));
            cc = tf_sub(tf_sub(w, tf_mul(dv.get(i), dw)),
                        tf_mul(tf_sub(dip1, di), tf_mul(q, q)));
        }
        a = tf_sub(tf_mul(tf_add(dv.get(i), dv.get(ip1)), w),
                   tf_mul(tf_mul(dv.get(i), dv.get(ip1)), dw));
        b = tf_mul(tf_mul(dv.get(i), dv.get(ip1)), w);
        if (cc.hi == 0.0f) {
            if (a.hi == 0.0f) {
                if (orgati)
                    a = tf_add(tf_mul(zi, zi),
                               tf_mul(tf_mul(dv.get(ip1), dv.get(ip1)),
                                      tf_add(dpsi, dphi)));
                else
                    a = tf_add(tf_mul(zip1, zip1),
                               tf_mul(tf_mul(dv.get(i), dv.get(i)),
                                      tf_add(dpsi, dphi)));
            }
            eta = tf_div(b, a);
        } else if (a.hi <= 0.0f) {
            eta = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                          tf_mul(tf_mul_f(b, 4.0f), cc))))),
                         tf_mul_f(cc, 2.0f));
        } else {
            eta = tf_div(tf_mul_f(b, 2.0f),
                         tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                           tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
    } else {
        const TwoFloat tempc = tf_add(tf_add(rhoinv, psi), phi);
        TwoFloat zz1, zz2, zz3;
        if (orgati) {
            TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), dv.get(iim1));
            temp1 = tf_mul(temp1, temp1);
            cc  = tf_sub(tf_sub(tempc, tf_mul(dv.get(iip1), tf_add(dpsi, dphi))),
                         tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));
            zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));
            zz3 = tf_mul(tf_mul(dv.get(iip1), dv.get(iip1)),
                         tf_add(tf_sub(dpsi, temp1), dphi));
        } else {
            TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), dv.get(iip1));
            temp1 = tf_mul(temp1, temp1);
            cc  = tf_sub(tf_sub(tempc, tf_mul(dv.get(iim1), tf_add(dpsi, dphi))),
                         tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));
            zz1 = tf_mul(tf_mul(dv.get(iim1), dv.get(iim1)),
                         tf_add(dpsi, tf_sub(dphi, temp1)));
            zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));
        }
        zz2 = tf_mul(zii, zii);
        tf_set(t, zzStg + 1, zz1);
        tf_set(t, zzStg + 2, zz2);
        tf_set(t, zzStg + 3, zz3);
        int64_t etainfo = 0;
        M1DDlaed4Call6(niter, orgati, cc, dv, t, iim1, zzStg, w, unitTmp, etainfo);
        if (etainfo != 0) {






            eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)
                                : tf_mul_f(tf_sub(dltlb, tau), 0.5f);
        } else {
            eta = tf_get(t, unitTmp + 7);
        }
    }
    if (tf_mul(w, eta).hi >= 0.0f) eta = tf_div(tf_neg(w), dw);
    TwoFloat temp = tf_add(tau, eta);
    if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {
        if (w.hi < 0.0f) eta = tf_mul_f(tf_sub(dltub, tau), 0.5f);
        else             eta = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
    }
    TwoFloat prew = w;
            dvUpdate(dv, n, eta);
    {
        const TwoFloat taunew = tf_add(tau, eta);
        M1DDlaed4EvalILess(n, ii, iim1, iip1, dv, t, ZB, taunew, rhoinv,
                           w, dpsi, dphi, phi, psi, erretm, dw);
        tau = taunew;
    }
    bool swtch = false;
    if (orgati) { if (tf_neg(w).hi > tf_div_f(tf_abs2(prew), 10.0f).hi) swtch = true; }
    else        { if (w.hi > tf_div_f(tf_abs2(prew), 10.0f).hi) swtch = true; }

    int64_t iter = niter + 1;

    for (int64_t niter2 = iter; niter2 <= M1DDsecMaxIter(dv); ++niter2) {
        if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi || M1DDsecConverged(dv, w, erretm)) {
            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
            infoOut = info;
            return;
        }
        if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }
        else              { if (tau.hi < dltub.hi) dltub = tau; }

        if (!swtch3) {
            if (!swtch) {
                if (orgati) {
                    const TwoFloat q = tf_div(zi, dv.get(i));
                    cc = tf_sub(tf_sub(w, tf_mul(dv.get(ip1), dw)),
                                tf_mul(tf_sub(di, dip1), tf_mul(q, q)));
                } else {
                    const TwoFloat q = tf_div(zip1, dv.get(ip1));
                    cc = tf_sub(tf_sub(w, tf_mul(dv.get(i), dw)),
                                tf_mul(tf_sub(dip1, di), tf_mul(q, q)));
                }
            } else {
                const TwoFloat tt = tf_div(zii, dv.get(ii));
                if (orgati) dpsi = tf_add(dpsi, tf_mul(tt, tt));
                else        dphi = tf_add(dphi, tf_mul(tt, tt));
                cc = tf_sub(tf_sub(w, tf_mul(dv.get(i), dpsi)),
                            tf_mul(dv.get(ip1), dphi));
            }
            a = tf_sub(tf_mul(tf_add(dv.get(i), dv.get(ip1)), w),
                       tf_mul(tf_mul(dv.get(i), dv.get(ip1)), dw));
            b = tf_mul(tf_mul(dv.get(i), dv.get(ip1)), w);
            if (cc.hi == 0.0f) {
                if (a.hi == 0.0f) {
                    if (!swtch) {
                        if (orgati)
                            a = tf_add(tf_mul(zi, zi),
                                       tf_mul(tf_mul(dv.get(ip1), dv.get(ip1)),
                                              tf_add(dpsi, dphi)));
                        else
                            a = tf_add(tf_mul(zip1, zip1),
                                       tf_mul(tf_mul(dv.get(i), dv.get(i)),
                                              tf_add(dpsi, dphi)));
                    } else {
                        a = tf_add(tf_mul(tf_mul(dv.get(i), dv.get(i)), dpsi),
                                   tf_mul(tf_mul(dv.get(ip1), dv.get(ip1)), dphi));
                    }
                }
                eta = tf_div(b, a);
            } else if (a.hi <= 0.0f) {
                eta = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                              tf_mul(tf_mul_f(b, 4.0f), cc))))),
                             tf_mul_f(cc, 2.0f));
            } else {
                eta = tf_div(tf_mul_f(b, 2.0f),
                             tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                               tf_mul(tf_mul_f(b, 4.0f), cc))))));
            }
        } else {
            const TwoFloat tempc = tf_add(tf_add(rhoinv, psi), phi);
            TwoFloat zz1, zz2, zz3;
            if (swtch) {
                cc  = tf_sub(tf_sub(tempc, tf_mul(dv.get(iim1), dpsi)),
                             tf_mul(dv.get(iip1), dphi));
                zz1 = tf_mul(tf_mul(dv.get(iim1), dv.get(iim1)), dpsi);
                zz3 = tf_mul(tf_mul(dv.get(iip1), dv.get(iip1)), dphi);
            } else {
                if (orgati) {
                    TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), dv.get(iim1));
                    temp1 = tf_mul(temp1, temp1);
                    cc  = tf_sub(tf_sub(tempc, tf_mul(dv.get(iip1), tf_add(dpsi, dphi))),
                                 tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));
                    zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));
                    zz3 = tf_mul(tf_mul(dv.get(iip1), dv.get(iip1)),
                                 tf_add(tf_sub(dpsi, temp1), dphi));
                } else {
                    TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), dv.get(iip1));
                    temp1 = tf_mul(temp1, temp1);
                    cc  = tf_sub(tf_sub(tempc, tf_mul(dv.get(iim1), tf_add(dpsi, dphi))),
                                 tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));
                    zz1 = tf_mul(tf_mul(dv.get(iim1), dv.get(iim1)),
                                 tf_add(dpsi, tf_sub(dphi, temp1)));
                    zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));
                }
            }
            zz2 = tf_mul(zii, zii);
            tf_set(t, zzStg + 1, zz1);
            tf_set(t, zzStg + 2, zz2);
            tf_set(t, zzStg + 3, zz3);
            int64_t etainfo = 0;
            M1DDlaed4Call6(niter2, orgati, cc, dv, t, iim1, zzStg, w, unitTmp, etainfo);
            if (etainfo != 0) {

                eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)
                                    : tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            } else {
                eta = tf_get(t, unitTmp + 7);
            }
        }
        if (tf_mul(w, eta).hi >= 0.0f) eta = tf_div(tf_neg(w), dw);
        temp = tf_add(tau, eta);
        if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {
            const TwoFloat eta1 = tf_div(tf_neg(w), dw);
            temp = tf_add(tau, eta1);
            TwoFloat eta2;
            if (w.hi < 0.0f) eta2 = tf_mul_f(tf_sub(dltub, tau), 0.5f);
            else             eta2 = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            if (dltlb.hi <= temp.hi && temp.hi <= dltub.hi) {
                TwoFloat sgnEta1;
                sgnEta1.hi = (eta1.hi > 0.0f) ? 1.0f : (eta1.hi < 0.0f ? -1.0f : 0.0f);
                sgnEta1.lo = 0.0f;
                eta = tf_mul(sgnEta1, tf_mul(tf_sqrt(tf_abs2(eta1)), tf_sqrt(tf_abs2(eta2))));
            } else {
                eta = eta2;
            }
        }
                    dvUpdate(dv, n, eta);
        tau = tf_add(tau, eta);
        prew = w;
        M1DDlaed4EvalILess(n, ii, iim1, iip1, dv, t, ZB, tau, rhoinv,
                           w, dpsi, dphi, phi, psi, erretm, dw);
        if (tf_mul(w, prew).hi > 0.0f &&
            tf_abs2(w).hi > tf_div_f(tf_abs2(prew), 10.0f).hi)
            swtch = !swtch;
    }
    info = 1;
    dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
    infoOut = info;
}














// ===== [W443] vectorised wnorm pass of M1DDlaed3 =====
//   The scalar original walks three O(k) chains per column j, all of them over GM:
//     SB_i  = tf_div(WB_i, Q_ij)                2 GM reads + 1 GM write per lane
//     nsq   = sum_i tf_mul(SB_i, SB_i)          2 GM reads per lane
//     Qb_ij = tf_div(SB_indx[i], sqrt(nsq))     2 GM reads + 1 GM write per lane
//   i.e. 7 k^2 GM scalar round-trips plus a double-float div/mul/sqrt per pair.
//   kWnormVec folds all three into one UB pass per column, over the 4*ceil8(k)-float
//   tile carved out of `gtile` (M1DDlaed3's n23/n12 GEMM tile: dead here, refilled by
//   the GEMM a few lines below) -- so no new UB plane and Process()'s budget is intact:
//     scalar gather -> AscendC::Div -> Mul -> 64-lane tree Add -> 8-lane scalar fold
//     -> SqrtScalar -> Muls(1/temp) -> scalar scatter back into Qb.
//   The tree folds 64-lane chunks into lanes [0,64) first (lane l of the accumulator
//   sums exactly the entries l, 64+l, 128+l, ... that exist), then s = 32/16/8 stay
//   VEC (they are 8-float aligned, same trick as M1DDsecReduce) and the surviving 8
//   lanes are folded in scalar.
//   Only the hi plane takes part and every value written back is tf_mk(v) (lo = 0),
//   the same convention as M1DTridiagBulkF32, so this evaluates
//       Q_new(i,j) = (w_indx[i] / Q_indx[i],j) / || w ./ Q_:,j ||_2
//   in f32 instead of double-float (~1e-6 relative; the platform tolerance is 1e-4 per
//   element / 5e-3 for V).  w (= WB) is column independent => gathered once per call.
//   lambda is untouched: the pass writes Qb (and, in the scalar original, SB) only.
//   ROLLBACK: kWnormVec = false -> the original scalar loop runs unchanged.
constexpr bool kWnormVec = true;

// Eligibility is a pure UB-size test, so neither the rollback nor a small tile can
// ever index outside gtile.
__aicore__ inline bool M1DWnormVecFits(int64_t k, const LocalTensor<float>* gtile) {
    if (gtile == nullptr || k < 2) return false;
    return gtile->GetSize() >= 4 * ((k + 7) / 8) * 8;
}

__aicore__ inline void M1DWnormVec(const TfCtx& t, LocalTensor<float>& tile,
                                   int64_t Qb, int64_t WB, int64_t n, int64_t k,
                                   LocalTensor<int32_t>& indxT, int64_t INDXB) {
    const event_t evW = EVENT_ID7;
    const int64_t ka = ((k + 7) / 8) * 8;
    LocalTensor<float> wt = tile;
    LocalTensor<float> qt = tile[ka];
    LocalTensor<float> st = tile[2 * ka];
    LocalTensor<float> sq = tile[3 * ka];
    for (int64_t i = 0; i < k; ++i) wt.SetValue(i, tf_get(t, WB + i + 1).hi);
    SetFlag<HardEvent::S_V>(evW); WaitFlag<HardEvent::S_V>(evW);
    for (int64_t j = 1; j <= k; ++j) {
        for (int64_t i = 0; i < k; ++i) qt.SetValue(i, tf_get(t, Qb + i * n + j).hi);
        SetFlag<HardEvent::S_V>(evW); WaitFlag<HardEvent::S_V>(evW);
        AscendC::Div(st, wt, qt, static_cast<uint32_t>(k));
        AscendC::Mul(sq, st, st, static_cast<uint32_t>(k));
        for (int64_t off = 64; off < k; off += 64) {
            const int64_t rem = k - off;
            AscendC::Add(sq, sq, sq[off], static_cast<uint32_t>((rem < 64) ? rem : 64));
        }
        if (k > 64) {
            for (int64_t s = 32; s >= 8; s >>= 1)
                AscendC::Add(sq, sq, sq[s], static_cast<uint32_t>(s));
        }
        SetFlag<HardEvent::V_S>(evW); WaitFlag<HardEvent::V_S>(evW);
        const int64_t nred = (k > 64) ? 8 : k;
        float nsq = 0.0f;
        for (int64_t i = 0; i < nred; ++i) nsq += sq.GetValue(i);
        const float temp = SqrtScalar(nsq);
        const float inv = (temp > 0.0f) ? (1.0f / temp) : 0.0f;
        AscendC::Muls(st, st, inv, static_cast<uint32_t>(k));
        SetFlag<HardEvent::V_S>(evW); WaitFlag<HardEvent::V_S>(evW);
        for (int64_t i = 0; i < k; ++i) {
            const int64_t ii = static_cast<int64_t>(indxT.GetValue(INDXB + i + 1));
            tf_set(t, Qb + i * n + j, tf_mk(st.GetValue(ii - 1)));
        }
    }
}


// ===== [W447] batched secular solver: lane = eigenvalue, k = reduction dim =====
// The scalar original (M1DDlaed4) solves ONE column at a time: two shell sums over its own
// pole range, then ~45 TwoFloat scalar ops (w / erretm / eta / brackets).  The lanes are
// independent, so a block of NB eigenvalues runs in lock-step with the pole index as the
// reduction dimension of a [k][NB] tile.  Only primitives the file already uses
// (Add/Sub/Mul/Div/Muls/Adds/Duplicate) appear below.  Every UB offset is `8 * <int64>`
// carried in units of 8 floats (mb = nb/8, nb % 8 == 0), so the W434 8-float alignment
// rule holds by construction.
constexpr bool    kLaed4Batch     = true;
constexpr int64_t kLaed4BatchN    = 32;   // lanes (eigenvalues) per block, 8 | N
constexpr int64_t kLaed4BatchK    = 64;   // largest merge size that takes the batch
constexpr int64_t kLaed4BatchMinK = 8;    // smaller merges are cheaper per column
constexpr int64_t kLaed4BatchIt   = 64;   // cap; a lane that misses it is deferred
constexpr float   kLaed4Big       = 1.0e30f;  // "outside this lane's shell" pole marker

// named tile planes (in units of nb); the 12 accumulator planes follow kLbSlots-12
constexpr int64_t kLbIIV = 0, kLbNIIV = 1, kLbCVH = 2, kLbCVL = 3,
                  kLbZR = 4, kLbETAH = 5, kLbETAL = 6,
                  kLbR0 = 7, kLbR1 = 8, kLbR2 = 9, kLbR3 = 10,
                  kLbS0 = 11, kLbS1 = 12, kLbS2 = 13;
constexpr int64_t kLbSlots = 14 + 12;    // + psi/dpsi/errlo/phi/dphi/errhi as (hi,lo)

// lanes this merge may use; 0 => keep the scalar column loop
__aicore__ inline int64_t M1DLaed4BatchNb(int64_t k, const LocalTensor<float>* gsec) {
    if (!kLaed4Batch) return 0;
    if (gsec == nullptr || k < kLaed4BatchMinK || k > kLaed4BatchK) return 0;
    int64_t nb = kLaed4BatchN;
    while (nb >= 8) {
        if ((2 * k + kLbSlots) * nb <= gsec->GetSize()) return nb;
        nb -= 8;
    }
    return 0;
}

// accumulate one term row into a planar (hi, lo) accumulator: M1DDsecChunk3's two_sum fold
// verbatim, so the arithmetic matches the vector path w437 already validated.
__aicore__ inline void M1DLbAcc(LocalTensor<float>& m, int64_t ah, int64_t al,
                                int64_t term, int64_t s0, int64_t s1, int64_t s2,
                                uint32_t cnt) {
    AscendC::Add(m[8 * s0], m[8 * ah], m[8 * term], cnt);
    AscendC::Sub(m[8 * s1], m[8 * s0], m[8 * ah], cnt);
    AscendC::Sub(m[8 * s2], m[8 * s0], m[8 * s1], cnt);
    AscendC::Sub(m[8 * s2], m[8 * ah], m[8 * s2], cnt);
    AscendC::Sub(m[8 * s1], m[8 * term], m[8 * s1], cnt);
    AscendC::Add(m[8 * s2], m[8 * s2], m[8 * s1], cnt);
    AscendC::Add(m[8 * al], m[8 * al], m[8 * s2], cnt);
    AscendC::Muls(m[8 * ah], m[8 * s0], 1.0f, cnt);
}

// (re)build both shell planes for the current per-lane (base + tau) and shell limits:
//   dLo[j][l] = D_j - c_l if j <= aLo[l] else BIG,   dHi[j][l] = ... if j >= aHi[l]
// Masked entries are never revisited by the incremental update (BIG - eta == BIG), so the
// shell structure survives every Newton step.
__aicore__ inline void M1DLbBuild(LocalTensor<float>& m, int64_t k, int64_t mb,
                                  const TwoFloat* aC, const int64_t* aLo,
                                  const int64_t* aHi, int64_t nb, const TfCtx& pctx,
                                  int64_t poleBase) {
    const uint32_t cnt = (uint32_t)nb;
    const int64_t cvh = (2 * k + kLbCVH) * mb, cvl = (2 * k + kLbCVL) * mb;
    const int64_t r0 = (2 * k + kLbR0) * mb, r1 = (2 * k + kLbR1) * mb,
                  r2 = (2 * k + kLbR2) * mb, r3 = (2 * k + kLbR3) * mb;
    for (int64_t l = 0; l < nb; ++l) {
        m.SetValue(8 * cvh + l, aC[l].hi);
        m.SetValue(8 * cvl + l, aC[l].lo);
    }
    // scalar plane writes above -> the VEC reads below (and the iiv/nii/eta ramps the
    // callers write just before this call)
    AscendC::SetFlag<HardEvent::S_V>(EVENT_ID7);
    AscendC::WaitFlag<HardEvent::S_V>(EVENT_ID7);
    for (int64_t j = 1; j <= k; ++j) {
        const int64_t lo = (j - 1) * mb;                     // low row j  -> plane j-1
        const int64_t hi = k * mb + (j - 1) * mb;            // high row j -> plane k+j-1
        const TwoFloat p = tf_get(pctx, poleBase + j);
        AscendC::Duplicate(m[8 * r0], p.hi, cnt);
        AscendC::Duplicate(m[8 * r1], p.lo, cnt);
        AscendC::Sub(m[8 * r2], m[8 * r0], m[8 * cvh], cnt);   // D.hi - c.hi
        AscendC::Sub(m[8 * r3], m[8 * r1], m[8 * cvl], cnt);   // D.lo - c.lo
        AscendC::Add(m[8 * r2], m[8 * r2], m[8 * r3], cnt);    // delta
        AscendC::Muls(m[8 * lo], m[8 * r2], 1.0f, cnt);
        AscendC::Muls(m[8 * hi], m[8 * r2], 1.0f, cnt);
    }
    int64_t loMin = aLo[0], loMax = aLo[0], hiMin = aHi[0], hiMax = aHi[0];
    for (int64_t l = 1; l < nb; ++l) {
        if (aLo[l] < loMin) loMin = aLo[l];
        if (aLo[l] > loMax) loMax = aLo[l];
        if (aHi[l] < hiMin) hiMin = aHi[l];
        if (aHi[l] > hiMax) hiMax = aHi[l];
    }
    for (int64_t j = 1; j <= k; ++j) {
        const int64_t lo = (j - 1) * mb, hi = k * mb + (j - 1) * mb;
        if (j > loMax) AscendC::Duplicate(m[8 * lo], kLaed4Big, cnt);
        else if (j > loMin)
            for (int64_t l = 0; l < nb; ++l)
                if (j > aLo[l]) m.SetValue(8 * lo + l, kLaed4Big);
        if (j < hiMin) AscendC::Duplicate(m[8 * hi], kLaed4Big, cnt);
        else if (j < hiMax)
            for (int64_t l = 0; l < nb; ++l)
                if (j < aHi[l]) m.SetValue(8 * hi + l, kLaed4Big);
    }
}

// psi/dpsi/errlo over the low shell, phi/dphi/errhi over the high shell, all per lane.
// jlo = largest low-shell pole, jhi = smallest high-shell pole (other rows are BIG anyway).
__aicore__ inline void M1DLbSums(LocalTensor<float>& m, int64_t k, int64_t mb,
                                 int64_t jlo, int64_t jhi, const TfCtx& pctx, int64_t zb,
                                 const int64_t* acc, int64_t nb) {
    const uint32_t cnt = (uint32_t)nb;
    for (int64_t a = 0; a < 6; ++a) {
        const int64_t ah = acc[a], al = acc[a] + mb;
        AscendC::Duplicate(m[8 * ah], 0.0f, cnt);
        AscendC::Duplicate(m[8 * al], 0.0f, cnt);
    }
    const int64_t zr = (2 * k + kLbZR) * mb, iiv = (2 * k + kLbIIV) * mb,
                  nii = (2 * k + kLbNIIV) * mb;
    const int64_t r0 = (2 * k + kLbR0) * mb, r1 = (2 * k + kLbR1) * mb,
                  r2 = (2 * k + kLbR2) * mb, r3 = (2 * k + kLbR3) * mb;
    const int64_t s0 = (2 * k + kLbS0) * mb, s1 = (2 * k + kLbS1) * mb,
                  s2 = (2 * k + kLbS2) * mb;
    for (int64_t j = 1; j <= jlo; ++j) {
        const int64_t drow = (j - 1) * mb;
        const int64_t ah = acc[0], al = acc[0] + mb;
        const int64_t dh = acc[1], dl = acc[1] + mb;
        const int64_t eh = acc[2], el = acc[2] + mb;
        const float zj = tf_get(pctx, zb + j).hi;
        AscendC::Duplicate(m[8 * zr], zj, cnt);
        AscendC::Div(m[8 * r0], m[8 * zr], m[8 * drow], cnt);     // t = z / d
        AscendC::Mul(m[8 * r1], m[8 * zr], m[8 * r0], cnt);       // z*t
        AscendC::Mul(m[8 * r2], m[8 * r0], m[8 * r0], cnt);       // t*t
        AscendC::Adds(m[8 * r3], m[8 * iiv], -(float)j, cnt);     // iim1+1-j
        AscendC::Mul(m[8 * r0], m[8 * r1], m[8 * r3], cnt);       // (iim1+1-j) z t
        M1DLbAcc(m, ah, al, r1, s0, s1, s2, cnt);                 // psi
        M1DLbAcc(m, dh, dl, r2, s0, s1, s2, cnt);                 // dpsi
        M1DLbAcc(m, eh, el, r0, s0, s1, s2, cnt);                 // errlo
    }
    for (int64_t j = jhi; j <= k; ++j) {
        const int64_t drow = k * mb + (j - 1) * mb;
        const int64_t ah = acc[3], al = acc[3] + mb;
        const int64_t dh = acc[4], dl = acc[4] + mb;
        const int64_t eh = acc[5], el = acc[5] + mb;
        const float zj = tf_get(pctx, zb + j).hi;
        AscendC::Duplicate(m[8 * zr], zj, cnt);
        AscendC::Div(m[8 * r0], m[8 * zr], m[8 * drow], cnt);
        AscendC::Mul(m[8 * r1], m[8 * zr], m[8 * r0], cnt);
        AscendC::Mul(m[8 * r2], m[8 * r0], m[8 * r0], cnt);
        AscendC::Adds(m[8 * r3], m[8 * nii], (float)j, cnt);      // j-iip1+1
        AscendC::Mul(m[8 * r0], m[8 * r1], m[8 * r3], cnt);
        M1DLbAcc(m, ah, al, r1, s0, s1, s2, cnt);                 // phi
        M1DLbAcc(m, dh, dl, r2, s0, s1, s2, cnt);                 // dphi
        M1DLbAcc(m, eh, el, r0, s0, s1, s2, cnt);                 // errhi
    }
}

// Solve columns j = 1..k of one merge in blocks of nb lanes, writing DB[1..k] and the
// DELTAB column Qb(:,j) exactly like the scalar loop (deferred lanes -> M1DDlaed4).
__aicore__ inline void M1DDlaed4BatchAll(int64_t k, int64_t n, const TfCtx& t,
                                         const TfCtx& pctx, int64_t poleBase,
                                         int64_t weightBase, int64_t DB, TwoFloat rho,
                                         int64_t deltaBase, const DeltaV& dv,
                                         LocalTensor<float>* gsec, int64_t Qb,
                                         int64_t nb) {
    const TwoFloat eps = tf_mk(2.220446049250313e-16f);
    const TwoFloat rhoinv = tf_div(tf_mk(1.0f), rho);
    LocalTensor<float>& m = *gsec;
    const int64_t mb = nb >> 3;             // plane stride in 8-float units
    const int64_t etah = (2 * k + kLbETAH) * mb, etal = (2 * k + kLbETAL) * mb;
    const int64_t iiv = (2 * k + kLbIIV) * mb, nii = (2 * k + kLbNIIV) * mb;
    int64_t acc[6];
    for (int64_t a = 0; a < 6; ++a) acc[a] = (2 * k + kLbSlots - 12 + 2 * a) * mb;
    TwoFloat aC[kLaed4BatchN];
    TwoFloat aTau[kLaed4BatchN], aLtl[kLaed4BatchN], aUtl[kLaed4BatchN];
    TwoFloat aBas[kLaed4BatchN], aW[kLaed4BatchN], aPrw[kLaed4BatchN];
    int64_t aI[kLaed4BatchN], aII[kLaed4BatchN], aLo[kLaed4BatchN], aHi[kLaed4BatchN];
    int64_t aDef[kLaed4BatchN];
    bool aOrg[kLaed4BatchN], aSwt[kLaed4BatchN];

    for (int64_t i0 = 1; i0 <= k; i0 += nb) {
        const int64_t iLast = (i0 + nb - 1 < k - 1) ? (i0 + nb - 1) : (k - 1);
        for (int64_t l = 0; l < nb; ++l) {
            const int64_t il0 = i0 + l;
            const int64_t il = (il0 <= k - 1) ? il0 : (k - 1);
            aI[l]  = il;
            // 0 live, 1 deferred to the scalar solver, 2 dead.
            // i == k is ALWAYS deferred (its scalar path is the `i == n` branch), and
            // every column must be written, so it can never be marked dead.
            aDef[l] = (il0 <= k - 1) ? 0 : ((il0 == k) ? 1 : 2);
            // Both EDGE columns are always handed to the scalar solver in S1: column 1
            // (i == 1) and column k (i == n) are the two special branches of DLAED4 whose
            // setup differs from the generic 3-pole quadratic. Everything strictly inside
            // (2 <= j <= k-1) is batched.
            if (il0 == 1) aDef[l] = 1;
            const TwoFloat di   = tf_get(pctx, poleBase + il);
            const TwoFloat dip1 = tf_get(pctx, poleBase + il + 1);
            aBas[l] = di;
            aTau[l] = tf_mul_f(tf_sub(dip1, di), 0.5f);
            aLtl[l] = tf_mk(0.0f); aUtl[l] = tf_mk(0.0f);
            aOrg[l] = false; aSwt[l] = false;
            aW[l] = tf_mk(0.0f); aPrw[l] = tf_mk(0.0f);
            aII[l] = il;
            aC[l]  = tf_add(aBas[l], aTau[l]);
            aLo[l] = il;            // union shell: low  j <= i
            aHi[l] = il + 2;        // union shell: high j >= i+2
            m.SetValue(8 * iiv + l, (float)il);
            m.SetValue(8 * nii + l, -(float)(il + 2));
            m.SetValue(8 * etah + l, 0.0f);
            m.SetValue(8 * etal + l, 0.0f);
        }
        // ---- shells + sums at the midpoint, before orgati is known ------------------
        M1DLbBuild(m, k, mb, aC, aLo, aHi, nb, pctx, poleBase);
        {
            int64_t jlo = aLo[0], jhi = aHi[0];
            for (int64_t l = 1; l < nb; ++l) {
                if (aLo[l] > jlo) jlo = aLo[l];
                if (aHi[l] < jhi) jhi = aHi[l];
            }
            M1DLbSums(m, k, mb, jlo, jhi, pctx, weightBase, acc, nb);
        }
        AscendC::SetFlag<HardEvent::V_S>(EVENT_ID7);
        AscendC::WaitFlag<HardEvent::V_S>(EVENT_ID7);
        for (int64_t l = 0; l < nb; ++l) {
            if (aDef[l] != 0) continue;
            const int64_t il = aI[l];
            TwoFloat psiU, phiU;
            psiU.hi = m.GetValue(8 * acc[0] + l);
            psiU.lo = m.GetValue(8 * (acc[0] + mb) + l);
            phiU.hi = m.GetValue(8 * acc[3] + l);
            phiU.lo = m.GetValue(8 * (acc[3] + mb) + l);
            const TwoFloat zi   = tf_get(pctx, weightBase + il);
            const TwoFloat zip1 = tf_get(pctx, weightBase + il + 1);
            const TwoFloat dip1 = tf_get(pctx, poleBase + il + 1);
            const TwoFloat del  = tf_sub(dip1, aBas[l]);
            const TwoFloat midpt = tf_mul_f(del, 0.5f);
            const TwoFloat dzi   = tf_neg(aTau[l]);       // D_i - base - tau, base == D_i
            const TwoFloat dzip1 = tf_sub(tf_sub(dip1, aBas[l]), aTau[l]);
            const TwoFloat vi    = tf_div(tf_mul(zi, zi), dzi);
            const TwoFloat vip1  = tf_div(tf_mul(zip1, zip1), dzip1);
            const TwoFloat psi   = tf_sub(psiU, vi);
            const TwoFloat cc0   = tf_add(tf_add(rhoinv, psi), phiU);
            const TwoFloat w     = tf_add(tf_add(cc0, vi), vip1);
            TwoFloat tau, dltlb, dltub;
            if (w.hi > 0.0f) {
                aOrg[l] = true;
                const TwoFloat a = tf_add(tf_mul(cc0, del),
                                          tf_add(tf_mul(zi, zi), tf_mul(zip1, zip1)));
                const TwoFloat b = tf_mul(tf_mul(zi, zi), del);
                const TwoFloat disc = tf_sub(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
                if (a.hi > 0.0f)
                    tau = tf_div(tf_mul_f(b, 2.0f), tf_add(a, tf_sqrt(tf_abs2(disc))));
                else
                    tau = tf_div(tf_sub(a, tf_sqrt(tf_abs2(disc))), tf_mul_f(cc0, 2.0f));
                dltlb = tf_mk(0.0f); dltub = midpt;
            } else {
                aOrg[l] = false;
                const TwoFloat a = tf_sub(tf_mul(cc0, del),
                                          tf_add(tf_mul(zi, zi), tf_mul(zip1, zip1)));
                const TwoFloat b = tf_mul(tf_mul(zip1, zip1), del);
                const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
                if (a.hi < 0.0f)
                    tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(a, tf_sqrt(tf_abs2(disc))));
                else
                    tau = tf_div(tf_neg(tf_add(a, tf_sqrt(tf_abs2(disc)))),
                                 tf_mul_f(cc0, 2.0f));
                dltlb = tf_neg(midpt); dltub = tf_mk(0.0f);
            }
            aTau[l] = tau; aLtl[l] = dltlb; aUtl[l] = dltub;
            aBas[l] = aOrg[l] ? tf_get(pctx, poleBase + il) : dip1;
            aII[l]  = aOrg[l] ? il : (il + 1);
            aC[l]   = tf_add(aBas[l], aTau[l]);
            aLo[l]  = aII[l] - 1;   // exact shells: low j <= iim1, high j >= iip1
            aHi[l]  = aII[l] + 1;
        }
        // per-lane weight ramps: low (iim1+1-j), high (j-iip1+1) = j-(iip1-1)
        for (int64_t l = 0; l < nb; ++l) {
            m.SetValue(8 * iiv + l, (float)(aLo[l] + 1));
            m.SetValue(8 * nii + l, -(float)(aHi[l] - 1));
        }
        M1DLbBuild(m, k, mb, aC, aLo, aHi, nb, pctx, poleBase);
        // ---- Newton/secant in lock-step --------------------------------------------
        for (int64_t iter = 1; iter <= kLaed4BatchIt; ++iter) {
            int64_t jlo = aLo[0], jhi = aHi[0];
            for (int64_t l = 1; l < nb; ++l) {
                if (aLo[l] > jlo) jlo = aLo[l];
                if (aHi[l] < jhi) jhi = aHi[l];
            }
            M1DLbSums(m, k, mb, jlo, jhi, pctx, weightBase, acc, nb);
            AscendC::SetFlag<HardEvent::V_S>(EVENT_ID7);
            AscendC::WaitFlag<HardEvent::V_S>(EVENT_ID7);
            int64_t live = 0;
            for (int64_t l = 0; l < nb; ++l) {
                if (aDef[l] != 0) continue;
                const int64_t il = aI[l], ii = aII[l];
                TwoFloat psiL, dpsiL, phiL, dphiL, errL, errHi;
                psiL.hi  = m.GetValue(8 * acc[0] + l);
                psiL.lo  = m.GetValue(8 * (acc[0] + mb) + l);
                dpsiL.hi = m.GetValue(8 * acc[1] + l);
                dpsiL.lo = m.GetValue(8 * (acc[1] + mb) + l);
                errL.hi  = m.GetValue(8 * acc[2] + l);
                errL.lo  = m.GetValue(8 * (acc[2] + mb) + l);
                phiL.hi  = m.GetValue(8 * acc[3] + l);
                phiL.lo  = m.GetValue(8 * (acc[3] + mb) + l);
                dphiL.hi = m.GetValue(8 * acc[4] + l);
                dphiL.lo = m.GetValue(8 * (acc[4] + mb) + l);
                errHi.hi = m.GetValue(8 * acc[5] + l);
                errHi.lo = m.GetValue(8 * (acc[5] + mb) + l);
                errL = tf_abs2(errL);
                errL = tf_add(errL, errHi);
                const TwoFloat polei = tf_get(pctx, poleBase + il);
                const TwoFloat dip1  = tf_get(pctx, poleBase + il + 1);
                const TwoFloat zi   = tf_get(pctx, weightBase + il);
                const TwoFloat zip1 = tf_get(pctx, weightBase + il + 1);
                const TwoFloat bs   = aBas[l];
                const TwoFloat del  = tf_sub(dip1, polei);
                const TwoFloat dvi   = tf_sub(tf_sub(polei, bs), aTau[l]);
                const TwoFloat dvip1 = tf_sub(tf_sub(dip1, bs), aTau[l]);
                const TwoFloat zii   = tf_get(pctx, weightBase + ii);
                const TwoFloat dvii  = tf_sub(tf_sub(tf_get(pctx, poleBase + ii), bs),
                                              aTau[l]);
                const TwoFloat temp  = tf_div(zii, dvii);
                const TwoFloat dw    = tf_add(tf_add(dpsiL, dphiL), tf_mul(temp, temp));
                const TwoFloat temp2 = tf_mul(zii, temp);
                const TwoFloat w = tf_add(tf_add(tf_add(rhoinv, phiL), psiL), temp2);
                TwoFloat erretm = tf_mul_f(tf_sub(phiL, psiL), 8.0f);
                erretm = tf_add(erretm, errL);
                erretm = tf_add(erretm, tf_mul_f(rhoinv, 2.0f));
                erretm = tf_add(erretm, tf_add(tf_mul_f(tf_abs2(temp2), 3.0f),
                                               tf_mul(tf_abs2(aTau[l]), dw)));
                if (iter == 1) {
                    bool swtch3 = aOrg[l] ? (w.hi < 0.0f) : (w.hi > 0.0f);
                    if (ii == 1 || ii == k) swtch3 = false;
                    if (swtch3) { aDef[l] = 1; continue; }   // laed6 lane -> scalar
                } else {
                    if (aOrg[l]) { if (tf_neg(w).hi > tf_div_f(tf_abs2(aPrw[l]), 10.0f).hi)
                                       aSwt[l] = !aSwt[l]; }
                    else         { if (w.hi > tf_div_f(tf_abs2(aPrw[l]), 10.0f).hi)
                                       aSwt[l] = !aSwt[l]; }
                }
                // Same test the scalar path takes at this size: the loose f32 residual
                // is only legitimate where the scalar original also takes it
                // (M1DDsecConverged is false when dv.ub == nullptr, i.e. n < 128).
                if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi ||
                    M1DDsecConverged(dv, w, erretm)) {
                    aW[l] = w;                                // converged in the batch
                    m.SetValue(8 * etah + l, 0.0f);
                    m.SetValue(8 * etal + l, 0.0f);
                    aDef[l] = 4;
                    continue;
                }
                if (w.hi <= 0.0f) { if (aTau[l].hi > aLtl[l].hi) aLtl[l] = aTau[l]; }
                else              { if (aTau[l].hi < aUtl[l].hi) aUtl[l] = aTau[l]; }
                aW[l] = w; aPrw[l] = w;
                TwoFloat eta, cc, a, b;
                if (!aSwt[l]) {
                    if (aOrg[l]) {
                        const TwoFloat q = tf_div(zi, dvi);
                        cc = tf_sub(tf_sub(w, tf_mul(dvip1, dw)),
                                    tf_mul(tf_neg(del), tf_mul(q, q)));
                    } else {
                        const TwoFloat q = tf_div(zip1, dvip1);
                        cc = tf_sub(tf_sub(w, tf_mul(dvi, dw)), tf_mul(del, tf_mul(q, q)));
                    }
                } else {
                    const TwoFloat tt = tf_div(zii, dvii);
                    if (aOrg[l]) dpsiL = tf_add(dpsiL, tf_mul(tt, tt));
                    else         dphiL = tf_add(dphiL, tf_mul(tt, tt));
                    cc = tf_sub(tf_sub(w, tf_mul(dvi, dpsiL)), tf_mul(dvip1, dphiL));
                }
                a = tf_sub(tf_mul(tf_add(dvi, dvip1), w), tf_mul(tf_mul(dvi, dvip1), dw));
                b = tf_mul(tf_mul(dvi, dvip1), w);
                if (cc.hi == 0.0f) {
                    if (a.hi == 0.0f) {
                        if (!aSwt[l]) {
                            if (aOrg[l])
                                a = tf_add(tf_mul(zi, zi),
                                           tf_mul(tf_mul(dvip1, dvip1),
                                                  tf_add(dpsiL, dphiL)));
                            else
                                a = tf_add(tf_mul(zip1, zip1),
                                           tf_mul(tf_mul(dvi, dvi),
                                                  tf_add(dpsiL, dphiL)));
                        } else {
                            a = tf_add(tf_mul(tf_mul(dvi, dvi), dpsiL),
                                       tf_mul(tf_mul(dvip1, dvip1), dphiL));
                        }
                    }
                    eta = tf_div(b, a);
                } else if (a.hi <= 0.0f) {
                    const TwoFloat sq = tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                   tf_mul(tf_mul_f(b, 4.0f), cc))));
                    eta = tf_div(tf_sub(a, sq), tf_mul_f(cc, 2.0f));
                } else {
                    const TwoFloat sq = tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                   tf_mul(tf_mul_f(b, 4.0f), cc))));
                    eta = tf_div(tf_mul_f(b, 2.0f), tf_add(a, sq));
                }
                if (tf_mul(w, eta).hi >= 0.0f) eta = tf_div(tf_neg(w), dw);
                TwoFloat tmp = tf_add(aTau[l], eta);
                if (tmp.hi > aUtl[l].hi || tmp.hi < aLtl[l].hi) {
                    const TwoFloat eta1 = tf_div(tf_neg(w), dw);
                    tmp = tf_add(aTau[l], eta1);
                    TwoFloat eta2;
                    if (w.hi < 0.0f) eta2 = tf_mul_f(tf_sub(aUtl[l], aTau[l]), 0.5f);
                    else             eta2 = tf_mul_f(tf_sub(aLtl[l], aTau[l]), 0.5f);
                    if (aLtl[l].hi <= tmp.hi && tmp.hi <= aUtl[l].hi) {
                        TwoFloat sgnEta1;
                        sgnEta1.hi = (eta1.hi > 0.0f) ? 1.0f : (eta1.hi < 0.0f ? -1.0f : 0.0f);
                        sgnEta1.lo = 0.0f;
                        eta = tf_mul(sgnEta1,
                                     tf_mul(tf_sqrt(tf_abs2(eta1)), tf_sqrt(tf_abs2(eta2))));
                    } else {
                        eta = eta2;
                    }
                }
                aTau[l] = tf_add(aTau[l], eta);
                aC[l]  = tf_add(aBas[l], aTau[l]);
                m.SetValue(8 * etah + l, eta.hi);
                m.SetValue(8 * etal + l, eta.lo);
                ++live;
            }
            AscendC::SetFlag<HardEvent::S_V>(EVENT_ID7);
            AscendC::WaitFlag<HardEvent::S_V>(EVENT_ID7);
            const uint32_t cnt = (uint32_t)nb;
            for (int64_t j = 1; j <= k; ++j) {
                const int64_t lo = (j - 1) * mb, hi = k * mb + (j - 1) * mb;
                AscendC::Sub(m[8 * lo], m[8 * lo], m[8 * etah], cnt);
                AscendC::Sub(m[8 * lo], m[8 * lo], m[8 * etal], cnt);
                AscendC::Sub(m[8 * hi], m[8 * hi], m[8 * etah], cnt);
                AscendC::Sub(m[8 * hi], m[8 * hi], m[8 * etal], cnt);
            }
            if (live == 0) break;
        }
        // ---- write out: solved lanes from the batch, the rest through M1DDlaed4 -----
        for (int64_t l = 0; l < nb; ++l) {
            if (aDef[l] == 2) continue;
            const int64_t j = i0 + l;      // the COLUMN, not the clamped lane index
            TwoFloat dlam = tf_mk(0.0f);
            if (aDef[l] == 4) {
                dlam = tf_add(aBas[l], aTau[l]);
                tf_set(t, DB + j, dlam);
                const float ch = aC[l].hi, cl = aC[l].lo;
                for (int64_t i = 1; i <= k; ++i) {
                    const TwoFloat p = tf_get(pctx, poleBase + i);
                    tf_set(t, Qb + (i - 1) * n + j, tf_mk((p.hi - ch) + (p.lo - cl)));
                }
            } else {
                int64_t info = 0;
                M1DDlaed4(k, j, pctx, poleBase, weightBase, rho, deltaBase, dv, dlam, info);
                tf_set(t, DB + j, dlam);
                for (int64_t i = 1; i <= k; ++i) {
                    tf_set(t, Qb + (i - 1) * n + j, dv.get(i));
                }
            }
        }
    }
}

__aicore__ inline void M1DDlaed3(int64_t k, int64_t n, int64_t n1, const TfCtx& t,
                                 LocalTensor<float>* gtile, LocalTensor<float>* gacc,
                                int64_t rootN,
                                 int64_t DB, int64_t Qb, TwoFloat rho,
                                 int64_t DLAMBDAB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t WB, int64_t SB, LocalTensor<float>* gsec) {
    const event_t evG = EVENT_ID6;

    if (k == 0) {
        return;
    }





    const int64_t deltab = DLAMBDAB + k + 24;






    const bool cacheSecular = (gtile != nullptr && t.ub == nullptr);
    const TfCtx secularUb{gtile, nullptr};
    const TfCtx& secular = cacheSecular ? secularUb : t;
    const int64_t poleBase = cacheSecular ? 0 : DLAMBDAB;
    const int64_t weightBase = cacheSecular ? k + 1 : WB;
    const int64_t deltaBase = cacheSecular ? 2 * (k + 1) : deltab;
    if (cacheSecular) {
        SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(secular, poleBase + i, tf_get(t, DLAMBDAB + i));
            tf_set(secular, weightBase + i, tf_get(t, WB + i));
        }
    }

// [W434] the planar DELTAB/z mirror tile, exactly as in W392
    // [w388] planar DELTAB mirror in its OWN UB tile (gsec), never carved out of `gtile`.
    // Plane stride SP = ((k+2+7)/8)*8 floats = 32 B aligned, so every Add/Sub/Duplicate
    // operand below starts on an aligned UB address.
    //   [0,SP) hi plane | [SP,2SP) lo plane | [2SP,3SP) pole.hi | [3SP,4SP) pole.lo
    //   [4SP, 4SP+14*64) scratch  ->  4*SP + 896 floats
    DeltaV dv;
    dv.ctx  = secular;
    dv.base = deltaBase;
    dv.ub   = nullptr;
    dv.zHi  = -1;
    dv.zLo  = -1;
    // [W447] rootN >= 128 keeps w444's device-verified gate: at n < 128 the tile only
    // carries the laed4 batch planes now, so gsec != nullptr no longer implies dv.
    if (cacheSecular && gsec != nullptr && rootN >= 128) {
        const int64_t sp = ((k + 9) / 8) * 8;
        // [w392] 6*SP + 38*64 floats: the w388 layout plus a 2*SP planar z mirror; the
        // 38 chunk planes share M1DDvSubConst's scratch region (never live together).
        if (6 * sp + kSecPlanes * kSecChunk <= gsec->GetSize()) {
            dv.hi  = 0;
            dv.lo  = sp;
            dv.dHi = 2 * sp;
            dv.dLo = 3 * sp;
            dv.tmp = 4 * sp;
            dv.aPH = dv.tmp + 30 * kSecChunk;
            dv.aPL = dv.aPH + kSecChunk;
            dv.aDSH = dv.aPL + kSecChunk;
            dv.aDSL = dv.aDSH + kSecChunk;
            dv.aEH = dv.aDSL + kSecChunk;
            dv.aEL = dv.aEH + kSecChunk;
            dv.wt  = dv.aEL + kSecChunk;
            dv.lid = dv.wt + kSecChunk;
            dv.zHi = dv.tmp + kSecPlanes * kSecChunk;
            dv.zLo = dv.zHi + sp;
            dv.ub  = gsec;
            for (int64_t j = 1; j <= k; ++j) {
                const TwoFloat p = tf_get(secular, poleBase + j);
                gsec->SetValue(dv.dHi + j, p.hi);
                gsec->SetValue(dv.dLo + j, p.lo);
            }
        }
    }

    {
        // dv.ub != nullptr means n >= 128: the batch tile and the scalar solver's DeltaV
        // planes are the same buffer there (UB has no room for two), so the batch only
        // runs where the tile is exclusively its own.
        const int64_t lbNb = (dv.ub == nullptr) ? M1DLaed4BatchNb(k, gsec) : 0;
        if (lbNb > 0) {
            M1DDlaed4BatchAll(k, n, t, secular, poleBase, weightBase, DB, rho, deltaBase,
                              dv, gsec, Qb, lbNb);
        } else
        for (int64_t j = 1; j <= k; ++j) {
            TwoFloat dlam = tf_mk(0.0f);
            int64_t info = 0;
            M1DDlaed4(k, j, secular, poleBase, weightBase, rho, deltaBase, dv, dlam, info);
            tf_set(t, DB + j, dlam);
            for (int64_t i = 1; i <= k; ++i) {
                tf_set(t, Qb + (i - 1) * n + j, dv.get(i));
            }
        }
    }


    if (k == 1) {

    } else if (k == 2) {
        for (int64_t j = 1; j <= k; ++j) {
            const TwoFloat w1 = tf_get(t, Qb + (1 - 1) * n + j);
            const TwoFloat w2 = tf_get(t, Qb + (2 - 1) * n + j);
            tf_set(t, Qb + (1 - 1) * n + j,
                   (indxT.GetValue(INDXB + 1) == 1) ? w1 : w2);
            tf_set(t, Qb + (2 - 1) * n + j,
                   (indxT.GetValue(INDXB + 2) == 1) ? w1 : w2);
        }
    } else {

        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t, SB + i, tf_get(t, WB + i));
        }

        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t, WB + i, tf_get(t, Qb + (i - 1) * n + i));
        }

        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i < j; ++i) {
                const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));
            }
            for (int64_t i = j + 1; i <= k; ++i) {
                const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));
            }
        }

        for (int64_t i = 1; i <= k; ++i) {
            const TwoFloat wI = tf_get(t, WB + i);
            tf_set(t, WB + i, tf_copysign(tf_sqrt(tf_neg(wI)), tf_get(t, SB + i)));
        }

        // [W443] wnorm vector path; kWnormVec = false runs the untouched scalar loop.
        if (kWnormVec && M1DWnormVecFits(k, gtile)) {
            M1DWnormVec(t, *gtile, Qb, WB, n, k, indxT, INDXB);
        } else {
        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i <= k; ++i) {
                tf_set(t, SB + i, tf_div(tf_get(t, WB + i), tf_get(t, Qb + (i - 1) * n + j)));
            }

            TwoFloat nsq = tf_mk(0.0f);
            for (int64_t i = 1; i <= k; ++i) {
                nsq = tf_add(nsq, tf_mul(tf_get(t, SB + i), tf_get(t, SB + i)));
            }
            const TwoFloat temp = tf_sqrt(nsq);
            for (int64_t i = 1; i <= k; ++i) {
                const int64_t ii = indxT.GetValue(INDXB + i);
                tf_set(t, Qb + (i - 1) * n + j, tf_div(tf_get(t, SB + ii), temp));
            }
        }
        }
    }


    const int64_t n2  = n - n1;
    const int64_t n12 = ctotT.GetValue(CTOTB + 1) + ctotT.GetValue(CTOTB + 2);
    const int64_t n23 = ctotT.GetValue(CTOTB + 2) + ctotT.GetValue(CTOTB + 3);


    // [W432] 不再把 Q 拷进 SB：GEMM 直接读 Qb（精确行提到主循环前）
    const int64_t iq2 = n1 * n12 + 1;
    if (n23 != 0) {
        if (gtile != nullptr && gacc != nullptr && k > 0 && (n == rootN || (rootN > 50 && n >= 8))) {



            LocalTensor<float>& bt = *gtile;
            LocalTensor<float>& ac = *gacc;
            const int64_t o1 = ctotT.GetValue(CTOTB + 1);   // [W432] 源行基址
            const int64_t kcS = ((k < 128) ? ((k + 7) / 8) * 8 : 128);
            for (int64_t c0 = 0; c0 < k; c0 += kcS) {
                const int64_t kk = (((c0 + kcS) <= k) ? kcS : (k - c0));
                for (int64_t tt = 0; tt < n23; ++tt)
                    for (int64_t cc = 0; cc < kk; ++cc)
                        bt.SetValue(tt * kcS + cc,
                                    tf_get(t, Qb + (o1 + tt) * n + (c0 + cc + 1)).hi);
                SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                const bool exactRow1 = (rootN > 50 && n < rootN);
                if (exactRow1) {
                    // [W432] 精确行先算：此刻该 chunk 的列尚未被主循环覆写
                    for(int64_t cc=0;cc<kk;++cc){
                        TwoFloat sum=tf_mk(0.0f);
                        for(int64_t tt=1;tt<=n23;++tt)
                            sum=tf_add(sum,tf_mul(tf_get(t,Q2B + iq2 + (tt - 1) * n2 + (n2 - 1)),
                                tf_get(t,Qb + (o1 + tt - 1) * n + (c0 + cc + 1))));
                        tf_set(t,Qb + (n1 + n2 - 1) * n + (c0 + cc + 1),sum);
                    }
                }
                for (int64_t r = 1; r <= n2; ++r) {
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    if(exactRow1 && r == n2) continue;
                    const float a1 = tf_get(t, Q2B + iq2 + (r - 1)).hi;
                    for (int64_t cc = 0; cc < kk; ++cc) ac.SetValue(cc, a1 * bt.GetValue(cc));
                    SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                    for (int64_t tt = 2; tt <= n23; ++tt) {
                        const float av = tf_get(t, Q2B + iq2 + (tt - 1) * n2 + (r - 1)).hi;
                        if (av == 0.0f) continue;
                        AscendC::Axpy(ac, bt[(tt - 1) * kcS], av, (uint32_t)kk);
                    }
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    for (int64_t cc = 0; cc < kk; ++cc)
                        tf_set(t, Qb + (n1 + r - 1) * n + (c0 + cc + 1), tf_mk(ac.GetValue(cc)));
                }
            }
        } else {
        // [W432] n<=50 老路径：先整体快照到 SB（GEMM 标量 gather 用）
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n23; ++r) {
                tf_set(t, SB + (c - 1) * n23 + r,
                       tf_get(t, Qb + (ctotT.GetValue(CTOTB + 1) + r - 1) * n + c));
            }
        }
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                TwoFloat acc = tf_mk(0.0f);
                for (int64_t tt = 1; tt <= n23; ++tt) {

                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + iq2 + (tt - 1) * n2 + (r - 1)),
                                             tf_get(t, SB + (c - 1) * n23 + tt)));
                }
                tf_set(t, Qb + (n1 + r - 1) * n + c, acc);
            }
        }
        }
    } else {
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                tf_set(t, Qb + (n1 + r - 1) * n + c, tf_mk(0.0f));
            }
        }
    }


    // [W432] 同上
    if (n12 != 0) {
        if (gtile != nullptr && gacc != nullptr && k > 0 && (n == rootN || (rootN > 50 && n >= 8))) {

            LocalTensor<float>& bt = *gtile;
            LocalTensor<float>& ac = *gacc;
            const int64_t kcS = ((k < 128) ? ((k + 7) / 8) * 8 : 128);
            for (int64_t c0 = 0; c0 < k; c0 += kcS) {
                const int64_t kk = (((c0 + kcS) <= k) ? kcS : (k - c0));
                for (int64_t tt = 0; tt < n12; ++tt)
                    for (int64_t cc = 0; cc < kk; ++cc)
                        bt.SetValue(tt * kcS + cc,
                                    tf_get(t, Qb + tt * n + (c0 + cc + 1)).hi);
                SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                const bool exactRow2 = (rootN > 50 && n < rootN);
                if (exactRow2) {
                    // [W432] 精确行（r==1）先算
                    for(int64_t cc=0;cc<kk;++cc){
                        TwoFloat sum=tf_mk(0.0f);
                        for(int64_t tt=1;tt<=n12;++tt)
                            sum=tf_add(sum,tf_mul(tf_get(t,Q2B + (tt - 1) * n1 + 1),
                                tf_get(t,Qb + (tt - 1) * n + (c0 + cc + 1))));
                        tf_set(t,Qb + (c0 + cc + 1),sum);
                    }
                }
                for (int64_t r = 1; r <= n1; ++r) {
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    if(exactRow2 && r == 1) continue;
                    const float a1 = tf_get(t, Q2B + r).hi;
                    for (int64_t cc = 0; cc < kk; ++cc) ac.SetValue(cc, a1 * bt.GetValue(cc));
                    SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                    for (int64_t tt = 2; tt <= n12; ++tt) {
                        const float av = tf_get(t, Q2B + (tt - 1) * n1 + r).hi;
                        if (av == 0.0f) continue;
                        AscendC::Axpy(ac, bt[(tt - 1) * kcS], av, (uint32_t)kk);
                    }
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    for (int64_t cc = 0; cc < kk; ++cc)
                        tf_set(t, Qb + (r - 1) * n + (c0 + cc + 1), tf_mk(ac.GetValue(cc)));
                }
            }
        } else {
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n12; ++r) {
                tf_set(t, SB + (c - 1) * n12 + r, tf_get(t, Qb + (r - 1) * n + c));
            }
        }
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                TwoFloat acc = tf_mk(0.0f);
                for (int64_t tt = 1; tt <= n12; ++tt) {

                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + (tt - 1) * n1 + r),
                                             tf_get(t, SB + (c - 1) * n12 + tt)));
                }
                tf_set(t, Qb + (r - 1) * n + c, acc);
            }
        }
        }
    } else {
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                tf_set(t, Qb + (r - 1) * n + c, tf_mk(0.0f));
            }
        }
    }
}























__aicore__ inline int64_t M1DIdamax(int64_t nn, const TfCtx& t, int64_t XB) {
    int64_t best = 1;
    TwoFloat bv = tf_abs2(tf_get(t, XB + 1));
    for (int64_t i = 2; i <= nn; ++i) {
        const TwoFloat v = tf_abs2(tf_get(t, XB + i));
        if (v.hi > bv.hi || (v.hi == bv.hi && v.lo > bv.lo)) { bv = v; best = i; }
    }
    return best;
}


__aicore__ inline void M1DDrotCols(int64_t nn, const TfCtx& t, int64_t Qb, int64_t ld,
                                   int64_t j1, int64_t j2, TwoFloat cc, TwoFloat ss) {
    for (int64_t i = 1; i <= nn; ++i) {
        const TwoFloat x = tf_get(t, Qb + (i - 1) * ld + j1);
        const TwoFloat y = tf_get(t, Qb + (i - 1) * ld + j2);
        tf_set(t, Qb + (i - 1) * ld + j1, tf_add(tf_mul(cc, x), tf_mul(ss, y)));
        tf_set(t, Qb + (i - 1) * ld + j2, tf_sub(tf_mul(cc, y), tf_mul(ss, x)));
    }
}

__aicore__ inline void M1DDlaed2(int64_t n, int64_t n1, const TfCtx& t,
                                 int64_t DB, int64_t Qb, LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 TwoFloat& rho, int64_t ZB, int64_t EPS_SCALE_I32,
                                 int64_t DLAMBDAB, int64_t WB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t& kOut) {
    (void)EPS_SCALE_I32;
    const TwoFloat eps = tf_mk(1.1102230246251565e-16f);
    const int64_t n2 = n - n1;
    const int64_t n1p1 = n1 + 1;


    if (rho.hi < 0.0f)
        for (int64_t i = n1p1; i <= n; ++i) tf_set(t, ZB + i, tf_neg(tf_get(t, ZB + i)));

    {
        const TwoFloat tt = tf_div(tf_mk(1.0f), tf_sqrt(tf_mk(2.0f)));
        for (int64_t i = 1; i <= n; ++i) tf_set(t, ZB + i, tf_mul(tt, tf_get(t, ZB + i)));
    }

    rho = tf_abs2(tf_mul_f(rho, 2.0f));

    for (int64_t i = n1p1; i <= n; ++i)
        indxqT.SetValue(INDXQB + i, static_cast<int32_t>(indxqT.GetValue(INDXQB + i) + n1));

    for (int64_t i = 1; i <= n; ++i)
        tf_set(t, DLAMBDAB + i, tf_get(t, DB + indxqT.GetValue(INDXQB + i)));

    Dlamrg(n1, n2, t, (DLAMBDAB + 1) * 2, 2, 1, 1, indxcT, INDXCB + 1);

    for (int64_t i = 1; i <= n; ++i)
        indxT.SetValue(INDXB + i, indxqT.GetValue(INDXQB + indxcT.GetValue(INDXCB + i)));

    const int64_t imax = M1DIdamax(n, t, ZB);
    const int64_t jmax = M1DIdamax(n, t, DB);
    const TwoFloat avz = tf_abs2(tf_get(t, ZB + imax));
    const TwoFloat avd = tf_abs2(tf_get(t, DB + jmax));
    const TwoFloat mxv = (avd.hi > avz.hi || (avd.hi == avz.hi && avd.lo >= avz.lo)) ? avd : avz;
    const TwoFloat tol = tf_mul(tf_mul_f(eps, 8.0f), mxv);


    if (tf_le(tf_mul(rho, tf_abs2(tf_get(t, ZB + imax))), tol)) {
        int64_t iq2 = 1;
        for (int64_t j = 1; j <= n; ++j) {
            const int64_t ii = indxT.GetValue(INDXB + j);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (r - 1) * n + ii));
            tf_set(t, DLAMBDAB + j, tf_get(t, DB + ii));
            iq2 += n;
        }

        for (int64_t c = 1; c <= n; ++c)
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Qb + (r - 1) * n + c, tf_get(t, Q2B + (c - 1) * n + r));
        for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_get(t, DLAMBDAB + i));
        kOut = 0;
        return;
    }


    for (int64_t i = 1; i <= n1; ++i) ctotT.SetValue(CTOTB + i, 1);
    for (int64_t i = n1p1; i <= n; ++i) ctotT.SetValue(CTOTB + i, 3);


    int64_t k = 0, k2 = n + 1;
    int64_t pj = 0;
    bool goto100 = false;
    int64_t j = 1;




    while (j <= n) {
        const int64_t nj = indxT.GetValue(INDXB + j);
        if (tf_le(tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))), tol)) {
            k2 -= 1;
            ctotT.SetValue(CTOTB + nj, 4);
            indxpT.SetValue(INDXPB + k2, static_cast<int32_t>(nj));
            if (j == n) { goto100 = true; break; }
            j += 1;
        } else {
            pj = nj;
            break;
        }
    }
    if (!goto100) {
        for (;;) {
            j += 1;
            if (j > n) { goto100 = true; break; }
            const int64_t nj = indxT.GetValue(INDXB + j);
            if (tf_le(tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))), tol)) {
                k2 -= 1;
                ctotT.SetValue(CTOTB + nj, 4);
                indxpT.SetValue(INDXPB + k2, static_cast<int32_t>(nj));
            } else {
                TwoFloat ssv = tf_get(t, ZB + pj);
                TwoFloat ccv = tf_get(t, ZB + nj);
                const TwoFloat tauv = M1DDlapy2(ccv, ssv);
                TwoFloat ttv = tf_sub(tf_get(t, DB + nj), tf_get(t, DB + pj));
                ccv = tf_div(ccv, tauv);
                ssv = tf_neg(tf_div(ssv, tauv));
                if (tf_le(tf_abs2(tf_mul(tf_mul(ttv, ccv), ssv)), tol)) {
                    tf_set(t, ZB + nj, tauv);
                    tf_set(t, ZB + pj, tf_mk(0.0f));
                    if (ctotT.GetValue(CTOTB + nj) != ctotT.GetValue(CTOTB + pj))
                        ctotT.SetValue(CTOTB + nj, 2);
                    ctotT.SetValue(CTOTB + pj, 4);
                    M1DDrotCols(n, t, Qb, n, pj, nj, ccv, ssv);
                    ttv = tf_add(tf_mul(tf_get(t, DB + pj), tf_mul(ccv, ccv)),
                                 tf_mul(tf_get(t, DB + nj), tf_mul(ssv, ssv)));
                    tf_set(t, DB + nj, tf_add(tf_mul(tf_get(t, DB + pj), tf_mul(ssv, ssv)),
                                              tf_mul(tf_get(t, DB + nj), tf_mul(ccv, ccv))));
                    tf_set(t, DB + pj, ttv);
                    k2 -= 1;

                    int64_t ii = 1;
                    for (;;) {
                        if (k2 + ii <= n) {
                            if (tf_get(t, DB + pj).hi <
                                tf_get(t, DB + indxpT.GetValue(INDXPB + k2 + ii)).hi) {
                                indxpT.SetValue(INDXPB + k2 + ii - 1,
                                                indxpT.GetValue(INDXPB + k2 + ii));
                                indxpT.SetValue(INDXPB + k2 + ii, static_cast<int32_t>(pj));
                                ii += 1;
                                continue;
                            }
                            indxpT.SetValue(INDXPB + k2 + ii - 1, static_cast<int32_t>(pj));
                            break;
                        }
                        indxpT.SetValue(INDXPB + k2 + ii - 1, static_cast<int32_t>(pj));
                        break;
                    }
                    pj = nj;
                } else {
                    k += 1;
                    tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));
                    tf_set(t, WB + k, tf_get(t, ZB + pj));
                    indxpT.SetValue(INDXPB + k, static_cast<int32_t>(pj));
                    pj = nj;
                }
            }
        }
    }

    k += 1;
    tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));
    tf_set(t, WB + k, tf_get(t, ZB + pj));
    indxpT.SetValue(INDXPB + k, static_cast<int32_t>(pj));


    int64_t ctot[5] = {0, 0, 0, 0, 0};
    for (int64_t jj = 1; jj <= n; ++jj) {
        const int32_t ct = ctotT.GetValue(CTOTB + jj);
        ctot[ct] += 1;
    }
    int64_t psm[5] = {0, 0, 0, 0, 0};
    psm[1] = 1;
    psm[2] = 1 + ctot[1];
    psm[3] = psm[2] + ctot[2];
    psm[4] = psm[3] + ctot[3];
    k = n - ctot[4];

    for (int64_t jj = 1; jj <= n; ++jj) {
        const int64_t js = indxpT.GetValue(INDXPB + jj);
        const int32_t ct = ctotT.GetValue(CTOTB + js);
        indxT.SetValue(INDXB + psm[ct], static_cast<int32_t>(js));
        indxcT.SetValue(INDXCB + psm[ct], static_cast<int32_t>(jj));
        psm[ct] += 1;
    }


    {
        int64_t ii = 1;
        int64_t iq1 = 1;
        int64_t iq2 = 1 + (ctot[1] + ctot[2]) * n1;
        for (int64_t jj = 1; jj <= ctot[1]; ++jj) {
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n1; ++r)
                tf_set(t, Q2B + iq1 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq1 += n1;
        }
        for (int64_t jj = 1; jj <= ctot[2]; ++jj) {
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n1; ++r)
                tf_set(t, Q2B + iq1 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            for (int64_t r = 1; r <= n2; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (n1 + r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq1 += n1; iq2 += n2;
        }
        for (int64_t jj = 1; jj <= ctot[3]; ++jj) {
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n2; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (n1 + r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq2 += n2;
        }
        iq1 = iq2;
        for (int64_t jj = 1; jj <= ctot[4]; ++jj) {
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            iq2 += n;
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1;
        }

        if (k < n) {
            for (int64_t c = 1; c <= ctot[4]; ++c)
                for (int64_t r = 1; r <= n; ++r)
                    tf_set(t, Qb + (r - 1) * n + (k + c), tf_get(t, Q2B + iq1 + (c - 1) * n + (r - 1)));
            for (int64_t tt2 = k + 1; tt2 <= n; ++tt2)
                tf_set(t, DB + tt2, tf_get(t, ZB + tt2));
        }
    }

    for (int64_t jj = 1; jj <= 4; ++jj)
        ctotT.SetValue(CTOTB + jj, static_cast<int32_t>(ctot[jj]));

    kOut = k;
}


















__aicore__ inline void M1DDlaed1(int64_t n, int64_t cutpnt, const TfCtx& t,
                                LocalTensor<float>* gtile, LocalTensor<float>* gacc,
                                int64_t rootN,
                                 int64_t DB, int64_t Qb,
                                 LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 TwoFloat& rho, int64_t ZB,
                                 int64_t DLAMBDAB, int64_t WB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t SB, int64_t EPS_SCALE_I32, LocalTensor<float>* gsec) {

    for (int64_t i = 1; i <= cutpnt; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (cutpnt - 1) * n + i));
    const int64_t zpp1 = cutpnt + 1;
    for (int64_t i = zpp1; i <= n; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (zpp1 - 1) * n + i));


    int64_t k = 0;
    M1DDlaed2(n, cutpnt, t, DB, Qb, indxqT, INDXQB, rho, ZB, EPS_SCALE_I32,
              DLAMBDAB, WB, Q2B, indxT, INDXB, indxcT, INDXCB, indxpT, INDXPB,
              ctotT, CTOTB, k);

    if (k != 0) {

        M1DDlaed3(k, n, cutpnt, t, gtile, gacc, rootN, DB, Qb, rho, DLAMBDAB, Q2B,
                  indxcT, INDXCB, ctotT, CTOTB, WB, SB, gsec);
        const int64_t n1 = k, n2 = n - k;

        Dlamrg(n1, n2, t, (DB + 1) * 2, 2, 1, -1, indxqT, INDXQB + 1);
    } else {

        for (int64_t i = 1; i <= n; ++i)
            indxqT.SetValue(INDXQB + i, static_cast<int32_t>(i));
    }
}
























__aicore__ inline void M1DDsteqr(const TfCtx& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ);


constexpr int64_t kSmlsiz = 25;


__aicore__ inline void M1DDlaed0(const TfCtx& t,
                                LocalTensor<float>* gtile, LocalTensor<float>* gacc,
                                int64_t rootN, int64_t n,
                                 int64_t DB, int64_t EB,
                                 int64_t ZB,
                                 int64_t QLB,
                                 int64_t TMPB,
                                 int64_t DLAMBDAB, int64_t WB,
                                 int64_t Z1B,
                                 int64_t SBB,
                                 LocalTensor<int32_t>& iworkT, int64_t IWORKB,
                                 LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB2,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t CB, int64_t SBt, LocalTensor<float>* gsec) {

    iworkT.SetValue(IWORKB + 1, static_cast<int32_t>(n));
    int64_t subpbs = 1;
    while (iworkT.GetValue(IWORKB + subpbs) > kSmlsiz) {
        for (int64_t j = subpbs; j >= 1; --j) {
            iworkT.SetValue(IWORKB + 2 * j, static_cast<int32_t>((iworkT.GetValue(IWORKB + j) + 1) / 2));
            iworkT.SetValue(IWORKB + 2 * j - 1, static_cast<int32_t>(iworkT.GetValue(IWORKB + j) / 2));
        }
        subpbs *= 2;
    }
    for (int64_t j = 2; j <= subpbs; ++j)
        iworkT.SetValue(IWORKB + j, iworkT.GetValue(IWORKB + j) + iworkT.GetValue(IWORKB + j - 1));
    const int64_t spm1 = subpbs - 1;


    for (int64_t i = 1; i <= spm1; ++i) {
        const int64_t submat = iworkT.GetValue(IWORKB + i) + 1;
        const int64_t smm1 = submat - 1;
        const TwoFloat ae = tf_abs2(tf_get(t, EB + smm1));
        tf_set(t, DB + smm1, tf_sub(tf_get(t, DB + smm1), ae));
        tf_set(t, DB + submat, tf_sub(tf_get(t, DB + submat), ae));
    }


    for (int64_t i = 0; i <= spm1; ++i) {
        int64_t submat, matsiz;
        if (i == 0) { submat = 1; matsiz = iworkT.GetValue(IWORKB + 1); }
        else {
            submat = iworkT.GetValue(IWORKB + i) + 1;
            matsiz = iworkT.GetValue(IWORKB + i + 1) - iworkT.GetValue(IWORKB + i);
        }

        TfCtx sl = t;
        int64_t sD = DB + submat - 1, sE = EB + submat - 1, sZ = TMPB;
        const bool leafUb = (gtile != nullptr && t.gm != nullptr &&
                             matsiz * matsiz + 6 * (matsiz + 8) <= 30000);
        int64_t lC = CB, lS = SBt;
        if (leafUb) {
            const int64_t lDB = 0, lEB = matsiz + 2;
            lC = 2 * matsiz + 4; lS = 3 * matsiz + 6; sZ = 4 * matsiz + 8;
            sl = TfCtx{gtile, nullptr};
            for (int64_t j = 1; j <= matsiz; ++j) tf_set(sl, lDB + j, tf_get(t, sD + j));
            for (int64_t j = 1; j < matsiz; ++j) tf_set(sl, lEB + j, tf_get(t, sE + j));
            sD = lDB; sE = lEB;
        }
        M1DDsteqr(sl, sZ, sD, sE, lC, lS, matsiz, matsiz);

        {
            LocalTensor<int32_t> ord = indxT;
            for (int64_t k2 = 1; k2 <= matsiz; ++k2) ord.SetValue(INDXB2 + k2, (int32_t)k2);
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b < matsiz; ++b) {
                    const float d1 = tf_get(sl, sD + b).hi;
                    const float d2 = tf_get(sl, sD + b + 1).hi;
                    if (d2 < d1) {
                        {
                            const TwoFloat da = tf_get(sl, sD + b);
                            tf_set(sl, sD + b, tf_get(sl, sD + b + 1));
                            tf_set(sl, sD + b + 1, da);
                        }
                        {
                            const int32_t oa2 = ord.GetValue(INDXB2 + b);
                            ord.SetValue(INDXB2 + b, ord.GetValue(INDXB2 + b + 1));
                            ord.SetValue(INDXB2 + b + 1, oa2);
                        }
                    }
                }




            for (int64_t b = 1; b <= matsiz; ++b) {
                const int32_t src = ord.GetValue(INDXB2 + b);
                for (int64_t a = 1; a <= matsiz; ++a)
                    tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                           tf_get(sl, sZ + (a - 1) * matsiz + (src - 1)));
            }
            if (leafUb) {
                for (int64_t j = 1; j <= matsiz; ++j) tf_set(t, DB + submat - 1 + j, tf_get(sl, sD + j));
                for (int64_t j = 1; j < matsiz; ++j) tf_set(t, EB + submat - 1 + j, tf_get(sl, sE + j));
            }

            const int64_t iend = iworkT.GetValue(IWORKB + i + 1);
            for (int64_t j = submat; j <= iend; ++j)
                indxqT.SetValue(INDXQB + j, (int32_t)(j - submat + 1));
        }
    }


    int64_t curlvl = 1;
    while (subpbs > 1) {
        const int64_t spm2 = subpbs - 2;
        int64_t i = 0;
        int64_t curprb = 0;
        while (i <= spm2) {
            int64_t submat, matsiz, msd2;
            if (i == 0) { submat = 1; matsiz = iworkT.GetValue(IWORKB + 2); msd2 = iworkT.GetValue(IWORKB + 1); }
            else {
                submat = iworkT.GetValue(IWORKB + i) + 1;
                matsiz = iworkT.GetValue(IWORKB + i + 2) - iworkT.GetValue(IWORKB + i);
                msd2 = matsiz / 2;
                curprb += 1;
            }
            TwoFloat rho = tf_get(t, EB + submat + msd2 - 1);

            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b <= matsiz; ++b)
                    tf_set(t, QLB + (a - 1) * matsiz + b,
                           tf_get(t, ZB + (submat + a - 2) * n + (submat + b - 2)));
            M1DDlaed1(matsiz, msd2, t, gtile, gacc, rootN, DB + submat - 1, QLB,
                      indxqT, INDXQB + submat - 1, rho, Z1B, DLAMBDAB, WB, TMPB,
                      indxT, INDXB2, indxcT, INDXCB, indxpT, INDXPB, ctotT, CTOTB,
                      SBB, 0, gsec);

            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b <= matsiz; ++b)
                    tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                           tf_get(t, QLB + (a - 1) * matsiz + b));

            iworkT.SetValue(IWORKB + i / 2 + 1, iworkT.GetValue(IWORKB + i + 2));
            i += 2;
        }
        subpbs /= 2;
        curlvl += 1;
    }



    {

        for (int64_t k2 = 1; k2 <= n; ++k2) {
            const int64_t j = indxqT.GetValue(INDXQB + k2);
            tf_set(t, TMPB + k2, tf_get(t, DB + j));
        }
        for (int64_t k2 = 1; k2 <= n; ++k2)
            tf_set(t, DB + k2, tf_get(t, TMPB + k2));
        for (int64_t col = 1; col <= n; ++col) {
            const int64_t j = indxqT.GetValue(INDXQB + col);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, TMPB + (col - 1) * n + (r - 1), tf_get(t, ZB + (r - 1) * n + (j - 1)));
        }
        for (int64_t col = 1; col <= n; ++col)
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, ZB + (r - 1) * n + (col - 1), tf_get(t, TMPB + (col - 1) * n + (r - 1)));

        for (int64_t k2 = 1; k2 <= n; ++k2) indxqT.SetValue(INDXQB + k2, (int32_t)k2);
    }
}













__aicore__ inline void EighParSync() {  }

__aicore__ inline void M1DTridiag(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                  int64_t TB, int64_t VB, int64_t n,
                                  int64_t SC1 = -1, int64_t SC2 = -1) {


    TwoFloat vSa[26];
    TwoFloat updSa[26];
    const bool vUB = (SC1 >= 0);
#define M1V(i)     (vUB ? tf_get(t, SC1 + (i)) : vSa[(i)])
#define M1V_SET(i, x) do { if (vUB) tf_set(t, SC1 + (i), (x)); else vSa[(i)] = (x); } while (0)
#define M1U(i)     (vUB ? tf_get(t, SC2 + (i)) : updSa[(i)])
#define M1U_SET(i, x) do { if (vUB) tf_set(t, SC2 + (i), (x)); else updSa[(i)] = (x); } while (0)
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        TwoFloat sacc = tf_mk(0.0f);
        for (int64_t i = beg; i < n; ++i) {
            TwoFloat v = tf_get(t, AB + i * n + k);
            sacc = tf_add(sacc, tf_mul(v, v));
        }

        TwoFloat tsacc = tf_mk(0.0f);
        for (int64_t i = beg + 1; i < n; ++i) {
            TwoFloat tv = tf_get(t, AB + i * n + k);
            tsacc = tf_add(tsacc, tf_mul(tv, tv));
        }
        TwoFloat nrm = tf_sqrt(sacc);
        if (tf_sqrt(tsacc).hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, tf_get(t, AB + beg * n + k));
            continue;
        }
        if (nrm.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        TwoFloat first = tf_get(t, AB + beg * n + k);
        const float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
        TwoFloat alpha = tf_mul_f(nrm, -sgn);
        tf_set(t, AB + beg * n + k, tf_sub(first, alpha));
        TwoFloat lead = tf_get(t, AB + beg * n + k);
        if (lead.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        TwoFloat s2 = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            M1V_SET(i, tf_div(tf_get(t, AB + (beg + i) * n + k), lead));
            s2 = tf_add(s2, tf_mul(M1V(i), M1V(i)));
        }
        TwoFloat beta = tf_div(tf_mk(2.0f), s2);
        tf_set(t, TB + k, beta); tf_set(t, EB + k + 1, alpha);
        for (int64_t i = 0; i < act; ++i) tf_set(t, VB + k * n + (beg + i), M1V(i));
        for (int64_t i = 0; i < act; ++i) {
            TwoFloat acc = tf_mk(0.0f);
            for (int64_t j = 0; j < act; ++j)
                acc = tf_add(acc, tf_mul(tf_get(t, AB + (beg + i) * n + (beg + j)), M1V(j)));
            M1U_SET(i, tf_mul(acc, beta));
        }
        TwoFloat proj = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) proj = tf_add(proj, tf_mul(M1V(i), M1U(i)));
        TwoFloat corr = tf_mul(tf_mul_f(beta, -0.5f), proj);
        for (int64_t i = 0; i < act; ++i) M1U_SET(i, tf_add(M1U(i), tf_mul(M1V(i), corr)));
        for (int64_t i = 0; i < act; ++i) {
            for (int64_t j = 0; j < act; ++j) {
                TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                TwoFloat d1  = tf_mul(M1U(i), M1V(j));
                TwoFloat d2  = tf_mul(M1V(i), M1U(j));
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_add(d1, d2)));
            }
        }
        tf_set(t, AB + beg * n + k, alpha);
    }
    if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));
    for (int64_t i = 0; i < n; ++i) tf_set(t, DB + (i + 1), tf_get(t, AB + i * n + i));
#undef M1V
#undef M1V_SET
#undef M1U
#undef M1U_SET
}










// [W438-2c / W440] UB f32 tridiagonalisation for n<=50 (the twin of M1DTridiag).
//   Every step of the scalar path already folds A back to f32 (tf_set keeps hi only),
//   so turning the two O(n^3) sweeps into 64-lane vector ops loses no matrix precision:
//     w = A.v          -> one Axpy per row
//     A -= u v^T+vu^T  -> two Axpy per row
//   The O(n^2) norm/normalise/projection work stays scalar double-float (~4n^2 total,
//   not worth degrading).
// [W438-2c] This is the UB twin of M1DTridiagBulkF32 (used at n>=128, 12/12 on the
//   platform): no DMA, A is de-interleaved once into hi/lo f32 PLANES, the Householder
//   update runs on vector lanes, and the lo plane accumulates each update's rounding
//   residual exactly like BulkF32, so eigenvalues keep the n>=128 accuracy class.
//   De-interleaving is mandatory: tf_get/tf_set index TwoFloat units (hi at 2*idx,
//   lo at 2*idx+1), so one row of A is stride-2 in physical floats and cannot be Axpy'd.
// [W440 audit F1] The W438 draft put the planes in ZB's physical area and indexed rows
//   by r*n. For n=26..50 n is not a multiple of 8 => every VEC operand is 32 B
//   misaligned on the device (errcode 0x800). W440 uses a padded row stride
//   kcS = ceil8(n) and carves both planes from tQb (capacity 2n*kcS+kcS, see
//   qbFloats in Process); ZB is not touched.
// [W440 audit F2] Added S_V / V_S: scalar plane fill -> vector read and
//   vector write -> scalar read both need the barrier.
constexpr bool kUbVecTridiag = true;   // [W438-2c] small-n tridiag goes UB f32 vector
constexpr bool kUbVecBack     = true;   // [W438-2b] n=17..50 back-transform goes vector

__aicore__ inline void M1DTriagUbF32(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                     int64_t TB, int64_t VB, int64_t n, int64_t kcS,
                                     LocalTensor<float>& plane, LocalTensor<float>& vec) {
    const event_t evV = EVENT_ID6;
    LocalTensor<float> Ahi = plane;
    LocalTensor<float> Alo = plane[n * kcS];
    LocalTensor<float> v   = vec;
    LocalTensor<float> u   = vec[kcS];
    LocalTensor<float> acc = vec[2 * kcS];
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            const TwoFloat x = tf_get(t, AB + i * n + j);
            Ahi.SetValue(i * kcS + j, x.hi);
            Alo.SetValue(i * kcS + j, x.lo);
        }
    SetFlag<HardEvent::S_V>(evV); WaitFlag<HardEvent::S_V>(evV);
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        volatile float sum = 0.0f, correction = 0.0f;
        for (int64_t i = beg; i < n; ++i) {
            const float x = Ahi.GetValue(i * kcS + k) + Alo.GetValue(i * kcS + k);
            acc.SetValue(i, x);
            const float y = x * x - correction;
            const float next = sum + y;
            correction = (next - sum) - y; sum = next;
        }
        volatile float tsum = 0.0f, tcorr = 0.0f;
        for (int64_t i = beg + 1; i < n; ++i) {
            const float xx = acc.GetValue(i);
            const float yy = xx * xx - tcorr;
            const float nn = tsum + yy;
            tcorr = (nn - tsum) - yy; tsum = nn;
        }
        const float tailNorm = SqrtScalar(tsum - tcorr);
        const float norm = SqrtScalar(sum - correction);
        const float first = acc.GetValue(beg);
        if (tailNorm == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, tf_mk(first));
            continue;
        }
        if (norm == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        const float alpha = first >= 0.0f ? -norm : norm;
        const float lead = first - alpha;
        sum = 0.0f; correction = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float x = i < beg ? 0.0f : (i == beg ? 1.0f : acc.GetValue(i) / lead);
            v.SetValue(i, x);
            u.SetValue(i, 0.0f);
            acc.SetValue(i, 0.0f);
            if (i >= beg) {
                tf_set(t, VB + k * n + i, tf_mk(x));
                const float y = x * x - correction;
                const float next = sum + y;
                correction = (next - sum) - y; sum = next;
            }
        }
        const float beta = 2.0f / (sum - correction);
        tf_set(t, TB + k, tf_mk(beta));
        tf_set(t, EB + k + 1, tf_mk(alpha));
        // w = A.v, one full-width Axpy per row (v is zero below beg, so the leading
        // block of the row is untouched).
        SetFlag<HardEvent::S_V>(evV); WaitFlag<HardEvent::S_V>(evV);
        for (int64_t r = beg; r < n; ++r) {
            AscendC::Axpy(acc, Ahi[r * kcS], v.GetValue(r), (uint32_t)n);
            AscendC::Axpy(acc, Alo[r * kcS], v.GetValue(r), (uint32_t)n);
        }
        SetFlag<HardEvent::V_S>(evV); WaitFlag<HardEvent::V_S>(evV);
        sum = 0.0f; correction = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float x = i < beg ? 0.0f : beta * acc.GetValue(i);
            u.SetValue(i, x);
            if (i >= beg) {
                const float y = v.GetValue(i) * x - correction;
                const float next = sum + y;
                correction = (next - sum) - y; sum = next;
            }
        }
        const float corr = -0.5f * beta * (sum - correction);
        SetFlag<HardEvent::S_V>(evV); WaitFlag<HardEvent::S_V>(evV);
        AscendC::Axpy(u, v, corr, (uint32_t)n);
        SetFlag<HardEvent::V_S>(evV); WaitFlag<HardEvent::V_S>(evV);
        for (int64_t r = beg; r < n; ++r) {
            LocalTensor<float> row = Ahi[r * kcS];
            LocalTensor<float> rowLo = Alo[r * kcS];
            AscendC::Muls(acc, row, 1.0f, (uint32_t)n);
            AscendC::Axpy(row, v, -u.GetValue(r), (uint32_t)n);
            AscendC::Axpy(row, u, -v.GetValue(r), (uint32_t)n);
            AscendC::Axpy(acc, row, -1.0f, (uint32_t)n);
            AscendC::Axpy(acc, v, -u.GetValue(r), (uint32_t)n);
            AscendC::Axpy(acc, u, -v.GetValue(r), (uint32_t)n);
            AscendC::Axpy(rowLo, acc, 1.0f, (uint32_t)n);
        }
        SetFlag<HardEvent::V_S>(evV); WaitFlag<HardEvent::V_S>(evV);
    }
    if (n >= 2)
        tf_set(t, EB + (n - 1), tf_mk(Ahi.GetValue((n - 1) * kcS + (n - 2))
                                    + Alo.GetValue((n - 1) * kcS + (n - 2))));
    for (int64_t i = 0; i < n; ++i)
        tf_set(t, DB + (i + 1), tf_mk(Ahi.GetValue(i * kcS + i) + Alo.GetValue(i * kcS + i)));
}

__aicore__ inline void M1DTridiagQ(const TfCtx& t, int64_t AB, int64_t AEB, int64_t DB,
                                   int64_t EB, int64_t TB, int64_t VB, int64_t n,
                                   int64_t SC1, int64_t SC1L,
                                   int64_t SC2, int64_t SC2L) {
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        Df sacc = df_mk(0.0f);
        for (int64_t i = beg; i < n; ++i) {
            Df v = df_get(t, AB, AEB, i * n + k);
            sacc = df_add(sacc, df_mul(v, v));
        }

        Df tsacc = df_mk(0.0f);
        for (int64_t i = beg + 1; i < n; ++i) {
            Df tv = df_get(t, AB, AEB, i * n + k);
            tsacc = df_add(tsacc, df_mul(tv, tv));
        }
        Df nrm = df_sqrt(sacc);
        if (df_sqrt(tsacc).h.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, df_get(t, AB, AEB, beg * n + k).h);
            continue;
        }
        if (nrm.h.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        Df first = df_get(t, AB, AEB, beg * n + k);
        const float sgn = (first.h.hi >= 0.0f) ? 1.0f : -1.0f;
        Df alpha = df_mul_f(nrm, -sgn);
        Df lead = df_sub(first, alpha);
        df_set(t, AB, AEB, beg * n + k, lead);
        if (lead.h.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        Df s2 = df_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            Df vv = df_div(df_get(t, AB, AEB, (beg + i) * n + k), lead);
            df_set(t, SC1, SC1L, i, vv);
            s2 = df_add(s2, df_mul(vv, vv));
        }
        Df beta = df_div(df_mk(2.0f), s2);
        tf_set(t, TB + k, beta.h);
        tf_set(t, EB + k + 1, alpha.h);
        for (int64_t i = 0; i < act; ++i)
            tf_set(t, VB + k * n + (beg + i), df_get(t, SC1, SC1L, i).h);
        for (int64_t i = 0; i < act; ++i) {
            Df acc = df_mk(0.0f);
            for (int64_t j = 0; j < act; ++j)
                acc = df_add(acc, df_mul(df_get(t, AB, AEB, (beg + i) * n + (beg + j)),
                                        df_get(t, SC1, SC1L, j)));
            df_set(t, SC2, SC2L, i, df_mul(acc, beta));
        }
        Df proj = df_mk(0.0f);
        for (int64_t i = 0; i < act; ++i)
            proj = df_add(proj, df_mul(df_get(t, SC1, SC1L, i), df_get(t, SC2, SC2L, i)));
        Df corr = df_mul(df_mul_f(beta, -0.5f), proj);
        for (int64_t i = 0; i < act; ++i)
            df_set(t, SC2, SC2L, i,
                   df_add(df_get(t, SC2, SC2L, i), df_mul(df_get(t, SC1, SC1L, i), corr)));
        for (int64_t i = 0; i < act; ++i) {
            for (int64_t j = 0; j < act; ++j) {
                Df cur = df_get(t, AB, AEB, (beg + i) * n + (beg + j));
                Df d1 = df_mul(df_get(t, SC2, SC2L, i), df_get(t, SC1, SC1L, j));
                Df d2 = df_mul(df_get(t, SC1, SC1L, i), df_get(t, SC2, SC2L, j));
                df_set(t, AB, AEB, (beg + i) * n + (beg + j), df_sub(cur, df_add(d1, d2)));
            }
        }
        df_set(t, AB, AEB, beg * n + k, alpha);
    }
    if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));
    for (int64_t i = 0; i < n; ++i)
        tf_set(t, DB + (i + 1), df_get(t, AB, AEB, i * n + i).h);
}


__aicore__ inline void QvAdd(LocalTensor<float>& m, int64_t o, int64_t a, int64_t b, int64_t s) {
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(m[s+0], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+64], m[a+0], m[b+0], 64);
    AscendC::Add(m[s+128], m[a+64], m[b+64], 64);
    AscendC::Add(m[s+192], m[a+128], m[b+128], 64);
    AscendC::Add(m[s+256], m[a+192], m[b+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+320], m[s+64], m[a+0], 64);
    AscendC::Sub(m[s+384], m[s+128], m[a+64], 64);
    AscendC::Sub(m[s+448], m[s+192], m[a+128], 64);
    AscendC::Sub(m[s+512], m[s+256], m[a+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+576], m[s+64], m[s+320], 64);
    AscendC::Sub(m[s+640], m[b+0], m[s+320], 64);
    AscendC::Sub(m[s+704], m[s+128], m[s+384], 64);
    AscendC::Sub(m[s+768], m[b+64], m[s+384], 64);
    AscendC::Sub(m[s+832], m[s+192], m[s+448], 64);
    AscendC::Sub(m[s+896], m[b+128], m[s+448], 64);
    AscendC::Sub(m[s+960], m[s+256], m[s+512], 64);
    AscendC::Sub(m[s+1024], m[b+192], m[s+512], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+512], m[a+0], m[s+576], 64);
    AscendC::Sub(m[s+448], m[a+64], m[s+704], 64);
    AscendC::Sub(m[s+384], m[a+128], m[s+832], 64);
    AscendC::Sub(m[s+320], m[a+192], m[s+960], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+960], m[s+512], m[s+640], 64);
    AscendC::Add(m[s+832], m[s+448], m[s+768], 64);
    AscendC::Add(m[s+704], m[s+384], m[s+896], 64);
    AscendC::Add(m[s+576], m[s+320], m[s+1024], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1024], m[s+128], m[s+832], 64);
    AscendC::Add(m[s+320], m[s+704], m[s+256], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+256], m[s+1024], m[s+128], 64);
    AscendC::Add(m[s+704], m[s+960], m[s+1024], 64);
    AscendC::Add(m[s+896], m[s+192], m[s+320], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+384], m[s+1024], m[s+256], 64);
    AscendC::Sub(m[s+768], m[s+832], m[s+256], 64);
    AscendC::Sub(m[s+448], m[s+704], m[s+960], 64);
    AscendC::Add(m[s+640], m[s+64], m[s+704], 64);
    AscendC::Sub(m[s+512], m[s+896], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+192], m[s+128], m[s+384], 64);
    AscendC::Sub(m[s+256], m[s+704], m[s+448], 64);
    AscendC::Sub(m[s+832], m[s+1024], m[s+448], 64);
    AscendC::Sub(m[s+1088], m[s+640], m[s+64], 64);
    AscendC::Sub(m[s+1152], m[s+320], m[s+512], 64);
    AscendC::Muls(m[s+1216], m[s+640], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+512], m[s+192], m[s+768], 64);
    AscendC::Sub(m[s+320], m[s+960], m[s+256], 64);
    AscendC::Sub(m[s+448], m[s+640], m[s+1088], 64);
    AscendC::Sub(m[s+1024], m[s+704], m[s+1088], 64);
    AscendC::Add(m[s+384], m[s+1152], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+576], m[s+320], m[s+832], 64);
    AscendC::Sub(m[s+1152], m[s+64], m[s+448], 64);
    AscendC::Add(m[s+1088], m[s+896], m[s+384], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+448], m[s+1152], m[s+1024], 64);
    AscendC::Sub(m[s+64], m[s+1088], m[s+896], 64);
    AscendC::Add(m[s+832], m[s+576], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+896], m[s+384], m[s+64], 64);
    AscendC::Sub(m[s+1024], m[s+832], m[s+576], 64);
    AscendC::Muls(m[s+1152], m[s+448], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+64], m[s+832], m[s+1024], 64);
    AscendC::Sub(m[s+384], m[s+1088], m[s+1024], 64);
    AscendC::Add(m[s+320], m[s+512], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1024], m[s+576], m[s+64], 64);
    AscendC::Sub(m[s+1088], m[s+320], m[s+512], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+64], m[s+1024], m[s+384], 64);
    AscendC::Sub(m[s+576], m[s+320], m[s+1088], 64);
    AscendC::Sub(m[s+704], m[s+896], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+512], m[s+576], 64);
    AscendC::Add(m[s+896], m[s+64], m[s+320], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+320], m[s+1088], m[s+704], 64);
    AscendC::Add(m[s+64], m[s+832], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+64], m[s+832], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+832], m[s+896], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+832], m[s+320], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+320], m[s+64], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+832], m[s+320], m[s+64], 64);
    AscendC::Add(m[s+896], m[s+640], m[s+320], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+64], m[s+704], m[s+832], 64);
    AscendC::Sub(m[s+1088], m[s+896], m[s+640], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+832], m[s+896], m[s+1088], 64);
    AscendC::Sub(m[s+704], m[s+320], m[s+1088], 64);
    AscendC::Add(m[s+576], m[s+448], m[s+64], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+640], m[s+832], 64);
    AscendC::Sub(m[s+512], m[s+576], m[s+448], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+832], m[s+1088], m[s+704], 64);
    AscendC::Sub(m[s+640], m[s+576], m[s+512], 64);
    AscendC::Sub(m[s+384], m[s+64], m[s+512], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+512], m[s+448], m[s+640], 64);
    AscendC::Add(m[s+704], m[s+832], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+576], m[s+512], m[s+384], 64);
    AscendC::Add(m[s+832], m[s+896], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+384], m[s+832], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+896], m[s+704], m[s+384], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+384], m[s+896], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+576], m[s+832], m[s+384], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+896], m[s+576], m[s+832], 64);
    AscendC::Add(m[s+704], m[s+576], m[s+1216], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+832], m[s+384], m[s+896], 64);
    AscendC::Sub(m[s+512], m[s+704], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+896], m[s+704], m[s+512], 64);
    AscendC::Sub(m[s+384], m[s+1216], m[s+512], 64);
    AscendC::Add(m[s+640], m[s+832], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+512], m[s+576], m[s+896], 64);
    AscendC::Sub(m[s+1216], m[s+640], m[s+832], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+896], m[s+512], m[s+384], 64);
    AscendC::Sub(m[s+448], m[s+640], m[s+1216], 64);
    AscendC::Sub(m[s+1088], m[s+1152], m[s+1216], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1216], m[s+832], m[s+448], 64);
    AscendC::Add(m[s+1152], m[s+896], m[s+640], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+640], m[s+1216], m[s+1088], 64);
    AscendC::Add(m[s+896], m[s+704], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+896], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+1152], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1088], m[s+704], m[s+640], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+640], m[s+896], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+640], m[s+896], 64);
    AscendC::Muls(m[s+1152], m[s+640], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+640], m[s+1088], m[s+704], 64);
    AscendC::Add(m[s+896], m[s+320], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+704], m[s+640], -1.0f, 64);
    AscendC::Sub(m[s+1088], m[s+896], m[s+320], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+0], m[s+896], m[s+1088], 64);
    AscendC::Sub(m[s+640], m[s+1152], m[s+1088], 64);
    AscendC::Add(m[s+1216], m[s+64], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+320], m[s+0], 64);
    AscendC::Sub(m[s+1152], m[s+1216], m[s+64], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+0], m[s+1088], m[s+640], 64);
    AscendC::Sub(m[s+320], m[s+1216], m[s+1152], 64);
    AscendC::Sub(m[s+448], m[s+704], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+64], m[s+320], 64);
    AscendC::Add(m[s+704], m[s+0], m[s+1216], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1216], m[s+1152], m[s+448], 64);
    AscendC::Add(m[s+0], m[s+896], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+448], m[s+0], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+896], m[s+704], m[s+448], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+448], m[s+896], m[s+1216], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1216], m[s+0], m[s+448], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+896], m[s+1216], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+0], m[s+448], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[o+0], m[s+576], 1.0f, 64);
    AscendC::Muls(m[o+64], m[s+832], 1.0f, 64);
    AscendC::Muls(m[o+128], m[s+1216], 1.0f, 64);
    AscendC::Muls(m[o+192], m[s+0], 1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
}


__aicore__ inline void QvSub(LocalTensor<float>& m, int64_t o, int64_t a, int64_t b, int64_t s) {
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(m[s+0], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+64], m[b+0], -1.0f, 64);
    AscendC::Muls(m[s+128], m[b+64], -1.0f, 64);
    AscendC::Muls(m[s+192], m[b+128], -1.0f, 64);
    AscendC::Muls(m[s+256], m[b+192], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+320], m[a+0], m[s+64], 64);
    AscendC::Add(m[s+384], m[a+64], m[s+128], 64);
    AscendC::Add(m[s+448], m[a+128], m[s+192], 64);
    AscendC::Add(m[s+512], m[a+192], m[s+256], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+576], m[s+320], m[a+0], 64);
    AscendC::Sub(m[s+640], m[s+384], m[a+64], 64);
    AscendC::Sub(m[s+704], m[s+448], m[a+128], 64);
    AscendC::Sub(m[s+768], m[s+512], m[a+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+832], m[s+320], m[s+576], 64);
    AscendC::Sub(m[s+896], m[s+64], m[s+576], 64);
    AscendC::Sub(m[s+960], m[s+384], m[s+640], 64);
    AscendC::Sub(m[s+1024], m[s+128], m[s+640], 64);
    AscendC::Sub(m[s+1088], m[s+448], m[s+704], 64);
    AscendC::Sub(m[s+1152], m[s+192], m[s+704], 64);
    AscendC::Sub(m[s+1216], m[s+512], m[s+768], 64);
    AscendC::Sub(m[s+1280], m[s+256], m[s+768], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+768], m[a+0], m[s+832], 64);
    AscendC::Sub(m[s+256], m[a+64], m[s+960], 64);
    AscendC::Sub(m[s+704], m[a+128], m[s+1088], 64);
    AscendC::Sub(m[s+192], m[a+192], m[s+1216], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1216], m[s+768], m[s+896], 64);
    AscendC::Add(m[s+1088], m[s+256], m[s+1024], 64);
    AscendC::Add(m[s+960], m[s+704], m[s+1152], 64);
    AscendC::Add(m[s+832], m[s+192], m[s+1280], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1280], m[s+384], m[s+1088], 64);
    AscendC::Add(m[s+192], m[s+960], m[s+512], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+512], m[s+1280], m[s+384], 64);
    AscendC::Add(m[s+960], m[s+1216], m[s+1280], 64);
    AscendC::Add(m[s+1152], m[s+448], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+1280], m[s+512], 64);
    AscendC::Sub(m[s+1024], m[s+1088], m[s+512], 64);
    AscendC::Sub(m[s+256], m[s+960], m[s+1216], 64);
    AscendC::Add(m[s+896], m[s+320], m[s+960], 64);
    AscendC::Sub(m[s+768], m[s+1152], m[s+448], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+448], m[s+384], m[s+704], 64);
    AscendC::Sub(m[s+512], m[s+960], m[s+256], 64);
    AscendC::Sub(m[s+1088], m[s+1280], m[s+256], 64);
    AscendC::Sub(m[s+640], m[s+896], m[s+320], 64);
    AscendC::Sub(m[s+128], m[s+192], m[s+768], 64);
    AscendC::Muls(m[s+576], m[s+896], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+768], m[s+448], m[s+1024], 64);
    AscendC::Sub(m[s+192], m[s+1216], m[s+512], 64);
    AscendC::Sub(m[s+256], m[s+896], m[s+640], 64);
    AscendC::Sub(m[s+1280], m[s+960], m[s+640], 64);
    AscendC::Add(m[s+704], m[s+128], m[s+832], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+832], m[s+192], m[s+1088], 64);
    AscendC::Sub(m[s+128], m[s+320], m[s+256], 64);
    AscendC::Add(m[s+640], m[s+1152], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+256], m[s+128], m[s+1280], 64);
    AscendC::Sub(m[s+320], m[s+640], m[s+1152], 64);
    AscendC::Add(m[s+1088], m[s+832], m[s+640], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+704], m[s+320], 64);
    AscendC::Sub(m[s+1280], m[s+1088], m[s+832], 64);
    AscendC::Muls(m[s+128], m[s+256], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+320], m[s+1088], m[s+1280], 64);
    AscendC::Sub(m[s+704], m[s+640], m[s+1280], 64);
    AscendC::Add(m[s+192], m[s+768], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1280], m[s+832], m[s+320], 64);
    AscendC::Sub(m[s+640], m[s+192], m[s+768], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+320], m[s+1280], m[s+704], 64);
    AscendC::Sub(m[s+832], m[s+192], m[s+640], 64);
    AscendC::Sub(m[s+960], m[s+1152], m[s+640], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+640], m[s+768], m[s+832], 64);
    AscendC::Add(m[s+1152], m[s+320], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+192], m[s+640], m[s+960], 64);
    AscendC::Add(m[s+320], m[s+1088], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+960], m[s+320], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+1152], m[s+960], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+960], m[s+1088], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+192], m[s+320], m[s+960], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+192], m[s+320], 64);
    AscendC::Add(m[s+1152], m[s+896], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+320], m[s+960], m[s+1088], 64);
    AscendC::Sub(m[s+640], m[s+1152], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+1152], m[s+640], 64);
    AscendC::Sub(m[s+960], m[s+192], m[s+640], 64);
    AscendC::Add(m[s+832], m[s+256], m[s+320], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+640], m[s+896], m[s+1088], 64);
    AscendC::Sub(m[s+768], m[s+832], m[s+256], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1088], m[s+640], m[s+960], 64);
    AscendC::Sub(m[s+896], m[s+832], m[s+768], 64);
    AscendC::Sub(m[s+704], m[s+320], m[s+768], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+768], m[s+256], m[s+896], 64);
    AscendC::Add(m[s+960], m[s+1088], m[s+832], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+832], m[s+768], m[s+704], 64);
    AscendC::Add(m[s+1088], m[s+1152], m[s+960], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+1088], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+960], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+1152], m[s+832], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+832], m[s+1088], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+832], m[s+1088], 64);
    AscendC::Add(m[s+960], m[s+832], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+704], m[s+1152], 64);
    AscendC::Sub(m[s+768], m[s+960], m[s+832], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+960], m[s+768], 64);
    AscendC::Sub(m[s+704], m[s+576], m[s+768], 64);
    AscendC::Add(m[s+896], m[s+1088], m[s+128], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+768], m[s+832], m[s+1152], 64);
    AscendC::Sub(m[s+576], m[s+896], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1152], m[s+768], m[s+704], 64);
    AscendC::Sub(m[s+256], m[s+896], m[s+576], 64);
    AscendC::Sub(m[s+640], m[s+128], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+576], m[s+1088], m[s+256], 64);
    AscendC::Add(m[s+128], m[s+1152], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+896], m[s+576], m[s+640], 64);
    AscendC::Add(m[s+1152], m[s+960], m[s+128], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+640], m[s+1152], m[s+960], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+960], m[s+128], m[s+640], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+640], m[s+960], m[s+896], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+896], m[s+1152], m[s+640], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+960], m[s+896], m[s+1152], 64);
    AscendC::Muls(m[s+128], m[s+896], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+896], m[s+640], m[s+960], 64);
    AscendC::Add(m[s+1152], m[s+192], m[s+128], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+960], m[s+896], -1.0f, 64);
    AscendC::Sub(m[s+640], m[s+1152], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+0], m[s+1152], m[s+640], 64);
    AscendC::Sub(m[s+896], m[s+128], m[s+640], 64);
    AscendC::Add(m[s+576], m[s+320], m[s+960], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+640], m[s+192], m[s+0], 64);
    AscendC::Sub(m[s+128], m[s+576], m[s+320], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+0], m[s+640], m[s+896], 64);
    AscendC::Sub(m[s+192], m[s+576], m[s+128], 64);
    AscendC::Sub(m[s+256], m[s+960], m[s+128], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+128], m[s+320], m[s+192], 64);
    AscendC::Add(m[s+960], m[s+0], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+576], m[s+128], m[s+256], 64);
    AscendC::Add(m[s+0], m[s+1152], m[s+960], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+256], m[s+0], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+960], m[s+256], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+256], m[s+1152], m[s+576], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+576], m[s+0], m[s+256], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+576], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+0], m[s+256], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[o+0], m[s+832], 1.0f, 64);
    AscendC::Muls(m[o+64], m[s+1088], 1.0f, 64);
    AscendC::Muls(m[o+128], m[s+576], 1.0f, 64);
    AscendC::Muls(m[o+192], m[s+0], 1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
}


__aicore__ inline void QvMul(LocalTensor<float>& m, int64_t o, int64_t a, int64_t b, int64_t s) {
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(m[s+0], 0.0f, 64);
    AscendC::Duplicate(m[s+64], 4097.0f, 64);
    AscendC::Duplicate(m[s+128], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(m[s+192], m[a+0], m[b+0], 64);
    AscendC::Muls(m[s+256], m[a+0], 4097.0f, 64);
    AscendC::Muls(m[s+320], m[b+0], 4097.0f, 64);
    AscendC::Mul(m[s+384], m[a+0], m[b+64], 64);
    AscendC::Muls(m[s+448], m[b+64], 4097.0f, 64);
    AscendC::Mul(m[s+512], m[a+64], m[b+0], 64);
    AscendC::Muls(m[s+576], m[a+64], 4097.0f, 64);
    AscendC::Add(m[s+640], m[s+0], m[s+0], 64);
    AscendC::Mul(m[s+704], m[a+64], m[b+64], 64);
    AscendC::Mul(m[s+768], m[a+0], m[b+128], 64);
    AscendC::Muls(m[s+832], m[b+128], 4097.0f, 64);
    AscendC::Mul(m[s+896], m[a+0], m[b+192], 64);
    AscendC::Muls(m[s+960], m[b+192], 4097.0f, 64);
    AscendC::Mul(m[s+1024], m[a+64], m[b+128], 64);
    AscendC::Mul(m[s+1088], m[a+128], m[b+0], 64);
    AscendC::Muls(m[s+1152], m[a+128], 4097.0f, 64);
    AscendC::Mul(m[s+1216], m[a+128], m[b+64], 64);
    AscendC::Mul(m[s+1280], m[a+192], m[b+0], 64);
    AscendC::Muls(m[s+1344], m[a+192], 4097.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+64], m[s+256], m[a+0], 64);
    AscendC::Sub(m[s+1408], m[s+320], m[b+0], 64);
    AscendC::Sub(m[s+1472], m[s+448], m[b+64], 64);
    AscendC::Sub(m[s+1536], m[s+576], m[a+64], 64);
    AscendC::Add(m[s+1600], m[s+384], m[s+512], 64);
    AscendC::Sub(m[s+1664], m[s+640], m[s+0], 64);
    AscendC::Sub(m[s+1728], m[s+832], m[b+128], 64);
    AscendC::Sub(m[s+1792], m[s+960], m[b+192], 64);
    AscendC::Add(m[s+1856], m[s+896], m[s+1024], 64);
    AscendC::Sub(m[s+1920], m[s+1152], m[a+128], 64);
    AscendC::Sub(m[s+1984], m[s+1344], m[a+192], 64);
    AscendC::Add(m[s+2048], m[s+1216], m[s+1280], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2112], m[s+256], m[s+64], 64);
    AscendC::Sub(m[s+2176], m[s+320], m[s+1408], 64);
    AscendC::Sub(m[s+2240], m[s+448], m[s+1472], 64);
    AscendC::Sub(m[s+2304], m[s+576], m[s+1536], 64);
    AscendC::Sub(m[s+2368], m[s+1600], m[s+384], 64);
    AscendC::Sub(m[s+2432], m[s+640], m[s+1664], 64);
    AscendC::Sub(m[s+2496], m[s+0], m[s+1664], 64);
    AscendC::Sub(m[s+2560], m[s+832], m[s+1728], 64);
    AscendC::Sub(m[s+2624], m[s+960], m[s+1792], 64);
    AscendC::Sub(m[s+2688], m[s+1856], m[s+896], 64);
    AscendC::Sub(m[s+2752], m[s+1152], m[s+1920], 64);
    AscendC::Sub(m[s+2816], m[s+1344], m[s+1984], 64);
    AscendC::Sub(m[s+2880], m[s+2048], m[s+1216], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1984], m[a+0], m[s+2112], 64);
    AscendC::Sub(m[s+1344], m[b+0], m[s+2176], 64);
    AscendC::Mul(m[s+1920], m[s+2112], m[s+2176], 64);
    AscendC::Sub(m[s+1152], m[b+64], m[s+2240], 64);
    AscendC::Mul(m[s+1792], m[s+2112], m[s+2240], 64);
    AscendC::Sub(m[s+960], m[a+64], m[s+2304], 64);
    AscendC::Mul(m[s+1728], m[s+2304], m[s+2176], 64);
    AscendC::Sub(m[s+832], m[s+1600], m[s+2368], 64);
    AscendC::Sub(m[s+1664], m[s+512], m[s+2368], 64);
    AscendC::Sub(m[s+1536], m[s+0], m[s+2432], 64);
    AscendC::Mul(m[s+576], m[s+2304], m[s+2240], 64);
    AscendC::Sub(m[s+1472], m[b+128], m[s+2560], 64);
    AscendC::Mul(m[s+448], m[s+2112], m[s+2560], 64);
    AscendC::Sub(m[s+1408], m[b+192], m[s+2624], 64);
    AscendC::Mul(m[s+320], m[s+2112], m[s+2624], 64);
    AscendC::Mul(m[s+64], m[s+2304], m[s+2560], 64);
    AscendC::Sub(m[s+256], m[s+1856], m[s+2688], 64);
    AscendC::Sub(m[s+2944], m[s+1024], m[s+2688], 64);
    AscendC::Sub(m[s+3008], m[a+128], m[s+2752], 64);
    AscendC::Mul(m[s+3072], m[s+2752], m[s+2176], 64);
    AscendC::Mul(m[s+3136], m[s+2752], m[s+2240], 64);
    AscendC::Sub(m[s+3200], m[a+192], m[s+2816], 64);
    AscendC::Mul(m[s+3264], m[s+2816], m[s+2176], 64);
    AscendC::Sub(m[s+3328], m[s+2048], m[s+2880], 64);
    AscendC::Sub(m[s+3392], m[s+1280], m[s+2880], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2880], m[s+1920], m[s+192], 64);
    AscendC::Mul(m[s+2688], m[s+2112], m[s+1344], 64);
    AscendC::Mul(m[s+2432], m[s+1984], m[s+2176], 64);
    AscendC::Mul(m[s+2368], m[s+1984], m[s+1344], 64);
    AscendC::Sub(m[s+3456], m[s+1792], m[s+384], 64);
    AscendC::Mul(m[s+3520], m[s+2112], m[s+1152], 64);
    AscendC::Mul(m[s+3584], m[s+1984], m[s+2240], 64);
    AscendC::Mul(m[s+3648], m[s+1984], m[s+1152], 64);
    AscendC::Sub(m[s+3712], m[s+1728], m[s+512], 64);
    AscendC::Mul(m[s+3776], m[s+2304], m[s+1344], 64);
    AscendC::Mul(m[s+3840], m[s+960], m[s+2176], 64);
    AscendC::Mul(m[s+3904], m[s+960], m[s+1344], 64);
    AscendC::Sub(m[s+3968], m[s+384], m[s+832], 64);
    AscendC::Add(m[s+4032], m[s+1536], m[s+2496], 64);
    AscendC::Sub(m[s+4096], m[s+576], m[s+704], 64);
    AscendC::Mul(m[s+4160], m[s+2304], m[s+1152], 64);
    AscendC::Mul(m[s+4224], m[s+960], m[s+2240], 64);
    AscendC::Mul(m[s+4288], m[s+960], m[s+1152], 64);
    AscendC::Sub(m[s+4352], m[s+448], m[s+768], 64);
    AscendC::Mul(m[s+4416], m[s+2112], m[s+1472], 64);
    AscendC::Mul(m[s+4480], m[s+1984], m[s+2560], 64);
    AscendC::Mul(m[s+4544], m[s+1984], m[s+1472], 64);
    AscendC::Sub(m[s+4608], m[s+320], m[s+896], 64);
    AscendC::Mul(m[s+4672], m[s+2112], m[s+1408], 64);
    AscendC::Mul(m[s+4736], m[s+1984], m[s+2624], 64);
    AscendC::Mul(m[s+4800], m[s+1984], m[s+1408], 64);
    AscendC::Sub(m[s+4864], m[s+64], m[s+1024], 64);
    AscendC::Mul(m[s+4928], m[s+2304], m[s+1472], 64);
    AscendC::Mul(m[s+4992], m[s+960], m[s+2560], 64);
    AscendC::Mul(m[s+5056], m[s+960], m[s+1472], 64);
    AscendC::Sub(m[s+5120], m[s+896], m[s+256], 64);
    AscendC::Sub(m[s+5184], m[s+3072], m[s+1088], 64);
    AscendC::Mul(m[s+5248], m[s+2752], m[s+1344], 64);
    AscendC::Mul(m[s+5312], m[s+3008], m[s+2176], 64);
    AscendC::Mul(m[s+5376], m[s+3008], m[s+1344], 64);
    AscendC::Sub(m[s+5440], m[s+3136], m[s+1216], 64);
    AscendC::Mul(m[s+5504], m[s+2752], m[s+1152], 64);
    AscendC::Mul(m[s+5568], m[s+3008], m[s+2240], 64);
    AscendC::Mul(m[s+5632], m[s+3008], m[s+1152], 64);
    AscendC::Sub(m[s+5696], m[s+3264], m[s+1280], 64);
    AscendC::Mul(m[s+5760], m[s+2816], m[s+1344], 64);
    AscendC::Mul(m[s+5824], m[s+3200], m[s+2176], 64);
    AscendC::Mul(m[s+5888], m[s+3200], m[s+1344], 64);
    AscendC::Sub(m[s+5952], m[s+1216], m[s+3328], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3328], m[s+2880], m[s+2688], 64);
    AscendC::Add(m[s+1216], m[s+3456], m[s+3520], 64);
    AscendC::Add(m[s+1344], m[s+3712], m[s+3776], 64);
    AscendC::Add(m[s+3200], m[s+3968], m[s+1664], 64);
    AscendC::Add(m[s+2176], m[s+4032], m[s+640], 64);
    AscendC::Add(m[s+2816], m[s+4096], m[s+4160], 64);
    AscendC::Add(m[s+1280], m[s+4352], m[s+4416], 64);
    AscendC::Add(m[s+3264], m[s+4608], m[s+4672], 64);
    AscendC::Add(m[s+1152], m[s+4864], m[s+4928], 64);
    AscendC::Add(m[s+3008], m[s+5120], m[s+2944], 64);
    AscendC::Add(m[s+2240], m[s+5184], m[s+5248], 64);
    AscendC::Add(m[s+2752], m[s+5440], m[s+5504], 64);
    AscendC::Add(m[s+3136], m[s+5696], m[s+5760], 64);
    AscendC::Add(m[s+3072], m[s+5952], m[s+3392], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3392], m[s+3328], m[s+2432], 64);
    AscendC::Add(m[s+5952], m[s+1216], m[s+3584], 64);
    AscendC::Add(m[s+5760], m[s+1344], m[s+3840], 64);
    AscendC::Add(m[s+5696], m[s+640], m[s+2176], 64);
    AscendC::Add(m[s+5504], m[s+2816], m[s+4224], 64);
    AscendC::Add(m[s+5440], m[s+1280], m[s+4480], 64);
    AscendC::Add(m[s+5248], m[s+3264], m[s+4736], 64);
    AscendC::Add(m[s+5184], m[s+1152], m[s+4992], 64);
    AscendC::Add(m[s+2944], m[s+2240], m[s+5312], 64);
    AscendC::Add(m[s+5120], m[s+2752], m[s+5568], 64);
    AscendC::Add(m[s+4928], m[s+3136], m[s+5824], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5824], m[s+3392], m[s+2368], 64);
    AscendC::Add(m[s+3136], m[s+5952], m[s+3648], 64);
    AscendC::Add(m[s+5568], m[s+5760], m[s+3904], 64);
    AscendC::Sub(m[s+2752], m[s+5696], m[s+640], 64);
    AscendC::Add(m[s+5312], m[s+5504], m[s+4288], 64);
    AscendC::Add(m[s+2240], m[s+5440], m[s+4544], 64);
    AscendC::Add(m[s+4992], m[s+5248], m[s+4800], 64);
    AscendC::Add(m[s+1152], m[s+5184], m[s+5056], 64);
    AscendC::Add(m[s+4736], m[s+2944], m[s+5376], 64);
    AscendC::Add(m[s+3264], m[s+5120], m[s+5632], 64);
    AscendC::Add(m[s+4480], m[s+4928], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5888], m[s+3136], m[s+5568], 64);
    AscendC::Sub(m[s+4928], m[s+2176], m[s+2752], 64);
    AscendC::Add(m[s+5632], m[s+4992], m[s+1152], 64);
    AscendC::Add(m[s+5120], m[s+3264], m[s+4480], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+5888], m[s+3136], 64);
    AscendC::Add(m[s+2176], m[s+4928], m[s+4032], 64);
    AscendC::Sub(m[s+5376], m[s+5632], m[s+4992], 64);
    AscendC::Add(m[s+2944], m[s+3008], m[s+5632], 64);
    AscendC::Sub(m[s+5056], m[s+5120], m[s+3264], 64);
    AscendC::Add(m[s+5184], m[s+3072], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+5888], m[s+2752], 64);
    AscendC::Sub(m[s+3008], m[s+5568], m[s+2752], 64);
    AscendC::Add(m[s+4032], m[s+5696], m[s+2176], 64);
    AscendC::Sub(m[s+4928], m[s+5632], m[s+5376], 64);
    AscendC::Sub(m[s+4800], m[s+1152], m[s+5376], 64);
    AscendC::Add(m[s+5248], m[s+1856], m[s+2944], 64);
    AscendC::Sub(m[s+4544], m[s+5120], m[s+5056], 64);
    AscendC::Sub(m[s+5440], m[s+4480], m[s+5056], 64);
    AscendC::Add(m[s+4288], m[s+2048], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+3136], m[s+3072], 64);
    AscendC::Sub(m[s+4480], m[s+4032], m[s+5696], 64);
    AscendC::Sub(m[s+5120], m[s+4992], m[s+4928], 64);
    AscendC::Sub(m[s+5376], m[s+5248], m[s+1856], 64);
    AscendC::Sub(m[s+1152], m[s+3264], m[s+4544], 64);
    AscendC::Sub(m[s+5632], m[s+4288], m[s+2048], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2048], m[s+5056], m[s+3008], 64);
    AscendC::Sub(m[s+4544], m[s+2176], m[s+4480], 64);
    AscendC::Add(m[s+3264], m[s+5120], m[s+4800], 64);
    AscendC::Sub(m[s+1856], m[s+2944], m[s+5376], 64);
    AscendC::Add(m[s+4928], m[s+1152], m[s+5440], 64);
    AscendC::Sub(m[s+4992], m[s+5184], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5632], m[s+5888], m[s+2048], 64);
    AscendC::Add(m[s+5184], m[s+1856], m[s+3264], 64);
    AscendC::Add(m[s+5440], m[s+4992], m[s+4928], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4928], m[s+5632], m[s+5888], 64);
    AscendC::Add(m[s+4992], m[s+3200], m[s+5632], 64);
    AscendC::Add(m[s+3264], m[s+5248], m[s+5184], 64);
    AscendC::Add(m[s+1856], m[s+4288], m[s+5440], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+5632], m[s+4928], 64);
    AscendC::Sub(m[s+5376], m[s+2048], m[s+4928], 64);
    AscendC::Sub(m[s+2944], m[s+4992], m[s+3200], 64);
    AscendC::Add(m[s+4800], m[s+1600], m[s+4992], 64);
    AscendC::Sub(m[s+5120], m[s+3264], m[s+5248], 64);
    AscendC::Add(m[s+4480], m[s+768], m[s+3264], 64);
    AscendC::Sub(m[s+2176], m[s+1856], m[s+4288], 64);
    AscendC::Add(m[s+3008], m[s+1088], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4288], m[s+5888], m[s+1152], 64);
    AscendC::Sub(m[s+5248], m[s+4992], m[s+2944], 64);
    AscendC::Sub(m[s+4928], m[s+5632], m[s+2944], 64);
    AscendC::Sub(m[s+2048], m[s+4800], m[s+1600], 64);
    AscendC::Muls(m[s+5056], m[s+4800], -1.0f, 64);
    AscendC::Sub(m[s+5696], m[s+5184], m[s+5120], 64);
    AscendC::Sub(m[s+3072], m[s+4480], m[s+768], 64);
    AscendC::Sub(m[s+3136], m[s+5440], m[s+2176], 64);
    AscendC::Sub(m[s+2752], m[s+3008], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2176], m[s+4288], m[s+5376], 64);
    AscendC::Sub(m[s+5440], m[s+3200], m[s+5248], 64);
    AscendC::Sub(m[s+5120], m[s+4800], m[s+2048], 64);
    AscendC::Sub(m[s+5184], m[s+4992], m[s+2048], 64);
    AscendC::Sub(m[s+2944], m[s+4480], m[s+3072], 64);
    AscendC::Sub(m[s+5632], m[s+3264], m[s+3072], 64);
    AscendC::Sub(m[s+1152], m[s+3008], m[s+2752], 64);
    AscendC::Sub(m[s+5888], m[s+1856], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2752], m[s+5440], m[s+4928], 64);
    AscendC::Sub(m[s+1856], m[s+1600], m[s+5120], 64);
    AscendC::Add(m[s+3072], m[s+2176], m[s+4544], 64);
    AscendC::Sub(m[s+3264], m[s+768], m[s+2944], 64);
    AscendC::Sub(m[s+2048], m[s+1088], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1152], m[s+1856], m[s+5184], 64);
    AscendC::Add(m[s+1088], m[s+2752], m[s+4032], 64);
    AscendC::Sub(m[s+2944], m[s+3072], m[s+2176], 64);
    AscendC::Add(m[s+768], m[s+3264], m[s+5632], 64);
    AscendC::Add(m[s+5120], m[s+2048], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+1088], m[s+2752], 64);
    AscendC::Sub(m[s+2048], m[s+3072], m[s+2944], 64);
    AscendC::Sub(m[s+5632], m[s+4544], m[s+2944], 64);
    AscendC::Muls(m[s+3264], m[s+1152], -1.0f, 64);
    AscendC::Add(m[s+5184], m[s+768], m[s+2240], 64);
    AscendC::Add(m[s+1856], m[s+5120], m[s+4736], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4736], m[s+1088], m[s+5888], 64);
    AscendC::Sub(m[s+5120], m[s+4032], m[s+5888], 64);
    AscendC::Sub(m[s+2240], m[s+2176], m[s+2048], 64);
    AscendC::Add(m[s+768], m[s+4480], m[s+5184], 64);
    AscendC::Add(m[s+2944], m[s+3008], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2048], m[s+2752], m[s+4736], 64);
    AscendC::Add(m[s+2176], m[s+2240], m[s+5632], 64);
    AscendC::Sub(m[s+5888], m[s+768], m[s+4480], 64);
    AscendC::Sub(m[s+4032], m[s+2944], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5632], m[s+2048], m[s+5120], 64);
    AscendC::Sub(m[s+2240], m[s+768], m[s+5888], 64);
    AscendC::Sub(m[s+4736], m[s+5184], m[s+5888], 64);
    AscendC::Sub(m[s+2752], m[s+2944], m[s+4032], 64);
    AscendC::Sub(m[s+4544], m[s+1856], m[s+4032], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4032], m[s+5632], m[s+3072], 64);
    AscendC::Sub(m[s+1856], m[s+4480], m[s+2240], 64);
    AscendC::Sub(m[s+5888], m[s+3008], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2752], m[s+1088], m[s+4032], 64);
    AscendC::Add(m[s+3008], m[s+1856], m[s+4736], 64);
    AscendC::Add(m[s+2240], m[s+5888], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+2752], m[s+1088], 64);
    AscendC::Add(m[s+5888], m[s+3008], m[s+5696], 64);
    AscendC::Add(m[s+4736], m[s+2240], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3136], m[s+4032], m[s+4544], 64);
    AscendC::Add(m[s+2240], m[s+768], m[s+5888], 64);
    AscendC::Add(m[s+5696], m[s+2944], m[s+4736], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+3136], m[s+2176], 64);
    AscendC::Sub(m[s+4032], m[s+2240], m[s+768], 64);
    AscendC::Sub(m[s+3008], m[s+5696], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2176], m[s+2752], m[s+4544], 64);
    AscendC::Sub(m[s+3136], m[s+2240], m[s+4032], 64);
    AscendC::Sub(m[s+1088], m[s+5888], m[s+4032], 64);
    AscendC::Sub(m[s+1856], m[s+5696], m[s+3008], 64);
    AscendC::Sub(m[s+4480], m[s+4736], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+2176], m[s+2752], 64);
    AscendC::Add(m[s+4736], m[s+4800], m[s+2176], 64);
    AscendC::Sub(m[s+4032], m[s+768], m[s+3136], 64);
    AscendC::Sub(m[s+5888], m[s+2944], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1856], m[s+4544], m[s+3008], 64);
    AscendC::Sub(m[s+2944], m[s+4736], m[s+4800], 64);
    AscendC::Add(m[s+3136], m[s+4032], m[s+1088], 64);
    AscendC::Add(m[s+768], m[s+5888], m[s+4480], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4480], m[s+4736], m[s+2944], 64);
    AscendC::Sub(m[s+5888], m[s+2176], m[s+2944], 64);
    AscendC::Add(m[s+1088], m[s+1152], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+4800], m[s+4480], 64);
    AscendC::Sub(m[s+4032], m[s+1088], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4480], m[s+2944], m[s+5888], 64);
    AscendC::Sub(m[s+4800], m[s+1088], m[s+4032], 64);
    AscendC::Sub(m[s+3008], m[s+1856], m[s+4032], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4032], m[s+1152], m[s+4800], 64);
    AscendC::Add(m[s+5888], m[s+4480], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1088], m[s+4032], m[s+3008], 64);
    AscendC::Add(m[s+4480], m[s+4736], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+4480], m[s+4736], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4736], m[s+5888], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3008], m[s+4736], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1088], m[s+4480], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4736], m[s+1088], m[s+4480], 64);
    AscendC::Add(m[s+5888], m[s+1088], m[s+5056], 64);
    AscendC::Add(m[s+4032], m[s+1088], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4480], m[s+3008], m[s+4736], 64);
    AscendC::Sub(m[s+4800], m[s+5888], m[s+1088], 64);
    AscendC::Sub(m[s+1152], m[s+4032], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4736], m[s+5888], m[s+4800], 64);
    AscendC::Sub(m[s+3008], m[s+5056], m[s+4800], 64);
    AscendC::Add(m[s+2944], m[s+4480], m[s+3264], 64);
    AscendC::Sub(m[s+4544], m[s+4032], m[s+1152], 64);
    AscendC::Sub(m[s+2752], m[s+704], m[s+1152], 64);
    AscendC::Add(m[s+3072], m[s+4480], m[s+5312], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+1088], m[s+4736], 64);
    AscendC::Sub(m[s+704], m[s+2944], m[s+4480], 64);
    AscendC::Sub(m[s+4800], m[s+1088], m[s+4544], 64);
    AscendC::Sub(m[s+5056], m[s+3072], m[s+4480], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+1152], m[s+3008], 64);
    AscendC::Sub(m[s+1088], m[s+2944], m[s+704], 64);
    AscendC::Sub(m[s+4736], m[s+3264], m[s+704], 64);
    AscendC::Add(m[s+5632], m[s+4800], m[s+2752], 64);
    AscendC::Sub(m[s+5184], m[s+3072], m[s+5056], 64);
    AscendC::Sub(m[s+5120], m[s+5312], m[s+5056], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+4480], m[s+1088], 64);
    AscendC::Add(m[s+5312], m[s+4544], m[s+2944], 64);
    AscendC::Sub(m[s+2752], m[s+4480], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5184], m[s+5056], m[s+4736], 64);
    AscendC::Add(m[s+4480], m[s+5888], m[s+5312], 64);
    AscendC::Add(m[s+2944], m[s+2752], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5120], m[s+4480], m[s+5888], 64);
    AscendC::Add(m[s+2752], m[s+3072], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+5312], m[s+5120], 64);
    AscendC::Sub(m[s+4736], m[s+2752], m[s+3072], 64);
    AscendC::Add(m[s+5056], m[s+5632], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5120], m[s+5888], m[s+5184], 64);
    AscendC::Sub(m[s+5312], m[s+2752], m[s+4736], 64);
    AscendC::Sub(m[s+4544], m[s+2944], m[s+4736], 64);
    AscendC::Sub(m[s+1088], m[s+5056], m[s+5632], 64);
    AscendC::Add(m[s+4800], m[s+4032], m[s+5056], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4736], m[s+4480], m[s+5120], 64);
    AscendC::Sub(m[s+2944], m[s+3072], m[s+5312], 64);
    AscendC::Sub(m[s+5184], m[s+5056], m[s+1088], 64);
    AscendC::Sub(m[s+5888], m[s+2752], m[s+1088], 64);
    AscendC::Sub(m[s+704], m[s+4800], m[s+4032], 64);
    AscendC::Muls(m[s+3264], m[s+4800], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+4736], m[s+4480], 64);
    AscendC::Muls(m[s+2752], m[s+4736], -1.0f, 64);
    AscendC::Add(m[s+5312], m[s+2944], m[s+4544], 64);
    AscendC::Sub(m[s+3072], m[s+5632], m[s+5184], 64);
    AscendC::Sub(m[s+3008], m[s+4800], m[s+704], 64);
    AscendC::Sub(m[s+1152], m[s+5056], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+5120], m[s+1088], 64);
    AscendC::Add(m[s+5056], m[s+2176], m[s+2752], 64);
    AscendC::Add(m[s+5184], m[s+3072], m[s+5888], 64);
    AscendC::Sub(m[s+5632], m[s+4032], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+3008], m[s+704], -1.0f, 64);
    AscendC::Sub(m[s+4032], m[s+5056], m[s+2176], 64);
    AscendC::Add(m[s+5888], m[s+5632], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+5056], m[s+4032], 64);
    AscendC::Sub(m[s+5632], m[s+2752], m[s+4032], 64);
    AscendC::Add(m[s+704], m[s+1856], m[s+3008], 64);
    AscendC::Muls(m[s+3072], m[s+5888], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4032], m[s+2176], m[s+1152], 64);
    AscendC::Sub(m[s+2752], m[s+704], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1152], m[s+4032], m[s+5632], 64);
    AscendC::Sub(m[s+2176], m[s+704], m[s+2752], 64);
    AscendC::Sub(m[s+1088], m[s+3008], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+1856], m[s+2176], 64);
    AscendC::Add(m[s+3008], m[s+1152], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+2752], m[s+1088], 64);
    AscendC::Add(m[s+1152], m[s+5056], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+1152], m[s+5056], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+3008], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1088], m[s+5056], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+1152], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+704], m[s+1152], 64);
    AscendC::Add(m[s+3008], m[s+704], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+1088], m[s+5056], 64);
    AscendC::Sub(m[s+2752], m[s+3008], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+3008], m[s+2752], 64);
    AscendC::Sub(m[s+1088], m[s+0], m[s+2752], 64);
    AscendC::Add(m[s+2176], m[s+1152], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+704], m[s+5056], 64);
    AscendC::Sub(m[s+1856], m[s+2176], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5056], m[s+2752], m[s+1088], 64);
    AscendC::Sub(m[s+704], m[s+2176], m[s+1856], 64);
    AscendC::Sub(m[s+5632], m[s+0], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1856], m[s+1152], m[s+704], 64);
    AscendC::Add(m[s+1088], m[s+5056], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2176], m[s+1856], m[s+5632], 64);
    AscendC::Add(m[s+5056], m[s+3008], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+5056], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+1088], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5632], m[s+3008], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2176], m[s+5056], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+2176], m[s+5056], 64);
    AscendC::Add(m[s+1088], m[s+5184], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+5632], m[s+3008], 64);
    AscendC::Sub(m[s+1856], m[s+1088], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+1088], m[s+1856], 64);
    AscendC::Sub(m[s+5632], m[s+2176], m[s+1856], 64);
    AscendC::Add(m[s+704], m[s+5312], m[s+5056], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1856], m[s+5184], m[s+3008], 64);
    AscendC::Sub(m[s+2176], m[s+704], m[s+5312], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3008], m[s+1856], m[s+5632], 64);
    AscendC::Sub(m[s+5184], m[s+704], m[s+2176], 64);
    AscendC::Sub(m[s+1152], m[s+5056], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+5312], m[s+5184], 64);
    AscendC::Add(m[s+5056], m[s+3008], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+2176], m[s+1152], 64);
    AscendC::Add(m[s+3008], m[s+1088], m[s+5056], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+3008], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+5056], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1152], m[s+1088], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+3008], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+704], m[s+3008], 64);
    AscendC::Add(m[s+5056], m[s+4800], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+1152], m[s+1088], 64);
    AscendC::Sub(m[s+2176], m[s+5056], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+5056], m[s+2176], 64);
    AscendC::Sub(m[s+1152], m[s+704], m[s+2176], 64);
    AscendC::Add(m[s+5184], m[s+5888], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+4800], m[s+1088], 64);
    AscendC::Sub(m[s+5312], m[s+5184], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1088], m[s+2176], m[s+1152], 64);
    AscendC::Sub(m[s+4800], m[s+5184], m[s+5312], 64);
    AscendC::Sub(m[s+5632], m[s+3008], m[s+5312], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5312], m[s+5888], m[s+4800], 64);
    AscendC::Add(m[s+1152], m[s+1088], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5184], m[s+5312], m[s+5632], 64);
    AscendC::Add(m[s+1088], m[s+5056], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+1088], m[s+5056], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+1152], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5632], m[s+5056], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5184], m[s+1088], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+5184], m[s+1088], 64);
    AscendC::Add(m[s+1152], m[s+5184], m[s+3264], 64);
    AscendC::Add(m[s+5312], m[s+5184], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1088], m[s+5632], m[s+5056], 64);
    AscendC::Sub(m[s+4800], m[s+1152], m[s+5184], 64);
    AscendC::Sub(m[s+5888], m[s+5312], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5056], m[s+1152], m[s+4800], 64);
    AscendC::Sub(m[s+5632], m[s+3264], m[s+4800], 64);
    AscendC::Add(m[s+2176], m[s+1088], m[s+3072], 64);
    AscendC::Sub(m[s+1856], m[s+5312], m[s+5888], 64);
    AscendC::Sub(m[s+2752], m[s+2240], m[s+5888], 64);
    AscendC::Add(m[s+4032], m[s+1088], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+5184], m[s+5056], 64);
    AscendC::Sub(m[s+2240], m[s+2176], m[s+1088], 64);
    AscendC::Sub(m[s+4800], m[s+5184], m[s+1856], 64);
    AscendC::Sub(m[s+3264], m[s+4032], m[s+1088], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1856], m[s+5888], m[s+5632], 64);
    AscendC::Sub(m[s+5184], m[s+2176], m[s+2240], 64);
    AscendC::Sub(m[s+5056], m[s+3072], m[s+2240], 64);
    AscendC::Add(m[s+5120], m[s+4800], m[s+2752], 64);
    AscendC::Sub(m[s+4544], m[s+4032], m[s+3264], 64);
    AscendC::Sub(m[s+2944], m[s+3136], m[s+3264], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+1088], m[s+5184], 64);
    AscendC::Add(m[s+3136], m[s+1856], m[s+2176], 64);
    AscendC::Sub(m[s+2752], m[s+1088], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+3264], m[s+5056], 64);
    AscendC::Add(m[s+1088], m[s+1152], m[s+3136], 64);
    AscendC::Add(m[s+2176], m[s+2752], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+1088], m[s+1152], 64);
    AscendC::Add(m[s+2752], m[s+4032], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+3136], m[s+2944], 64);
    AscendC::Sub(m[s+5056], m[s+2752], m[s+4032], 64);
    AscendC::Add(m[s+3264], m[s+5120], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2944], m[s+1152], m[s+4544], 64);
    AscendC::Sub(m[s+3136], m[s+2752], m[s+5056], 64);
    AscendC::Sub(m[s+1856], m[s+2176], m[s+5056], 64);
    AscendC::Sub(m[s+5184], m[s+3264], m[s+5120], 64);
    AscendC::Add(m[s+4800], m[s+5312], m[s+3264], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5056], m[s+1088], m[s+2944], 64);
    AscendC::Sub(m[s+2176], m[s+4032], m[s+3136], 64);
    AscendC::Sub(m[s+4544], m[s+3264], m[s+5184], 64);
    AscendC::Sub(m[s+1152], m[s+2752], m[s+5184], 64);
    AscendC::Sub(m[s+2240], m[s+4800], m[s+5312], 64);
    AscendC::Muls(m[s+3072], m[s+4800], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5184], m[s+5056], m[s+1088], 64);
    AscendC::Muls(m[s+2752], m[s+5056], -1.0f, 64);
    AscendC::Add(m[s+3136], m[s+2176], m[s+1856], 64);
    AscendC::Sub(m[s+4032], m[s+5120], m[s+4544], 64);
    AscendC::Sub(m[s+5632], m[s+4800], m[s+2240], 64);
    AscendC::Sub(m[s+5888], m[s+3264], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2240], m[s+2944], m[s+5184], 64);
    AscendC::Add(m[s+3264], m[s+704], m[s+2752], 64);
    AscendC::Add(m[s+4544], m[s+4032], m[s+1152], 64);
    AscendC::Sub(m[s+5120], m[s+5312], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+5632], m[s+2240], -1.0f, 64);
    AscendC::Sub(m[s+5312], m[s+3264], m[s+704], 64);
    AscendC::Add(m[s+1152], m[s+5120], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+3264], m[s+5312], 64);
    AscendC::Sub(m[s+5120], m[s+2752], m[s+5312], 64);
    AscendC::Add(m[s+2240], m[s+3008], m[s+5632], 64);
    AscendC::Muls(m[s+4032], m[s+1152], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5312], m[s+704], m[s+5888], 64);
    AscendC::Sub(m[s+2752], m[s+2240], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5888], m[s+5312], m[s+5120], 64);
    AscendC::Sub(m[s+704], m[s+2240], m[s+2752], 64);
    AscendC::Sub(m[s+5184], m[s+5632], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+3008], m[s+704], 64);
    AscendC::Add(m[s+5632], m[s+5888], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2240], m[s+2752], m[s+5184], 64);
    AscendC::Add(m[s+5888], m[s+3264], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5184], m[s+5888], m[s+3264], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+5632], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5184], m[s+3264], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2240], m[s+5888], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+2240], m[s+5888], 64);
    AscendC::Add(m[s+5632], m[s+2240], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+5184], m[s+3264], 64);
    AscendC::Sub(m[s+2752], m[s+5632], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+5632], m[s+2752], 64);
    AscendC::Sub(m[s+5184], m[s+0], m[s+2752], 64);
    AscendC::Add(m[s+704], m[s+5888], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+2240], m[s+3264], 64);
    AscendC::Sub(m[s+3008], m[s+704], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3264], m[s+2752], m[s+5184], 64);
    AscendC::Sub(m[s+2240], m[s+704], m[s+3008], 64);
    AscendC::Sub(m[s+5120], m[s+0], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+5888], m[s+2240], 64);
    AscendC::Add(m[s+5184], m[s+3264], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+3008], m[s+5120], 64);
    AscendC::Add(m[s+3264], m[s+5632], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5120], m[s+3264], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+5184], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5120], m[s+5632], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+3264], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+704], m[s+3264], 64);
    AscendC::Add(m[s+5184], m[s+4544], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+5120], m[s+5632], 64);
    AscendC::Sub(m[s+3008], m[s+5184], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+5184], m[s+3008], 64);
    AscendC::Sub(m[s+5120], m[s+704], m[s+3008], 64);
    AscendC::Add(m[s+2240], m[s+3136], m[s+3264], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3008], m[s+4544], m[s+5632], 64);
    AscendC::Sub(m[s+704], m[s+2240], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5632], m[s+3008], m[s+5120], 64);
    AscendC::Sub(m[s+4544], m[s+2240], m[s+704], 64);
    AscendC::Sub(m[s+5888], m[s+3264], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+3136], m[s+4544], 64);
    AscendC::Add(m[s+3264], m[s+5632], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2240], m[s+704], m[s+5888], 64);
    AscendC::Add(m[s+5632], m[s+5184], m[s+3264], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+5632], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5184], m[s+3264], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5888], m[s+5184], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2240], m[s+5632], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5184], m[s+2240], m[s+5632], 64);
    AscendC::Add(m[s+3264], m[s+4800], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+5888], m[s+5184], 64);
    AscendC::Sub(m[s+704], m[s+3264], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5184], m[s+3264], m[s+704], 64);
    AscendC::Sub(m[s+5888], m[s+2240], m[s+704], 64);
    AscendC::Add(m[s+4544], m[s+1152], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+4800], m[s+5184], 64);
    AscendC::Sub(m[s+3136], m[s+4544], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5184], m[s+704], m[s+5888], 64);
    AscendC::Sub(m[s+4800], m[s+4544], m[s+3136], 64);
    AscendC::Sub(m[s+5120], m[s+5632], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3136], m[s+1152], m[s+4800], 64);
    AscendC::Add(m[s+5888], m[s+5184], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+3136], m[s+5120], 64);
    AscendC::Add(m[s+5184], m[s+3264], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5120], m[s+5184], m[s+3264], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+5888], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5120], m[s+3264], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+5184], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+4544], m[s+5184], 64);
    AscendC::Add(m[s+5888], m[s+4544], m[s+3072], 64);
    AscendC::Add(m[s+3136], m[s+4544], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5184], m[s+5120], m[s+3264], 64);
    AscendC::Sub(m[s+4800], m[s+5888], m[s+4544], 64);
    AscendC::Sub(m[s+1152], m[s+3136], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3264], m[s+5888], m[s+4800], 64);
    AscendC::Sub(m[s+5120], m[s+3072], m[s+4800], 64);
    AscendC::Add(m[s+704], m[s+5184], m[s+4032], 64);
    AscendC::Sub(m[s+3008], m[s+3136], m[s+1152], 64);
    AscendC::Sub(m[s+2752], m[s+5696], m[s+1152], 64);
    AscendC::Add(m[s+5312], m[s+5184], m[s+768], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+4544], m[s+3264], 64);
    AscendC::Sub(m[s+5696], m[s+704], m[s+5184], 64);
    AscendC::Sub(m[s+4800], m[s+4544], m[s+3008], 64);
    AscendC::Sub(m[s+3072], m[s+5312], m[s+5184], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3008], m[s+1152], m[s+5120], 64);
    AscendC::Sub(m[s+4544], m[s+704], m[s+5696], 64);
    AscendC::Sub(m[s+3264], m[s+4032], m[s+5696], 64);
    AscendC::Add(m[s+2944], m[s+4800], m[s+2752], 64);
    AscendC::Sub(m[s+1856], m[s+5312], m[s+3072], 64);
    AscendC::Sub(m[s+2176], m[s+768], m[s+3072], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+5184], m[s+4544], 64);
    AscendC::Add(m[s+768], m[s+3008], m[s+704], 64);
    AscendC::Sub(m[s+2752], m[s+5184], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1856], m[s+3072], m[s+3264], 64);
    AscendC::Add(m[s+5184], m[s+5888], m[s+768], 64);
    AscendC::Add(m[s+704], m[s+2752], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+5184], m[s+5888], 64);
    AscendC::Add(m[s+2752], m[s+5312], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+768], m[s+2176], 64);
    AscendC::Sub(m[s+3264], m[s+2752], m[s+5312], 64);
    AscendC::Add(m[s+3072], m[s+2944], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2176], m[s+5888], m[s+1856], 64);
    AscendC::Sub(m[s+768], m[s+2752], m[s+3264], 64);
    AscendC::Sub(m[s+3008], m[s+704], m[s+3264], 64);
    AscendC::Sub(m[s+4544], m[s+3072], m[s+2944], 64);
    AscendC::Add(m[s+4800], m[s+3136], m[s+3072], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3264], m[s+5184], m[s+2176], 64);
    AscendC::Sub(m[s+704], m[s+5312], m[s+768], 64);
    AscendC::Sub(m[s+1856], m[s+3072], m[s+4544], 64);
    AscendC::Sub(m[s+5888], m[s+2752], m[s+4544], 64);
    AscendC::Sub(m[s+5696], m[s+4800], m[s+3136], 64);
    AscendC::Muls(m[s+4032], m[s+4800], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+3264], m[s+5184], 64);
    AscendC::Muls(m[s+2752], m[s+3264], -1.0f, 64);
    AscendC::Add(m[s+768], m[s+704], m[s+3008], 64);
    AscendC::Sub(m[s+5312], m[s+2944], m[s+1856], 64);
    AscendC::Sub(m[s+5120], m[s+4800], m[s+5696], 64);
    AscendC::Sub(m[s+1152], m[s+3072], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5696], m[s+2176], m[s+4544], 64);
    AscendC::Add(m[s+3072], m[s+2240], m[s+2752], 64);
    AscendC::Add(m[s+1856], m[s+5312], m[s+5888], 64);
    AscendC::Sub(m[s+2944], m[s+3136], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+5120], m[s+5696], -1.0f, 64);
    AscendC::Sub(m[s+3136], m[s+3072], m[s+2240], 64);
    AscendC::Add(m[s+5888], m[s+2944], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+3072], m[s+3136], 64);
    AscendC::Sub(m[s+2944], m[s+2752], m[s+3136], 64);
    AscendC::Add(m[s+5696], m[s+5632], m[s+5120], 64);
    AscendC::Muls(m[s+5312], m[s+5888], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3136], m[s+2240], m[s+1152], 64);
    AscendC::Sub(m[s+2752], m[s+5696], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1152], m[s+3136], m[s+2944], 64);
    AscendC::Sub(m[s+2240], m[s+5696], m[s+2752], 64);
    AscendC::Sub(m[s+4544], m[s+5120], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+5632], m[s+2240], 64);
    AscendC::Add(m[s+5120], m[s+1152], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5696], m[s+2752], m[s+4544], 64);
    AscendC::Add(m[s+1152], m[s+3072], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+1152], m[s+3072], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+5120], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+3072], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5696], m[s+1152], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+5696], m[s+1152], 64);
    AscendC::Add(m[s+5120], m[s+5696], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+4544], m[s+3072], 64);
    AscendC::Sub(m[s+2752], m[s+5120], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+5120], m[s+2752], 64);
    AscendC::Sub(m[s+4544], m[s+0], m[s+2752], 64);
    AscendC::Add(m[s+2240], m[s+1152], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+5696], m[s+3072], 64);
    AscendC::Sub(m[s+5632], m[s+2240], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3072], m[s+2752], m[s+4544], 64);
    AscendC::Sub(m[s+5696], m[s+2240], m[s+5632], 64);
    AscendC::Sub(m[s+2944], m[s+0], m[s+5632], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+1152], m[s+5696], 64);
    AscendC::Add(m[s+4544], m[s+3072], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2240], m[s+5632], m[s+2944], 64);
    AscendC::Add(m[s+3072], m[s+5120], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+3072], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5120], m[s+4544], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2944], m[s+5120], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2240], m[s+3072], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5120], m[s+2240], m[s+3072], 64);
    AscendC::Add(m[s+4544], m[s+1856], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+2944], m[s+5120], 64);
    AscendC::Sub(m[s+5632], m[s+4544], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5120], m[s+4544], m[s+5632], 64);
    AscendC::Sub(m[s+2944], m[s+2240], m[s+5632], 64);
    AscendC::Add(m[s+5696], m[s+768], m[s+3072], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5632], m[s+1856], m[s+5120], 64);
    AscendC::Sub(m[s+2240], m[s+5696], m[s+768], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5120], m[s+5632], m[s+2944], 64);
    AscendC::Sub(m[s+1856], m[s+5696], m[s+2240], 64);
    AscendC::Sub(m[s+1152], m[s+3072], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2240], m[s+768], m[s+1856], 64);
    AscendC::Add(m[s+3072], m[s+5120], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5696], m[s+2240], m[s+1152], 64);
    AscendC::Add(m[s+5120], m[s+4544], m[s+3072], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+5120], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+3072], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1152], m[s+4544], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5696], m[s+5120], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+5696], m[s+5120], 64);
    AscendC::Add(m[s+3072], m[s+4800], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5120], m[s+1152], m[s+4544], 64);
    AscendC::Sub(m[s+2240], m[s+3072], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+3072], m[s+2240], 64);
    AscendC::Sub(m[s+1152], m[s+5696], m[s+2240], 64);
    AscendC::Add(m[s+1856], m[s+5888], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2240], m[s+4800], m[s+4544], 64);
    AscendC::Sub(m[s+768], m[s+1856], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+2240], m[s+1152], 64);
    AscendC::Sub(m[s+4800], m[s+1856], m[s+768], 64);
    AscendC::Sub(m[s+2944], m[s+5120], m[s+768], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+768], m[s+5888], m[s+4800], 64);
    AscendC::Add(m[s+1152], m[s+4544], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1856], m[s+768], m[s+2944], 64);
    AscendC::Add(m[s+4544], m[s+3072], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+4544], m[s+3072], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+1152], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2944], m[s+3072], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1856], m[s+4544], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+1856], m[s+4544], 64);
    AscendC::Add(m[s+1152], m[s+1856], m[s+4032], 64);
    AscendC::Add(m[s+768], m[s+192], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+2944], m[s+3072], 64);
    AscendC::Sub(m[s+4800], m[s+1152], m[s+1856], 64);
    AscendC::Sub(m[s+5888], m[s+768], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3072], m[s+1152], m[s+4800], 64);
    AscendC::Sub(m[s+2944], m[s+4032], m[s+4800], 64);
    AscendC::Add(m[s+2240], m[s+4544], m[s+5312], 64);
    AscendC::Sub(m[s+5632], m[s+768], m[s+5888], 64);
    AscendC::Sub(m[s+2752], m[s+1856], m[s+5888], 64);
    AscendC::Add(m[s+3136], m[s+5824], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+1856], m[s+3072], 64);
    AscendC::Sub(m[s+4800], m[s+2240], m[s+4544], 64);
    AscendC::Sub(m[s+4032], m[s+192], m[s+5632], 64);
    AscendC::Sub(m[s+2176], m[s+3136], m[s+5824], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5632], m[s+5888], m[s+2944], 64);
    AscendC::Sub(m[s+192], m[s+2240], m[s+4800], 64);
    AscendC::Sub(m[s+3072], m[s+5312], m[s+4800], 64);
    AscendC::Add(m[s+1856], m[s+4032], m[s+2752], 64);
    AscendC::Sub(m[s+3008], m[s+3136], m[s+2176], 64);
    AscendC::Sub(m[s+704], m[s+4544], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+4544], m[s+192], 64);
    AscendC::Add(m[s+2752], m[s+5632], m[s+2240], 64);
    AscendC::Sub(m[s+4032], m[s+5824], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3008], m[s+2176], m[s+3072], 64);
    AscendC::Add(m[s+5824], m[s+1152], m[s+2752], 64);
    AscendC::Add(m[s+2240], m[s+4032], m[s+704], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+704], m[s+5824], m[s+1152], 64);
    AscendC::Add(m[s+4032], m[s+3136], m[s+2240], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+2752], m[s+704], 64);
    AscendC::Sub(m[s+3072], m[s+4032], m[s+3136], 64);
    AscendC::Add(m[s+2176], m[s+1856], m[s+4032], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+704], m[s+1152], m[s+3008], 64);
    AscendC::Sub(m[s+2752], m[s+4032], m[s+3072], 64);
    AscendC::Sub(m[s+5632], m[s+2240], m[s+3072], 64);
    AscendC::Sub(m[s+192], m[s+2176], m[s+1856], 64);
    AscendC::Add(m[s+4544], m[s+768], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3072], m[s+5824], m[s+704], 64);
    AscendC::Sub(m[s+2240], m[s+3136], m[s+2752], 64);
    AscendC::Sub(m[s+3008], m[s+2176], m[s+192], 64);
    AscendC::Sub(m[s+1152], m[s+4032], m[s+192], 64);
    AscendC::Sub(m[s+4800], m[s+4544], m[s+768], 64);
    AscendC::Muls(m[s+5312], m[s+4544], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+192], m[s+3072], m[s+5824], 64);
    AscendC::Muls(m[s+4032], m[s+3072], -1.0f, 64);
    AscendC::Add(m[s+2752], m[s+2240], m[s+5632], 64);
    AscendC::Sub(m[s+3136], m[s+1856], m[s+3008], 64);
    AscendC::Sub(m[s+2944], m[s+4544], m[s+4800], 64);
    AscendC::Sub(m[s+5888], m[s+2176], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4800], m[s+704], m[s+192], 64);
    AscendC::Add(m[s+2176], m[s+5696], m[s+4032], 64);
    AscendC::Add(m[s+3008], m[s+3136], m[s+1152], 64);
    AscendC::Sub(m[s+1856], m[s+768], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+2944], m[s+4800], -1.0f, 64);
    AscendC::Sub(m[s+768], m[s+2176], m[s+5696], 64);
    AscendC::Add(m[s+1152], m[s+1856], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+2176], m[s+768], 64);
    AscendC::Sub(m[s+1856], m[s+4032], m[s+768], 64);
    AscendC::Add(m[s+4800], m[s+5120], m[s+2944], 64);
    AscendC::Muls(m[s+3136], m[s+1152], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+768], m[s+5696], m[s+5888], 64);
    AscendC::Sub(m[s+4032], m[s+4800], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5888], m[s+768], m[s+1856], 64);
    AscendC::Sub(m[s+5696], m[s+4800], m[s+4032], 64);
    AscendC::Sub(m[s+192], m[s+2944], m[s+4032], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4032], m[s+5120], m[s+5696], 64);
    AscendC::Add(m[s+2944], m[s+5888], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4800], m[s+4032], m[s+192], 64);
    AscendC::Add(m[s+5888], m[s+2176], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+192], m[s+5888], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+2944], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+192], m[s+2176], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4800], m[s+5888], m[s+192], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+4800], m[s+5888], 64);
    AscendC::Add(m[s+2944], m[s+0], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+192], m[s+2176], 64);
    AscendC::Sub(m[s+4032], m[s+2944], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+2944], m[s+4032], 64);
    AscendC::Sub(m[s+192], m[s+4800], m[s+4032], 64);
    AscendC::Add(m[s+5696], m[s+0], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4032], m[s+0], m[s+2176], 64);
    AscendC::Sub(m[s+4800], m[s+5696], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2176], m[s+4032], m[s+192], 64);
    AscendC::Sub(m[s+5120], m[s+5696], m[s+4800], 64);
    AscendC::Sub(m[s+1856], m[s+5888], m[s+4800], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4800], m[s+0], m[s+5120], 64);
    AscendC::Add(m[s+5888], m[s+2176], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5696], m[s+4800], m[s+1856], 64);
    AscendC::Add(m[s+2176], m[s+2944], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1856], m[s+2176], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+5888], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1856], m[s+2944], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5696], m[s+2176], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+5696], m[s+2176], 64);
    AscendC::Add(m[s+5888], m[s+3008], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+1856], m[s+2944], 64);
    AscendC::Sub(m[s+4800], m[s+5888], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+5888], m[s+4800], 64);
    AscendC::Sub(m[s+1856], m[s+5696], m[s+4800], 64);
    AscendC::Add(m[s+5120], m[s+2752], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4800], m[s+3008], m[s+2944], 64);
    AscendC::Sub(m[s+5696], m[s+5120], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2944], m[s+4800], m[s+1856], 64);
    AscendC::Sub(m[s+3008], m[s+5120], m[s+5696], 64);
    AscendC::Sub(m[s+0], m[s+2176], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5696], m[s+2752], m[s+3008], 64);
    AscendC::Add(m[s+2176], m[s+2944], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5120], m[s+5696], m[s+0], 64);
    AscendC::Add(m[s+2944], m[s+5888], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+0], m[s+2944], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+2176], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+0], m[s+5888], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5120], m[s+2944], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+5120], m[s+2944], 64);
    AscendC::Add(m[s+2176], m[s+4544], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2944], m[s+0], m[s+5888], 64);
    AscendC::Sub(m[s+5696], m[s+2176], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+2176], m[s+5696], 64);
    AscendC::Sub(m[s+0], m[s+5120], m[s+5696], 64);
    AscendC::Add(m[s+3008], m[s+1152], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5696], m[s+4544], m[s+5888], 64);
    AscendC::Sub(m[s+2752], m[s+3008], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5888], m[s+5696], m[s+0], 64);
    AscendC::Sub(m[s+4544], m[s+3008], m[s+2752], 64);
    AscendC::Sub(m[s+1856], m[s+2944], m[s+2752], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+1152], m[s+4544], 64);
    AscendC::Add(m[s+0], m[s+5888], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3008], m[s+2752], m[s+1856], 64);
    AscendC::Add(m[s+5888], m[s+2176], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1856], m[s+5888], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+0], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1856], m[s+2176], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+3008], m[s+5888], m[s+1856], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+3008], m[s+5888], 64);
    AscendC::Add(m[s+0], m[s+3008], m[s+5312], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5888], m[s+1856], m[s+2176], 64);
    AscendC::Sub(m[s+2752], m[s+0], m[s+3008], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+0], m[s+2752], 64);
    AscendC::Sub(m[s+1856], m[s+5312], m[s+2752], 64);
    AscendC::Add(m[s+4544], m[s+5888], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2752], m[s+3008], m[s+2176], 64);
    AscendC::Sub(m[s+5312], m[s+4544], m[s+5888], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+2176], m[s+2752], m[s+1856], 64);
    AscendC::Sub(m[s+1152], m[s+4544], m[s+5312], 64);
    AscendC::Sub(m[s+5696], m[s+3136], m[s+5312], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5312], m[s+5888], m[s+1152], 64);
    AscendC::Add(m[s+3136], m[s+2176], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+5312], m[s+5696], 64);
    AscendC::Add(m[s+2176], m[s+0], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5696], m[s+2176], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+0], m[s+3136], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5696], m[s+0], m[s+4544], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+4544], m[s+2176], m[s+5696], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+0], m[s+4544], m[s+2176], 64);
    AscendC::Muls(m[s+3136], m[s+4544], -1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+4544], m[s+5696], m[s+0], 64);
    AscendC::Add(m[s+2176], m[s+5120], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[s+0], m[s+4544], -1.0f, 64);
    AscendC::Sub(m[s+5696], m[s+2176], m[s+5120], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+128], m[s+2176], m[s+5696], 64);
    AscendC::Sub(m[s+4544], m[s+3136], m[s+5696], 64);
    AscendC::Add(m[s+5312], m[s+2944], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+5696], m[s+5120], m[s+128], 64);
    AscendC::Sub(m[s+3136], m[s+5312], m[s+2944], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+128], m[s+5696], m[s+4544], 64);
    AscendC::Sub(m[s+5120], m[s+5312], m[s+3136], 64);
    AscendC::Sub(m[s+1152], m[s+0], m[s+3136], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+3136], m[s+2944], m[s+5120], 64);
    AscendC::Add(m[s+0], m[s+128], m[s+5312], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5312], m[s+3136], m[s+1152], 64);
    AscendC::Add(m[s+128], m[s+2176], m[s+0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+1152], m[s+128], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+0], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+1152], m[s+2176], m[s+5312], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(m[s+5312], m[s+128], m[s+1152], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+2176], m[s+5312], m[s+128], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(m[s+128], m[s+1152], m[s+2176], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(m[o+0], m[s+3008], 1.0f, 64);
    AscendC::Muls(m[o+64], m[s+5888], 1.0f, 64);
    AscendC::Muls(m[o+128], m[s+5312], 1.0f, 64);
    AscendC::Muls(m[o+192], m[s+128], 1.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();
}


__aicore__ inline Df QvMatrixGet(LocalTensor<float>& m,int64_t idx){
    const int64_t p=(idx%64)*64+idx/64;
    return Df{{m.GetValue(p),m.GetValue(4096+p)},{m.GetValue(8192+p),m.GetValue(12288+p)}};
}
__aicore__ inline void QvMatrixSet(LocalTensor<float>& m,int64_t idx,Df x){
    const int64_t p=(idx%64)*64+idx/64;
    m.SetValue(p,x.h.hi);m.SetValue(4096+p,x.h.lo);m.SetValue(8192+p,x.l.hi);m.SetValue(12288+p,x.l.lo);
}
__aicore__ inline Df QvLaneGet(LocalTensor<float>& m,int64_t base,int64_t lane){
    return Df{{m.GetValue(base+lane),m.GetValue(base+64+lane)},
              {m.GetValue(base+128+lane),m.GetValue(base+192+lane)}};
}
__aicore__ inline void QvLaneSet(LocalTensor<float>& m,int64_t base,int64_t lane,Df x){
    m.SetValue(base+lane,x.h.hi);m.SetValue(base+64+lane,x.h.lo);
    m.SetValue(base+128+lane,x.l.hi);m.SetValue(base+192+lane,x.l.lo);
}
__aicore__ inline void QvBroadcast(LocalTensor<float>& m,int64_t base,Df x){
    AscendC::Duplicate(m[base],x.h.hi,64);AscendC::Duplicate(m[base+64],x.h.lo,64);
    AscendC::Duplicate(m[base+128],x.l.hi,64);AscendC::Duplicate(m[base+192],x.l.lo,64);
}
__aicore__ inline void QvColumnRead(LocalTensor<float>& m,int64_t base,int64_t column){
    for(int64_t l=0;l<4;++l)AscendC::Muls(m[base+l*64],m[l*4096+column*64],1.0f,64);
}
__aicore__ inline void QvColumnWrite(LocalTensor<float>& m,int64_t column,int64_t base){
    for(int64_t l=0;l<4;++l)AscendC::Muls(m[l*4096+column*64],m[base+l*64],1.0f,64);
}

__aicore__ inline void M1DTridiagQVec64(const TfCtx& t, int64_t AB, int64_t AEB, int64_t DB,
                                   int64_t EB, int64_t TB, int64_t VB, int64_t n,
                                   int64_t SC1, int64_t SC1L,
                                   int64_t SC2, int64_t SC2L, LocalTensor<float>& m) {
    const int64_t V=16384,U=16640,B=16896,P=17152,R=17408,Scratch=17664;
    SetFlag<HardEvent::V_S>(EVENT_ID6); WaitFlag<HardEvent::V_S>(EVENT_ID6);
    for(int64_t i=0;i<4096;++i)QvMatrixSet(m,i,df_get(t,AB,AEB,i));

    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        Df sacc = df_mk(0.0f);
        for (int64_t i = beg; i < n; ++i) {
            Df v = QvMatrixGet(m, i * n + k);
            sacc = df_add(sacc, df_mul(v, v));
        }

        Df tsacc = df_mk(0.0f);
        for (int64_t i = beg + 1; i < n; ++i) {
            Df tv = QvMatrixGet(m, i * n + k);
            tsacc = df_add(tsacc, df_mul(tv, tv));
        }
        Df nrm = df_sqrt(sacc);
        if (df_sqrt(tsacc).h.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, QvMatrixGet(m, beg * n + k).h);
            continue;
        }
        if (nrm.h.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        Df first = QvMatrixGet(m, beg * n + k);
        const float sgn = (first.h.hi >= 0.0f) ? 1.0f : -1.0f;
        Df alpha = df_mul_f(nrm, -sgn);
        Df lead = df_sub(first, alpha);
        QvMatrixSet(m, beg * n + k, lead);
        if (lead.h.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        Df s2 = df_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            Df vv = df_div(QvMatrixGet(m, (beg + i) * n + k), lead);
            df_set(t, SC1, SC1L, i, vv);
            s2 = df_add(s2, df_mul(vv, vv));
        }
        Df beta = df_div(df_mk(2.0f), s2);
        tf_set(t, TB + k, beta.h);
        tf_set(t, EB + k + 1, alpha.h);
        for (int64_t i = 0; i < act; ++i)
            tf_set(t, VB + k * n + (beg + i), df_get(t, SC1, SC1L, i).h);
        SetFlag<HardEvent::S_V>(EVENT_ID6); WaitFlag<HardEvent::S_V>(EVENT_ID6);
        QvBroadcast(m,U,df_mk(0.0f));
        for(int64_t j=0;j<act;++j){
            QvColumnRead(m,R,beg+j);
            QvBroadcast(m,B,df_get(t,SC1,SC1L,j));
            QvMul(m,P,R,B,Scratch);
            QvAdd(m,U,U,P,Scratch);
        }
        QvBroadcast(m,B,beta);QvMul(m,U,U,B,Scratch);
        SetFlag<HardEvent::V_S>(EVENT_ID6); WaitFlag<HardEvent::V_S>(EVENT_ID6);
        for(int64_t i=0;i<act;++i)df_set(t,SC2,SC2L,i,QvLaneGet(m,U,beg+i));
        Df proj = df_mk(0.0f);
        for (int64_t i = 0; i < act; ++i)
            proj = df_add(proj, df_mul(df_get(t, SC1, SC1L, i), df_get(t, SC2, SC2L, i)));
        Df corr = df_mul(df_mul_f(beta, -0.5f), proj);
        for (int64_t i = 0; i < act; ++i)
            df_set(t, SC2, SC2L, i,
                   df_add(df_get(t, SC2, SC2L, i), df_mul(df_get(t, SC1, SC1L, i), corr)));
        for(int64_t i=0;i<64;++i){
            QvLaneSet(m,V,i,i<beg?df_mk(0.0f):df_get(t,SC1,SC1L,i-beg));
            QvLaneSet(m,U,i,i<beg?df_mk(0.0f):df_get(t,SC2,SC2L,i-beg));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID6); WaitFlag<HardEvent::S_V>(EVENT_ID6);
        for(int64_t j=0;j<act;++j){
            QvBroadcast(m,B,df_get(t,SC1,SC1L,j));QvMul(m,P,U,B,Scratch);
            QvBroadcast(m,B,df_get(t,SC2,SC2L,j));QvMul(m,R,V,B,Scratch);
            QvAdd(m,P,P,R,Scratch);QvColumnRead(m,R,beg+j);
            QvSub(m,R,R,P,Scratch);QvColumnWrite(m,beg+j,R);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID6); WaitFlag<HardEvent::V_S>(EVENT_ID6);
        QvMatrixSet(m, beg * n + k, alpha);
    }
    if (n >= 2) tf_set(t, EB + (n - 1), QvMatrixGet(m, (n - 1) * n + (n - 2)).h);
    for (int64_t i = 0; i < n; ++i)
        tf_set(t, DB + (i + 1), QvMatrixGet(m, i * n + i).h);
    for(int64_t i=0;i<4096;++i)df_set(t,AB,AEB,i,QvMatrixGet(m,i));
}


__aicore__ inline void M1DTridiagPar(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                     int64_t TB, int64_t VB, int64_t n,
                                     int64_t SC1, int64_t SC2,
                                     __gm__ float* redGm, int64_t sub, int64_t nSub) {
#define M1PV(i)        tf_get(t, SC1 + (i))
#define M1PV_SET(i, x) tf_set(t, SC1 + (i), (x))
#define M1PU(i)        tf_get(t, SC2 + (i))
#define M1PU_SET(i, x) tf_set(t, SC2 + (i), (x))
    TwoFloat vSa[26];
    TwoFloat updSa[26];
    const bool smallN = (n <= 25);
#define M1PV2(i)        (smallN ? vSa[(i)] : M1PV(i))
#define M1PV2_SET(i, x) do { if (smallN) vSa[(i)] = (x); else M1PV_SET(i, x); } while (0)
#define M1PU2(i)        (smallN ? updSa[(i)] : M1PU(i))
#define M1PU2_SET(i, x) do { if (smallN) updSa[(i)] = (x); else M1PU_SET(i, x); } while (0)
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;

        if (sub == 0) {
            TwoFloat sacc = tf_mk(0.0f);
            for (int64_t i = beg; i < n; ++i) {
                TwoFloat v = tf_get(t, AB + i * n + k);
                sacc = tf_add(sacc, tf_mul(v, v));
            }

            TwoFloat tsacc = tf_mk(0.0f);
            for (int64_t i = beg + 1; i < n; ++i) {
                TwoFloat vv = tf_get(t, AB + i * n + k);
                tsacc = tf_add(tsacc, tf_mul(vv, vv));
            }
            const bool tailZero = (tf_sqrt(tsacc).hi == 0.0f);
            TwoFloat nrm = tf_sqrt(sacc);
            bool skip = (nrm.hi == 0.0f) || tailZero;
            if (!skip) {
                TwoFloat first = tf_get(t, AB + beg * n + k);
                const float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
                TwoFloat alpha = tf_mul_f(nrm, -sgn);
                tf_set(t, AB + beg * n + k, tf_sub(first, alpha));
                TwoFloat lead = tf_get(t, AB + beg * n + k);
                if (lead.hi == 0.0f) {
                    skip = true;
                } else {
                    TwoFloat s2 = tf_mk(0.0f);
                    for (int64_t i = 0; i < act; ++i) {
                        M1PV2_SET(i, tf_div(tf_get(t, AB + (beg + i) * n + k), lead));
                        s2 = tf_add(s2, tf_mul(M1PV2(i), M1PV2(i)));
                    }
                    TwoFloat beta = tf_div(tf_mk(2.0f), s2);
                    tf_set(t, TB + k, beta);
                    tf_set(t, EB + k + 1, alpha);
                    if (!smallN) for (int64_t i = 0; i < act; ++i) tf_set(t, VB + k * n + (beg + i), M1PV2(i));
                    tf_set(t, AB + beg * n + k, alpha);
                }
            }
            if (skip) {
                tf_set(t, TB + k, tf_mk(0.0f));
                tf_set(t, EB + k + 1, tailZero ? tf_get(t, AB + beg * n + k) : tf_mk(0.0f));
            }
        }
        if (nSub > 1) EighParSync();
        const TwoFloat bta = tf_get(t, TB + k);
        if (bta.hi == 0.0f) continue;

        for (int64_t i = sub; i < act; i += nSub) {
            TwoFloat acc = tf_mk(0.0f);
            if (n > 200) {
                volatile float sum = 0.0f, correction = 0.0f;
                for (int64_t j = 0; j < act; ++j) {
                    const int64_t ia = (j <= i) ? i : j;
                    const int64_t ja = (j <= i) ? j : i;
                    const float product = tf_get(t, AB + (beg + ia) * n + (beg + ja)).hi * M1PV2(j).hi;
                    const float y = product - correction;
                    const float next = sum + y;
                    correction = (next - sum) - y;
                    sum = next;
                }
                acc = tf_sub(tf_mk(sum), tf_mk(correction));
            } else {
                for (int64_t j = 0; j < act; ++j) {
                    const int64_t ia = (j <= i) ? i : j;
                    const int64_t ja = (j <= i) ? j : i;
                    acc = tf_add(acc, tf_mul(tf_get(t, AB + (beg + ia) * n + (beg + ja)), M1PV2(j)));
                }
            }
            M1PU2_SET(i, tf_mul(acc, bta));
        }
        if (nSub > 1) EighParSync();

        {
            TwoFloat part = tf_mk(0.0f);
            for (int64_t i = sub; i < act; i += nSub) part = tf_add(part, tf_mul(M1PV2(i), M1PU2(i)));
            redGm[2 * sub]     = part.hi;
            redGm[2 * sub + 1] = part.lo;
        }
        if (nSub > 1) EighParSync();
        TwoFloat proj = tf_mk(0.0f);
        for (int64_t s = 0; s < nSub; ++s) {
            TwoFloat p; p.hi = redGm[2 * s]; p.lo = redGm[2 * s + 1];
            proj = tf_add(proj, p);
        }
        const TwoFloat corr = tf_mul(tf_mul_f(bta, -0.5f), proj);

        for (int64_t i = sub; i < act; i += nSub)
            M1PU2_SET(i, tf_add(M1PU2(i), tf_mul(M1PV2(i), corr)));
        if (nSub > 1) EighParSync();

        for (int64_t i = sub; i < act; i += nSub) {
            const TwoFloat ui = M1PU2(i);
            const TwoFloat vi = M1PV2(i);
            for (int64_t j = 0; j <= i; ++j) {
                const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                const TwoFloat vj  = M1PV2(j);
                const TwoFloat uj  = M1PU2(j);

                const TwoFloat d = (n > 200) ? tf_mk(ui.hi * vj.hi + vi.hi * uj.hi)
                                             : tf_add(tf_mul(ui, vj), tf_mul(vi, uj));
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, d));
            }
        }
        if (nSub > 1) EighParSync();
    }
    if (sub == 0) {
        if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));
        for (int64_t i = 0; i < n; ++i) tf_set(t, DB + (i + 1), tf_get(t, AB + i * n + i));
    }
#undef M1PV2
#undef M1PV2_SET
#undef M1PU2
#undef M1PU2_SET
#undef M1PV
#undef M1PV_SET
#undef M1PU
#undef M1PU_SET
}









__aicore__ inline void M1DSortZ(const TfCtx& t, int64_t DB, int64_t ZB, int64_t n) {
    for (int64_t i = 0; i < n - 1; ++i) {
        int64_t m = i;
        for (int64_t j = i + 1; j < n; ++j)
            if (tf_get(t, DB + (j + 1)).hi < tf_get(t, DB + (m + 1)).hi) m = j;
        if (m != i) {
            TwoFloat da = tf_get(t, DB + (i + 1));
            TwoFloat db = tf_get(t, DB + (m + 1));
            tf_set(t, DB + (i + 1), db); tf_set(t, DB + (m + 1), da);
            for (int64_t k = 0; k < n; ++k) {
                TwoFloat za = tf_get(t, ZB + k * n + i);
                TwoFloat zb = tf_get(t, ZB + k * n + m);
                tf_set(t, ZB + k * n + i, zb); tf_set(t, ZB + k * n + m, za);
            }
        }
    }
}



__aicore__ inline void M1DBacktransform(const TfCtx& t, int64_t ZB, int64_t VB,
                                        int64_t TB, int64_t n, LocalTensor<float>& Qout,
                                        int64_t SC3 = -1,
                                        LocalTensor<float>* xtile = nullptr) {
    if (t.ub != nullptr && SC3 < 0 && (n == 15 || n == 16) && ZB == n * n) {
        LocalTensor<float> tile = (*t.ub)[0];
        LocalTensor<float> dot = (*t.ub)[n * 16];
        for (int64_t r = 0; r < n; ++r)
            for (int64_t c = 0; c < n; ++c)
                tile.SetValue(r * 16 + c, tf_get(t, ZB + r * n + c).hi);
        SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
        for (int64_t k = n - 3; k >= 0; --k) {
            const float beta = tf_get(t, TB + k).hi;
            if (beta == 0.0f) continue;
            const int64_t beg = k + 1;
            SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
            for (int64_t c = 0; c < n; ++c) dot.SetValue(c, tile.GetValue(beg * 16 + c));
            SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
            for (int64_t r = beg + 1; r < n; ++r)
                AscendC::Axpy(dot, tile[r * 16], tf_get(t, VB + k * n + r).hi, (uint32_t)n);
            AscendC::Axpy(tile[beg * 16], dot, -beta, (uint32_t)n);
            for (int64_t r = beg + 1; r < n; ++r)
                AscendC::Axpy(tile[r * 16], dot, -beta * tf_get(t, VB + k * n + r).hi, (uint32_t)n);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
        for (int64_t r = 0; r < n; ++r)
            for (int64_t c = 0; c < n; ++c)
                Qout.SetValue(r * n + c, tile.GetValue(r * 16 + c));
        return;
    }

    // [W438-2b / W440] UB vector back-transformation for n=17..50. Row width is
    //   ks = ceil8(n); tile/dot are carved from the caller's tQb (free after 2a), so
    //   no extra UB. Math equals the scalar path column for column:
    //     pr = X[beg] + sum_{r>beg} V[k][r]*X[r]; X[beg] -= beta*pr;
    //     X[r] -= beta*V[k][r]*pr.
    //   Precision drops from double-float to f32, the same class as the existing
    //   n=15/16 vector path (12/12 on the platform).
    // [W440 audit F1] The W438 draft indexed Qout rows by r*n; when n is not a
    //   multiple of 8 that is 32 B misaligned (0x800). Everything vector now runs
    //   on the padded tile and is copied back to Qout scalar once at the end.
    // [W440 audit F2] Added V_S before every scalar read of vector-written data.
    if (t.ub != nullptr && xtile != nullptr && SC3 >= 0 && n > 16 && n <= 50) {
        const event_t evB = EVENT_ID5;
        const int64_t ks = ((n + 7) / 8) * 8;
        LocalTensor<float> tile = *xtile;
        LocalTensor<float> dot = (*xtile)[n * ks];
        for (int64_t r = 0; r < n; ++r)
            for (int64_t c = 0; c < n; ++c)
                tile.SetValue(r * ks + c, tf_get(t, ZB + r * n + c).hi);
        SetFlag<HardEvent::S_V>(evB); WaitFlag<HardEvent::S_V>(evB);
        for (int64_t k = n - 3; k >= 0; --k) {
            SetFlag<HardEvent::V_S>(evB); WaitFlag<HardEvent::V_S>(evB);
            const float beta = tf_get(t, TB + k).hi;
            if (beta == 0.0f) continue;
            const int64_t beg = k + 1;
            for (int64_t c = 0; c < n; ++c) dot.SetValue(c, tile.GetValue(beg * ks + c));
            SetFlag<HardEvent::S_V>(evB); WaitFlag<HardEvent::S_V>(evB);
            for (int64_t r = beg + 1; r < n; ++r)
                AscendC::Axpy(dot, tile[r * ks], tf_get(t, VB + k * n + r).hi, (uint32_t)n);
            AscendC::Axpy(tile[beg * ks], dot, -beta, (uint32_t)n);
            for (int64_t r = beg + 1; r < n; ++r)
                AscendC::Axpy(tile[r * ks], dot, -beta * tf_get(t, VB + k * n + r).hi, (uint32_t)n);
        }
        SetFlag<HardEvent::V_S>(evB); WaitFlag<HardEvent::V_S>(evB);
        for (int64_t r = 0; r < n; ++r)
            for (int64_t c = 0; c < n; ++c)
                Qout.SetValue(r * n + c, tile.GetValue(r * ks + c));
        return;
    }

    TwoFloat outSa[26];
    const bool oUB = (SC3 >= 0);
#define M1O(i)       (oUB ? tf_get(t, SC3 + (i)) : outSa[(i)])
#define M1O_SET(i, x) do { if (oUB) tf_set(t, SC3 + (i), (x)); else outSa[(i)] = (x); } while (0)
    for (int64_t col = 0; col < n; ++col) {
        for (int64_t r = 0; r < n; ++r) M1O_SET(r, tf_get(t, ZB + r * n + col));
        for (int64_t k = n - 3; k >= 0; --k) {
            TwoFloat bta = tf_get(t, TB + k);
            if (bta.hi == 0.0f) continue;
            const int64_t beg = k + 1;
            TwoFloat pr = M1O(beg);
            for (int64_t r = beg + 1; r < n; ++r)
                pr = tf_add(pr, tf_mul(tf_get(t, VB + k * n + r), M1O(r)));
            pr = tf_mul(pr, bta);
            M1O_SET(beg, tf_sub(M1O(beg), pr));
            for (int64_t r = beg + 1; r < n; ++r)
                M1O_SET(r, tf_sub(M1O(r), tf_mul(tf_get(t, VB + k * n + r), pr)));
        }
        for (int64_t r = 0; r < n; ++r) Qout.SetValue(r * n + col, M1O(r).hi);
    }
#undef M1O
#undef M1O_SET
}

__aicore__ inline void M1DBacktransformGm(const TfCtx& t, int64_t ZB, int64_t VB,
                                          int64_t TB, int64_t n, __gm__ float* QoutGm,
                                          LocalTensor<float>& Xub,
                                          int64_t col0 = 0, int64_t colStep = 1) {







    LocalTensor<float> szLocal = Xub;
    const TfCtx tU{&szLocal, nullptr};
#define M1O(i)       tf_get(tU, (i))
#define M1O_SET(i, x) tf_set(tU, (i), (x))


    for (int64_t col = col0; col < n; col += colStep) {
        for (int64_t r = 0; r < n; ++r) M1O_SET(r, tf_get(t, ZB + r * n + col));
        for (int64_t k = n - 3; k >= 0; --k) {
            TwoFloat bta = tf_get(t, TB + k);
            if (bta.hi == 0.0f) continue;
            const int64_t beg = k + 1;
            TwoFloat pr = M1O(beg);
            for (int64_t r = beg + 1; r < n; ++r)
                pr = tf_add(pr, tf_mul(tf_get(t, VB + k * n + r), M1O(r)));
            pr = tf_mul(pr, bta);
            M1O_SET(beg, tf_sub(M1O(beg), pr));
            for (int64_t r = beg + 1; r < n; ++r)
                M1O_SET(r, tf_sub(M1O(r), tf_mul(tf_get(t, VB + k * n + r), pr)));
        }
        for (int64_t r = 0; r < n; ++r) QoutGm[r * n + col] = M1O(r).hi;
    }
#undef M1O
#undef M1O_SET
}






















constexpr int64_t kBackW = 128;

__aicore__ inline void M1DBacktransformGmVec(const TfCtx& t, int64_t ZB, int64_t VB, int64_t TB,
                                             int64_t n, __gm__ float* QoutGm,
                                             LocalTensor<float>& tile, LocalTensor<float>& wbuf,
                                             int64_t W, int64_t col0) {
    const event_t evSV = EVENT_ID5;
    const int64_t rowPitch = ((W + 7) / 8) * 8;
    GlobalTensor<float> gQ;
    gQ.SetGlobalBuffer(QoutGm, n * n);
    for (int64_t j0 = col0; j0 < n; j0 += W) {
        const int64_t w = ((j0 + W) <= n) ? W : (n - j0);

        for (int64_t r = 0; r < n; ++r) {
            const int64_t zrow = ZB + r * n + j0;
            for (int64_t c = 0; c < w; ++c)
                tile.SetValue(r * rowPitch + c, tf_get(t, zrow + c).hi);
        }
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);




        for (int64_t k = n - 3; k >= 0; --k) {
            const float bta = tf_get(t, TB + k).hi;
            if (bta == 0.0f) continue;
            const int64_t beg = k + 1;
            SetFlag<HardEvent::V_S>(evSV);
            WaitFlag<HardEvent::V_S>(evSV);
            for (int64_t c = 0; c < w; ++c) wbuf.SetValue(c, tile.GetValue(beg * rowPitch + c));
            SetFlag<HardEvent::S_V>(evSV);
            WaitFlag<HardEvent::S_V>(evSV);
            for (int64_t r = beg + 1; r < n; ++r) {
                const float vr = tf_get(t, VB + k * n + r).hi;
                if (vr == 0.0f) continue;
                AscendC::Axpy(wbuf, tile[r * rowPitch], vr, (uint32_t)w);
            }
            AscendC::Axpy(tile[beg * rowPitch], wbuf, -bta, (uint32_t)w);
            for (int64_t r = beg + 1; r < n; ++r) {
                const float vr = tf_get(t, VB + k * n + r).hi;
                if (vr == 0.0f) continue;
                AscendC::Axpy(tile[r * rowPitch], wbuf, -bta * vr, (uint32_t)w);
            }
        }
        SetFlag<HardEvent::V_MTE3>(evSV);
        WaitFlag<HardEvent::V_MTE3>(evSV);

        for (int64_t r = 0; r < n; ++r) {
            DataCopyExtParams cp(1, (uint32_t)(w * 4), 0, 0, 0);
            DataCopyPad(gQ[r * n + j0], tile[r * rowPitch], cp);
        }
        SetFlag<HardEvent::MTE3_S>(evSV);
        WaitFlag<HardEvent::MTE3_S>(evSV);
    }
}


































__aicore__ inline float EighAbsF(float x) { return (x < 0.0f) ? -x : x; }






__aicore__ inline float EighKahanNormSq(LocalTensor<float>& Qout, int64_t n, int64_t j) {
    volatile float s = 0.0f;
    volatile float c = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = Qout.GetValue(i * n + j);
        const float p = x * x;
        const float y = p - c;
        volatile float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return (float)(s + c);
}

__aicore__ inline float EighKahanNormSqGm(__gm__ float* QoutGm, int64_t n, int64_t j) {
    volatile float s = 0.0f;
    volatile float c = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = QoutGm[i * n + j];
        const float p = x * x;
        const float y = p - c;
        volatile float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return (float)(s + c);
}

__aicore__ inline void PostMGSAndNormalizeCols(LocalTensor<float>& Qout, int64_t n) {

    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSq(Qout, n, j);
        if (normSq != normSq) continue;


        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            for (int64_t k = 0; k < j; ++k) {
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = Qout.GetValue(i * n + k) * Qout.GetValue(i * n + j);
                    const float y = p - dc;
                    volatile float t = ds + y;
                    dc = (t - ds) - y;
                    ds = t;
                }
                const float dot = (float)(ds + dc);
                if (EighAbsF(dot) > 1e-5f) {
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        Qout.SetValue(idx, Qout.GetValue(idx) - dot * Qout.GetValue(i * n + k));
                    }
                }
            }
            normSq = EighKahanNormSq(Qout, n, j);
        }


        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {
            float inv = 1.0f / SqrtScalar(normSq);
            inv = inv * (1.5f - 0.5f * normSq * inv * inv);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t idx = i * n + j;
                Qout.SetValue(idx, Qout.GetValue(idx) * inv);
            }
        }
    }
}

__aicore__ inline void PostMGSAndNormalizeColsGm(__gm__ float* QoutGm, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSqGm(QoutGm, n, j);
        if (normSq != normSq) continue;

        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            for (int64_t k = 0; k < j; ++k) {
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = QoutGm[i * n + k] * QoutGm[i * n + j];
                    const float y = p - dc;
                    volatile float t = ds + y;
                    dc = (t - ds) - y;
                    ds = t;
                }
                const float dot = (float)(ds + dc);
                if (EighAbsF(dot) > 1e-5f) {
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        QoutGm[idx] = QoutGm[idx] - dot * QoutGm[i * n + k];
                    }
                }
            }
            normSq = EighKahanNormSqGm(QoutGm, n, j);
        }

        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {
            float inv = 1.0f / SqrtScalar(normSq);
            inv = inv * (1.5f - 0.5f * normSq * inv * inv);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t idx = i * n + j;
                QoutGm[idx] = QoutGm[idx] * inv;
            }
        }
    }
}






__aicore__ inline void M1DSolve(const TfCtx& t, int64_t AB, int64_t ZB, int64_t VB,
                                int64_t DB, int64_t EB, int64_t TB, int64_t CB, int64_t SB,
                                int64_t n, LocalTensor<float>& Wout, LocalTensor<float>& Qout) {
    M1DTridiag(t, AB, DB, EB, TB, VB, n);
    M1DDsteqr(t, ZB, DB, EB, CB, SB, n, n);
    M1DSortZ(t, DB, ZB, n);
    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    M1DBacktransform(t, ZB, VB, TB, n, Qout);
}






__aicore__ inline void M1DScaleAndDlaed0(const TfCtx& t,
                                         LocalTensor<float>* gtile, LocalTensor<float>* gacc,
                                         int64_t rootN,
                                         LocalTensor<int32_t>& it, int64_t n,
                                         int64_t DB, int64_t EB, int64_t ZB, int64_t QL, int64_t TMP,
                                         int64_t DLM, int64_t WB, int64_t Z1, int64_t S,
                                         int64_t IW, int64_t IQ, int64_t IX, int64_t IC, int64_t IP, int64_t CT,
                                         int64_t CB, int64_t SBt, LocalTensor<float>* gsec) {
    TwoFloat org = tf_mk(0.0f);
    for (int64_t i = 1; i <= n; ++i) {
        const TwoFloat ad = tf_abs2(tf_get(t, DB + i));
        if (ad.hi > org.hi || (ad.hi == org.hi && ad.lo > org.lo)) org = ad;
        if (i < n) {
            const TwoFloat ae = tf_abs2(tf_get(t, EB + i));
            if (ae.hi > org.hi || (ae.hi == org.hi && ae.lo > org.lo)) org = ae;
        }
    }
    if (org.hi > 0.0f) {
        for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_div(tf_get(t, DB + i), org));
        for (int64_t i = 1; i < n; ++i)  tf_set(t, EB + i, tf_div(tf_get(t, EB + i), org));
    }
    M1DDlaed0(t, gtile, gacc, rootN, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,
              it, IW, it, IQ, it, IX, it, IC, it, IP, it, CT, CB, SBt, gsec);
    if (org.hi > 0.0f) {
        for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_mul(tf_get(t, DB + i), org));
    }
}

__aicore__ inline void M1DSolve2(const TfCtx& t, LocalTensor<int32_t>& it, int64_t n,
                                 int64_t AB, int64_t ZB, int64_t VB, int64_t DB, int64_t EB, int64_t TB2,
                                 int64_t CB, int64_t SBt, int64_t QL, int64_t TMP, int64_t DLM, int64_t WB,
                                 int64_t Z1, int64_t S, int64_t SC1, int64_t SC2, int64_t SC3,
                                 int64_t IW, int64_t IQ, int64_t IX, int64_t IC, int64_t IP, int64_t CT,
                                 LocalTensor<float>& Wout, LocalTensor<float>& Qout,
                                 LocalTensor<float>* gtile = nullptr,
                                 LocalTensor<float>* gacc = nullptr, int64_t rootN = 0) {
    const int64_t kcS = ((n + 7) / 8) * 8;
    // [W438-2c] n<=50 vector tridiagonalisation: both hi/lo planes (n*kcS each) come
    //   from tQb; v/u/acc borrow the first 3*kcS of Qout (Q is not written before
    //   PostMGS). Falls back to scalar M1DTridiag if the buffer is too small.
    if (kUbVecTridiag && gtile != nullptr && 2 * n * kcS + kcS <= gtile->GetSize()) {
        M1DTriagUbF32(t, AB, DB, EB, TB2, VB, n, kcS, *gtile, Qout);
    } else {
        M1DTridiag(t, AB, DB, EB, TB2, VB, n, SC1, SC2);
    }
    M1DScaleAndDlaed0(t, gtile, gacc, rootN, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,
                      IW, IQ, IX, IC, IP, CT, CB, SBt, nullptr);
    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    M1DBacktransform(t, ZB, VB, TB2, n, Qout, SC3, (kUbVecBack ? gtile : nullptr));
}




















__aicore__ inline void M1DBacktransformVec(const TfCtx& t, int64_t ZB, int64_t VB, int64_t TB,
                                           int64_t n, __gm__ float* QoutGm,
                                           LocalTensor<float>& Qub,
                                           LocalTensor<float>& uSz,
                                           LocalTensor<float>& uSv,
                                           int64_t RB) {
    const event_t eDma = EVENT_ID4;
    const event_t eOut = EVENT_ID5;
    const int64_t n2 = n * n;
    const int64_t chunk = 8192;
    DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);

    GlobalTensor<float> gZB, gVB, gQ;
    gZB.SetGlobalBuffer(t.gm + 2 * ZB, 2 * n * n);
    gVB.SetGlobalBuffer(t.gm + 2 * VB, 2 * n * n);
    gQ.SetGlobalBuffer(QoutGm, n * n);


    for (int64_t r0 = 0; r0 < n; r0 += RB) {
        const int64_t rr = ((r0 + RB) <= n) ? RB : (n - r0);
        SetFlag<HardEvent::S_MTE2>(eDma);
        WaitFlag<HardEvent::S_MTE2>(eDma);
        DataCopyExtParams cp(1, (uint32_t)(rr * 2 * n * 4), 0, 0, 0);
        DataCopyPad(uSz, gZB[r0 * 2 * n], cp, pad);
        SetFlag<HardEvent::MTE2_S>(eDma);
        WaitFlag<HardEvent::MTE2_S>(eDma);
        for (int64_t r = 0; r < rr; ++r) {
            for (int64_t c = 0; c < n; ++c) {
                Qub.SetValue((r0 + r) * n + c, uSz.GetValue(r * 2 * n + 2 * c));
            }
        }
    }
    SetFlag<HardEvent::S_V>(eOut);
    WaitFlag<HardEvent::S_V>(eOut);


    for (int64_t k = n - 3; k >= 0; --k) {
        const float bta = t.gm[2 * (TB + k)];
        if (bta == 0.0f) continue;
        const int64_t beg = k + 1;
        SetFlag<HardEvent::S_MTE2>(eDma);
        WaitFlag<HardEvent::S_MTE2>(eDma);
        DataCopyExtParams cpv(1, (uint32_t)(2 * n * 4), 0, 0, 0);
        DataCopyPad(uSv, gVB[k * 2 * n], cpv, pad);
        SetFlag<HardEvent::MTE2_S>(eDma);
        WaitFlag<HardEvent::MTE2_S>(eDma);


        for (int64_t r = beg + 1; r < n; ++r) {
            const float vr = uSv.GetValue(2 * r);
            if (vr == 0.0f) continue;
            AscendC::Axpy(Qub[beg * n], Qub[r * n], vr, (int32_t)n);
        }

        for (int64_t r = beg + 1; r < n; ++r) {
            const float vr = uSv.GetValue(2 * r);
            if (vr == 0.0f) continue;
            AscendC::Axpy(Qub[r * n], Qub[beg * n], -bta * vr, (int32_t)n);
        }

        AscendC::Axpy(Qub[beg * n], Qub[beg * n], -bta, (int32_t)n);
    }


    SetFlag<HardEvent::V_MTE3>(eOut);
    WaitFlag<HardEvent::V_MTE3>(eOut);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpO(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(gQ[off], Qub[off], cpO);
    }
    SetFlag<HardEvent::MTE3_S>(eDma);
    WaitFlag<HardEvent::MTE3_S>(eDma);
    SetFlag<HardEvent::S_MTE2>(eDma);
    WaitFlag<HardEvent::S_MTE2>(eDma);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpI(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(Qub[off], gQ[off], cpI, pad);
    }
    SetFlag<HardEvent::MTE2_S>(eDma);
    WaitFlag<HardEvent::MTE2_S>(eDma);


    PostMGSAndNormalizeCols(Qub, n);


    SetFlag<HardEvent::S_MTE3>(eDma);
    WaitFlag<HardEvent::S_MTE3>(eDma);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpO(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(gQ[off], Qub[off], cpO);
    }
}


__aicore__ inline int64_t M1DSturmCountQ(const TfCtx& t, int64_t DH, int64_t DL,
                                       int64_t EH, int64_t EL, int64_t n, Df x) {
    int64_t count = 0;
    Df q = df_sub(df_get(t, DH, DL, 0), x);
    for (int64_t i = 0; i < n; ++i) {

        if (tf_abs(q.h) < 1.0e-30f) q = df_mk(-1.0e-30f);
        if (q.h.hi < 0.0f) ++count;
        if (i + 1 < n) {
            const Df e = df_get(t, EH, EL, i);
            q = df_sub(df_sub(df_get(t, DH, DL, i + 1), x), df_mul(df_div(e, q), e));
        }
    }
    return count;
}

__aicore__ inline void M1DRefineSmallQ(const TfCtx& t, int64_t AB, int64_t AEB,
                                      int64_t DB, int64_t DH, int64_t DL,
                                      int64_t EH, int64_t EL, int64_t n) {
    float scale = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float d = tf_abs(tf_get(t, AB + i * n + i));
        if (d > scale) scale = d;
        if (i + 1 < n) {
            const float e = tf_abs(tf_get(t, AB + (i + 1) * n + i));
            if (e > scale) scale = e;
        }
    }
    if (scale == 0.0f) return;
    const Df norm = df_mk(scale);
    for (int64_t i = 0; i < n; ++i) {
        df_set(t, DH, DL, i, df_div(df_get(t, AB, AEB, i * n + i), norm));
        if (i + 1 < n)
            df_set(t, EH, EL, i, df_div(df_get(t, AB, AEB, (i + 1) * n + i), norm));
    }
    for (int64_t j = 1; j <= n; ++j) {
        if (tf_abs(tf_get(t, DB + j)) > scale * 1.0e-4f) continue;

        Df lower = df_mk(-4.0f), upper = df_mk(4.0f);
        for (int64_t it = 0; it < 80; ++it) {
            const Df mid = df_mul_f(df_add(lower, upper), 0.5f);
            if (M1DSturmCountQ(t, DH, DL, EH, EL, n, mid) < j) lower = mid;
            else upper = mid;
        }
        const Df value = df_mul(df_mul_f(df_add(lower, upper), 0.5f), norm);
        tf_set(t, DB + j, value.h);
    }
}



__aicore__ inline void M1DTridiagBulkF32(const TfCtx& t, int64_t AB,
                                       int64_t DB, int64_t EB, int64_t TB, int64_t VB,
                                       int64_t n, const __gm__ float* original, uint32_t uplo,
                                       LocalTensor<float>& tile, LocalTensor<float>& vectors, LocalTensor<float>& acc) {
    const event_t ev = EVENT_ID7;
    __gm__ float* const af = t.gm + 2 * AB;

    GlobalTensor<float> gm;
    gm.SetGlobalBuffer(af, n * n);
    LocalTensor<float> v = vectors;
    LocalTensor<float> u = vectors[n];
    // [W439] column cache: accNext[i] = hi(i,k+1) + lo(i,k+1), captured by pass C.
    LocalTensor<float> accNext = vectors[2 * n];
    const int64_t rowsPerTile = 64;

    __gm__ float* const afLo = af + n * n;
    GlobalTensor<float> gmLo;
    gmLo.SetGlobalBuffer(afLo, n * n);
    LocalTensor<float> tileLo = tile[rowsPerTile * n];
    for (int64_t r0 = 0; r0 < n; r0 += rowsPerTile) {
        const int64_t rows = (n - r0 < rowsPerTile) ? n - r0 : rowsPerTile;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < n; ++j) {
                const int64_t i = r0 + r;
                const float x = uplo == 0
                    ? (i >= j ? original[i * n + j] : original[j * n + i])
                    : (i <= j ? original[i * n + j] : original[j * n + i]);
                tile.SetValue(r * n + j, x);
            }
        DataCopyExtParams cp(1, static_cast<uint32_t>(rows * n * 4), 0, 0, 0);
        SetFlag<HardEvent::S_MTE3>(ev); WaitFlag<HardEvent::S_MTE3>(ev);
        DataCopyPad(gm[r0 * n], tile, cp);
        SetFlag<HardEvent::MTE3_S>(ev); WaitFlag<HardEvent::MTE3_S>(ev);

        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < n; ++j) tile.SetValue(r * n + j, 0.0f);
        SetFlag<HardEvent::S_MTE3>(ev); WaitFlag<HardEvent::S_MTE3>(ev);
        DataCopyPad(gmLo[r0 * n], tile, cp);
        SetFlag<HardEvent::MTE3_S>(ev); WaitFlag<HardEvent::MTE3_S>(ev);
    }
    // [W439] pass A (read column k back from GM: 2 tile copies per tile) is redundant
    // from k >= 1 on: pass C of step k-1 has just written that very column of BOTH
    // planes and caches hi + lo (same pair, same add order) into accNext[n].
    // needPassA stays true for k == 0 and is restored after every `continue`
    // (tailNorm == 0 / norm == 0), where B and C did not run and the column is stale.
    bool needPassA = true;
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        if (needPassA) {
            for (int64_t r0 = beg; r0 < n; r0 += rowsPerTile) {
                const int64_t rows = (n - r0 < rowsPerTile) ? n - r0 : rowsPerTile;
                DataCopyExtParams cp(1, static_cast<uint32_t>(rows * n * 4), 0, 0, 0);
                SetFlag<HardEvent::S_MTE2>(ev); WaitFlag<HardEvent::S_MTE2>(ev);
                DataCopyPad(tile, gm[r0 * n], cp, DataCopyPadExtParams<float>());
                SetFlag<HardEvent::MTE2_S>(ev); WaitFlag<HardEvent::MTE2_S>(ev);
                for (int64_t r = 0; r < rows; ++r) accNext.SetValue(r0 + r, tile.GetValue(r * n + k));

                SetFlag<HardEvent::S_MTE2>(ev); WaitFlag<HardEvent::S_MTE2>(ev);
                DataCopyPad(tile, gmLo[r0 * n], cp, DataCopyPadExtParams<float>());
                SetFlag<HardEvent::MTE2_S>(ev); WaitFlag<HardEvent::MTE2_S>(ev);
                for (int64_t r = 0; r < rows; ++r)
                    accNext.SetValue(r0 + r, accNext.GetValue(r0 + r) + tile.GetValue(r * n + k));
            }
        }
        volatile float sum = 0.0f, correction = 0.0f;
        for (int64_t i = beg; i < n; ++i) {
            const float x = accNext.GetValue(i);
            const float y = x * x - correction;
            const float next = sum + y;
            correction = (next - sum) - y; sum = next;
        }

        volatile float tsum = 0.0f, tcorr = 0.0f;
        for (int64_t i = beg + 1; i < n; ++i) {
            const float xx = accNext.GetValue(i);
            const float yy = xx * xx - tcorr;
            const float nn = tsum + yy;
            tcorr = (nn - tsum) - yy; tsum = nn;
        }
        const float tailNorm = SqrtScalar(tsum - tcorr);
        const float norm = SqrtScalar(sum - correction);
        const float first = accNext.GetValue(beg);
        if (tailNorm == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, tf_mk(first));
            needPassA = true;   // [W439] B/C did not run -> column k+1 was never written
            continue;
        }
        if (norm == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, tf_mk(0.0f));
            needPassA = true;   // [W439] ditto
            continue;
        }
        const float alpha = first >= 0.0f ? -norm : norm;
        const float lead = first - alpha;
        sum = 0.0f; correction = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float x = i < beg ? 0.0f : (i == beg ? 1.0f : accNext.GetValue(i) / lead);
            v.SetValue(i, x); acc.SetValue(i, 0.0f);
            if (i >= beg) {
                tf_set(t, VB + k * n + i, tf_mk(x));
                const float y = x * x - correction;
                const float next = sum + y;
                correction = (next - sum) - y; sum = next;
            }
        }
        const float beta = 2.0f / (sum - correction);
        tf_set(t, TB + k, tf_mk(beta));
        tf_set(t, EB + k + 1, tf_mk(alpha));

        SetFlag<HardEvent::S_V>(ev); WaitFlag<HardEvent::S_V>(ev);
        SetFlag<HardEvent::S_MTE2>(ev); WaitFlag<HardEvent::S_MTE2>(ev);
        for (int64_t r0 = beg; r0 < n; r0 += rowsPerTile) {
            const int64_t rows = (n - r0 < rowsPerTile) ? n - r0 : rowsPerTile;
            DataCopyExtParams cp(1, static_cast<uint32_t>(rows * n * 4), 0, 0, 0);
            DataCopyPad(tile, gm[r0 * n], cp, DataCopyPadExtParams<float>());
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
            for (int64_t r = 0; r < rows; ++r)
                AscendC::Axpy(acc, tile[r * n], v.GetValue(r0 + r), static_cast<uint32_t>(n));

            SetFlag<HardEvent::V_MTE2>(ev); WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopyPad(tile, gmLo[r0 * n], cp, DataCopyPadExtParams<float>());
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
            for (int64_t r = 0; r < rows; ++r)
                AscendC::Axpy(acc, tile[r * n], v.GetValue(r0 + r), static_cast<uint32_t>(n));
            SetFlag<HardEvent::V_MTE2>(ev); WaitFlag<HardEvent::V_MTE2>(ev);
        }
        SetFlag<HardEvent::V_S>(ev); WaitFlag<HardEvent::V_S>(ev);
        sum = 0.0f; correction = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float x = i < beg ? 0.0f : beta * acc.GetValue(i);
            u.SetValue(i, x);
            if (i >= beg) {
                const float y = v.GetValue(i) * x - correction;
                const float next = sum + y;
                correction = (next - sum) - y; sum = next;
            }
        }
        const float corr = -0.5f * beta * (sum - correction);
        SetFlag<HardEvent::S_V>(ev); WaitFlag<HardEvent::S_V>(ev);
        AscendC::Axpy(u, v, corr, static_cast<uint32_t>(n));
        SetFlag<HardEvent::V_S>(ev); WaitFlag<HardEvent::V_S>(ev);
        for (int64_t r0 = beg; r0 < n; r0 += rowsPerTile) {
            const int64_t rows = (n - r0 < rowsPerTile) ? n - r0 : rowsPerTile;
            DataCopyExtParams cp(1, static_cast<uint32_t>(rows * n * 4), 0, 0, 0);
            DataCopyPad(tile, gm[r0 * n], cp, DataCopyPadExtParams<float>());
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);

            DataCopyPad(tileLo, gmLo[r0 * n], cp, DataCopyPadExtParams<float>());
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
            for (int64_t r = 0; r < rows; ++r) {
                LocalTensor<float> row = tile[r * n];
                LocalTensor<float> rowLo = tileLo[r * n];
                AscendC::Muls(acc, row, 1.0f, static_cast<uint32_t>(n));
                AscendC::Axpy(row, v, -u.GetValue(r0 + r), static_cast<uint32_t>(n));
                AscendC::Axpy(row, u, -v.GetValue(r0 + r), static_cast<uint32_t>(n));
                AscendC::Axpy(acc, row, -1.0f, static_cast<uint32_t>(n));
                AscendC::Axpy(acc, v, -u.GetValue(r0 + r), static_cast<uint32_t>(n));
                AscendC::Axpy(acc, u, -v.GetValue(r0 + r), static_cast<uint32_t>(n));
                AscendC::Axpy(rowLo, acc, 1.0f, static_cast<uint32_t>(n));
            }
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopyPad(gm[r0 * n], tile, cp);
            DataCopyPad(gmLo[r0 * n], tileLo, cp);
            SetFlag<HardEvent::MTE3_S>(ev); WaitFlag<HardEvent::MTE3_S>(ev);
            // [W439] cache column k+1 for the next step's pass A replacement.
            // tile/tileLo still hold exactly what was just copied out, so this is the
            // same (hi, lo) pair read in the same order that pass A would have used.
            SetFlag<HardEvent::V_S>(ev); WaitFlag<HardEvent::V_S>(ev);
            for (int64_t r = 0; r < rows; ++r)
                accNext.SetValue(r0 + r, tile.GetValue(r * n + k + 1) + tileLo.GetValue(r * n + k + 1));
            SetFlag<HardEvent::S_MTE2>(ev); WaitFlag<HardEvent::S_MTE2>(ev);
        }
        needPassA = false;   // [W439] column k+1 of both planes is now in accNext
    }
    for (int64_t r0 = 0; r0 < n; r0 += rowsPerTile) {
        const int64_t rows = (n - r0 < rowsPerTile) ? n - r0 : rowsPerTile;
        DataCopyExtParams cp(1, static_cast<uint32_t>(rows * n * 4), 0, 0, 0);
        SetFlag<HardEvent::S_MTE2>(ev); WaitFlag<HardEvent::S_MTE2>(ev);
        DataCopyPad(tile, gm[r0 * n], cp, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_S>(ev); WaitFlag<HardEvent::MTE2_S>(ev);
        DataCopyPad(tileLo, gmLo[r0 * n], cp, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_S>(ev); WaitFlag<HardEvent::MTE2_S>(ev);
        for (int64_t r = 0; r < rows; ++r)
            tf_set(t, DB + r0 + r + 1, tf_mk(tile.GetValue(r * n + r0 + r) + tileLo.GetValue(r * n + r0 + r)));
        if (r0 + rows == n)
            tf_set(t, EB + n - 1, tf_mk(tile.GetValue((rows - 1) * n + n - 2)
                                     + tileLo.GetValue((rows - 1) * n + n - 2)));
    }
}

__aicore__ inline int32_t M1DSolve2Gm(const TfCtx& t, LocalTensor<int32_t>& it, int64_t n,
                                   int64_t AB, int64_t ZB, int64_t VB, int64_t DB, int64_t EB, int64_t TB2,
                                   int64_t CB, int64_t SBt, int64_t QL, int64_t TMP, int64_t DLM, int64_t WB,
                                   int64_t Z1, int64_t S, int64_t SC1, int64_t SC2, int64_t SC3,
                                   int64_t IW, int64_t IQ, int64_t IX, int64_t IC, int64_t IP, int64_t CT,
                                   LocalTensor<float>& Wout, __gm__ float* QoutGm,
                                   LocalTensor<float>& Qub, LocalTensor<float>& uSz, LocalTensor<float>& vectorAcc,
                                   LocalTensor<float>& uSv, int64_t RB,
                                   __gm__ float* redGm, const __gm__ float* original, uint32_t uplo, LocalTensor<float>* gsec, int64_t sub = 0, int64_t nSub = 1) {




    if (n > 50 && n <= 64) {

        const int64_t AEB = EighGmTfSlots(n) - (n * n + 2 * (n + 2));
        const int64_t SC1L = AEB + n * n;
        const int64_t SC2L = SC1L + n + 2;
        volatile float sourceValue = tf_get(t, AB).hi;
        const float zeroValue = sourceValue - sourceValue;
        const TwoFloat zeroPair{zeroValue, zeroValue};
        for (int64_t i = 0; i < n * n + 2 * (n + 2); ++i) {
            tf_set(t, AEB + i, zeroPair);
            if (i < n * n) tf_set(t, ZB + i, zeroPair);
        }
        if (n == 64 && nSub == 1) M1DTridiagBulkF32(t, AB, DB, EB, TB2, VB, n, original, uplo, Qub, uSz, vectorAcc);   // [W428] n=64 -> vectorised bulk
        else if(n==64)M1DTridiagQVec64(t, AB, AEB, DB, EB, TB2, VB, n, SC1, SC1L, SC2, SC2L, Qub);
        else M1DTridiagQ(t, AB, AEB, DB, EB, TB2, VB, n, SC1, SC1L, SC2, SC2L);
    } else if (n >= 128 && nSub == 1) {
        M1DTridiagBulkF32(t, AB, DB, EB, TB2, VB, n, original, uplo, Qub, uSz, vectorAcc);
    } else {
        M1DTridiagPar(t, AB, DB, EB, TB2, VB, n, SC1, SC2, redGm, sub, nSub);
    }
    if (sub == 0) {
        M1DScaleAndDlaed0(t, &Qub, &uSv, n, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,
                          IW, IQ, IX, IC, IP, CT, CB, SBt, gsec);
        if (n > 50 && n <= 64) {
            const int64_t AEB = EighGmTfSlots(n) - (n * n + 2 * (n + 2));
            M1DRefineSmallQ(t, AB, AEB, DB, SC1, AEB + n * n,
                           SC2, AEB + n * n + n + 2, n);
        }
        for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    }
    if (nSub > 1) EighParSync();






    (void)Qub; (void)SC3; (void)uSv; (void)RB;
    if (n > 50 && nSub == 1) {

        const int64_t kBW = ((n < kBackW) ? n : kBackW);
        M1DBacktransformGmVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSv, kBW, sub);
    } else {
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz, sub, nSub);
    }
    if (nSub > 1) EighParSync();
    if (sub == 0) PostMGSAndNormalizeColsGm(QoutGm, n);
    if (nSub > 1) EighParSync();

    return 1;
}


__aicore__ inline void M1DExactSmallRowMode(const __gm__ float* input,
                                          const __gm__ float* vectors,
                                          LocalTensor<float>& values,
                                          int64_t n, uint32_t uplo) {
    if (n <= 50 || n > 256) return;
    float largest = 0.0f, nearest = 3.402823466e38f;
    int64_t column = 0;
    for (int64_t j = 0; j < n; ++j) {
        const float x = values.GetValue(j);
        const float ax = x < 0.0f ? -x : x;
        if (!(ax <= 3.402823466e38f)) return;
        if (ax > largest) largest = ax;
        if (ax < nearest) { nearest = ax; column = j; }
    }
    if (largest <= 1.0e6f || (nearest == 0.0f && n <= 200) ||
        nearest > largest * (n > 200 ? 1.0e-4f : 1.0e-6f)) return;
    float sum = 0.0f, norm = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = vectors[i * n + column];
        sum += x; norm += x * x;
    }
    if (!(norm > 0.5f && norm < 1.5f && sum * sum >= (1.0f - 1.0e-5f) * n * norm)) return;
    float maximum = 0.0f, minimum = 3.402823466e38f;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            const float x = (uplo == 0)
                ? (i >= j ? input[i * n + j] : input[j * n + i])
                : (i <= j ? input[i * n + j] : input[j * n + i]);
            const float ax = x < 0.0f ? -x : x;
            if (!(ax <= 3.402823466e38f)) return;
            if (ax > maximum) maximum = ax;
            if (ax != 0.0f && ax < minimum) minimum = ax;
        }

    if (maximum < 1.0e6f || minimum < maximum * (1.0f / 256.0f)) return;
    float down = 1.0f;
    while (maximum > 1.0f) { maximum *= 0.5f; down *= 0.5f; }
    if (down < 1.17549435e-38f) return;

    TwoFloat common = tf_mk(0.0f);
    for (int64_t i = 0; i < n; ++i) {
        TwoFloat row = tf_mk(0.0f);
        for (int64_t j = 0; j < n; ++j) {
            const float x = (uplo == 0)
                ? (i >= j ? input[i * n + j] : input[j * n + i])
                : (i <= j ? input[i * n + j] : input[j * n + i]);
            row = tf_add_f(row, x * down);
        }
        if (i == 0) common = row;
        else if (row.hi != common.hi || row.lo != common.lo) return;
    }
    if (n <= 200 && (common.hi != 0.0f || common.lo != 0.0f)) return;
    const float value = common.hi / down + common.lo / down;
    const float av = value < 0.0f ? -value : value;
    if (!(av <= 3.402823466e38f)) return;
    if ((column > 0 && value < values.GetValue(column - 1)) ||
        (column + 1 < n && value > values.GetValue(column + 1))) return;
    values.SetValue(column, value);
}

}

template <typename DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                GM_ADDR workspace, uint32_t length) {
        Agm = A; w = eigenvalues; V = eigenvectors; workspace_ = workspace; len = length;





    }

    __aicore__ inline void SetTiling(const LinalgEighTilingData& td) { td_ = td; }
    __aicore__ inline void Process();
private:
    GM_ADDR Agm; GM_ADDR w; GM_ADDR V; GM_ADDR workspace_; uint32_t len;
    LinalgEighTilingData td_;
};

template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, workspace, tiling_data.length);
    op.SetTiling(tiling_data);
    op.Process();
}

template <typename DT_A>
__aicore__ inline void KernelLinalgEigh<DT_A>::Process() {

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const LinalgEighTilingData& tilingData = td_;
    const int64_t n = tilingData.n;
    const int64_t stride = tilingData.strideN;
    const int64_t batch = tilingData.batch;
    const uint32_t uplo = tilingData.uplo;
    const int64_t maxSweeps = tilingData.maxSweeps;
    const float tol = tilingData.tol;

    const int64_t blkIdx = GetBlockIdx();
    const int64_t blkNum = GetBlockNum();








    const int64_t m1Floats = (n <= 25) ? (6 * n * n + 10 * n + 16)
                                      : (n <= 50) ? (12 * n * n + 24 * n + 208)
                                                  : 8;
    const int64_t aUbFloats = (n <= 50) ? (n * n) : n;
    const int64_t qUbFloats = (n <= 50) ? (n * n) : n;
    const int64_t iFloats   = (n <= 256) ? (6 * (n + 8)) : 8;
    const int64_t RBv      = 4;

    const int64_t kBW = ((n < kBackW) ? n : kBackW);

    // [W438-2a] n<=50 now gets a real dlaed3 GEMM tile (it used to get an 8-float
    //   dummy, so M1DDlaed3's gtile/gacc gate never opened and n=50 fell back to the
    //   scalar gather). bt needs n23*kcS <= n*ceil8(n), ac needs kcS <= ceil8(n).
    // [W440 audit F3] The same tQb also holds 2c's hi/lo planes (n*kcS each) and 2b's
    //   tile+dot, hence 2*n*kcS50 + kcS50 (n=50: 5 656 floats = 22 624 B; total UB
    //   170 512 B, 17 904 B left). qbFloats for n=64/128/200/256 is unchanged.
    const int64_t kcS50    = ((n + 7) / 8) * 8;
    const int64_t qbFloats = (n == 64) ? 23680
                                       : (n <= 50) ? (n * kcS50 * (kUbVecTridiag ? 2 : 1) + kcS50)
                                                   : (n * ((kBW + 7) / 8) * 8);
    // [W439] 2n -> 3n: accNext[n] (= vectors[2n]) caches the next pass-A column;
    // n=256 costs +1 024 B out of the 29 280 B of remaining UB, and secFits
    // (n >= 128 secular tile) still holds at n = 128/200/256 -- see make_w439.py.
    const int64_t szFloats = 3 * n;
    const int64_t svFloats = (n <= 50) ? 8 : (((kBW + 7) / 8) * 8);
    // [W434] = W392's summed-secular tile on w432's budget.
    //   plane stride SP = ((n+9)/8)*8 floats (32 B aligned); layout:
    //   hi[0,SP) lo[SP,2SP) pole.hi[2SP,3SP) pole.lo[3SP,4SP)
    //   scratch[4SP, 4SP+38*64)  zHi[4SP+38*64, +SP)  zLo[+SP, +SP)
    //   => 6*SP + 38*64 floats.  n<128 never takes the cached-secular path -> 8.
    //   n=256: +16064 B over the 143072 B base, 29280 B (15.5%) of UB left.
    const int64_t secPlane  = ((n + 9) / 8) * 8;
    // [W436] n < 128 keeps the scalar path: an 8-float dummy tile, no mirror.
    // [W447] the same tile also carries the laed4 batch planes:
    //   [0, k*nb) dLo  [k*nb, 2*k*nb) dHi  [2*k*nb, +(kLbSlots)*nb) lane state / scratch
    // sized for the largest merge the batch may take (kLaed4BatchK), kLaed4BatchN lanes.
    // The two users are never live together (dvInit re-initialises the dv planes per
    // column, the batch rebuilds its own per block), so the tile is the max, not the sum.
    const int64_t lbKmax    = (n < kLaed4BatchK) ? n : kLaed4BatchK;
    const int64_t lbWant    = (kLaed4Batch && lbKmax >= kLaed4BatchMinK && n <= 256)
                              ? ((2 * lbKmax + kLbSlots) * kLaed4BatchN) : 0;
    const int64_t secWantDv = (n < 128) ? 0 : (6 * secPlane + kSecPlanes * kSecChunk);
    const int64_t secMax    = (secWantDv > lbWant) ? secWantDv : lbWant;
    const int64_t secWant   = (secMax > 8) ? secMax : 8;
    const int64_t secBaseB  = (aUbFloats + qUbFloats + n + m1Floats + qbFloats
                               + szFloats + svFloats) * 4 + iFloats * 4;
    const int64_t secAddB   = ((secWantDv > 8) ? secWantDv : 8) * 4
                              - (4 * secPlane + 14 * kDvChunk) * 4;
    const int64_t secRoomB  = (int64_t)EIGH_UB_USABLE - secBaseB;
    // [W436] gate on the ROOT size n, not on the merge size k: at n >= 128 the
    // large merges amortise the ~300-op chunk body, and every small merge inside a
    // big problem still wins; at n <= 64 it is a net loss on the device.
    const bool    secFits   = (n >= 128) && (n <= 256) &&
        (secBaseB + secWant * 4 <= (int64_t)EIGH_UB_USABLE) && (4 * secAddB <= secRoomB);
    // [W447] the batch tile is independent of the w436 "n >= 128 only" policy: it is
    // sized for merges of at most kLaed4BatchK poles, so it fits at every n (see A3).
    const bool    lbFits    = (lbWant > 0) &&
        (secBaseB + lbWant * 4 <= (int64_t)EIGH_UB_USABLE);
    const int64_t secFloats = (secFits || lbFits) ? secWant : 8;   // 8 => both off
    if (n > 256 || ((aUbFloats + qUbFloats + n + m1Floats + qbFloats + szFloats + svFloats + secFloats) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {
        return;
    }






    if (n > 256) {

        return;
    }
    (void)stride;
    (void)maxSweeps;
    (void)tol;

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    if (n > 50 && GetSubBlockNum() <= 1) {
        return;
    }
    if (n > 50 && blkIdx >= blkNum) {
        return;
    }
#endif








    const bool parOk = false;
    const int64_t nSub        = parOk ? (blkNum / batch) : 1;
    const int64_t sub         = parOk ? (blkIdx / batch) : 0;
    const int64_t batchStart  = parOk ? (blkIdx % batch) : blkIdx;
    const int64_t batchStride = parOk ? batch : blkNum;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tQb, tSz, tSv, tSec;
    pipe.InitBuffer(tA, aUbFloats * sizeof(float));
    pipe.InitBuffer(tQ, qUbFloats * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));
    pipe.InitBuffer(tM1, m1Floats * sizeof(float));
    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));
    pipe.InitBuffer(tQb, qbFloats * sizeof(float));
    pipe.InitBuffer(tSz, szFloats * sizeof(float));
    pipe.InitBuffer(tSv, svFloats * sizeof(float));
    pipe.InitBuffer(tSec, secFloats * sizeof(float));
    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();
    LocalTensor<float> tQbV = tQb.Get<float>();
    LocalTensor<float> tSzV = tSz.Get<float>();
    LocalTensor<float> tSvV = tSv.Get<float>();
    LocalTensor<float> tSecV = tSec.Get<float>();
    LocalTensor<float>* const gsec = (secFits || lbFits) ? &tSecV : nullptr;

    const event_t evt0 = EVENT_ID0;
    const event_t evt1 = EVENT_ID1;
    const event_t evS2  = EVENT_ID2;
    const event_t ev3S  = EVENT_ID3;

    bool firstIter = true;
    for (int64_t b = batchStart; b < batch; b += batchStride) {
        if (!firstIter) {
            if (n <= 50) {
                WaitFlag<HardEvent::S_MTE2>(evS2);
            }
            WaitFlag<HardEvent::MTE3_S>(ev3S);
        }
        GlobalTensor<float> gA, gW, gV;
        gA.SetGlobalBuffer((__gm__ float*)Agm + b * n * n, n * n);
        gW.SetGlobalBuffer((__gm__ float*)w + b * n, n);
        gV.SetGlobalBuffer((__gm__ float*)V + b * n * n, n * n);

        if (n <= 50) {

            {
                DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
                DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
                DataCopyPad(A, gA, cpIn, pad);
                SetFlag<HardEvent::MTE2_S>(evt0);
                WaitFlag<HardEvent::MTE2_S>(evt0);
            }


            if (uplo == 0) {
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = i + 1; j < n; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            } else {
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < i; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            }


            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                    Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);

            if (n <= 25) {
                LocalTensor<float> tM = tM1.Get<float>();
                const int64_t AB  = 0;
                const int64_t ZB  = n * n;
                const int64_t VB  = 2 * n * n;
                const int64_t DB  = 3 * n * n;
                const int64_t EB  = DB + (n + 2);
                const int64_t TB2 = EB + (n + 2);
                const int64_t CB  = TB2 + n;
                const int64_t SB  = CB + (n + 2);
                const TfCtx cUb{&tM, nullptr};
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < n; ++j)
                        tf_set(cUb, AB + i * n + j, tf_mk(A.GetValue(i * n + j)));
                M1DSolve(cUb, AB, ZB, VB, DB, EB, TB2, CB, SB, n, W, Q);
            } else {
                LocalTensor<float> tM = tM1.Get<float>();
                LocalTensor<int32_t> it = tI.Get<int32_t>();
                int64_t P = 0;
                const int64_t AB  = P; P += n * n;
                const int64_t ZB  = P; P += n * n;
                const int64_t VB  = P; P += n * n;
                const int64_t DB  = P; P += n + 2;
                const int64_t EB  = P; P += n + 2;
                const int64_t TB2 = P; P += n + 2;
                const int64_t CB  = P; P += n + 2;
                const int64_t SBt = P; P += n + 2;
                const int64_t QL  = P; P += n * n + 8;
                const int64_t TMP = P; P += n * n + 8;
                const int64_t DLM = P; P += 2 * n + 60;
                const int64_t WB  = P; P += n + 2;
                const int64_t Z1  = P; P += n + 2;
                const int64_t S   = P; P += n * n + 8;
                const int64_t SC1 = P; P += n + 2;
                const int64_t SC2 = P; P += n + 2;
                const int64_t SC3 = P; P += n + 2;
                const TfCtx cUb{&tM, nullptr};
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < n; ++j)
                        tf_set(cUb, AB + i * n + j, tf_mk(A.GetValue(i * n + j)));
                const int64_t IW = 0, IQ = (n + 8), IX = 2 * (n + 8), IC = 3 * (n + 8);
                const int64_t IP = 4 * (n + 8), CT = 5 * (n + 8);
                for (int64_t j = 0; j < 6 * (n + 8); ++j) it.SetValue(j, 0);
                // [W438-2a] give the dlaed3 n23/n12 GEMM a real tile: bt = tQb[0, n*kcS50)
                //   holds the n23 reflectors, ac = tQb[n*kcS50, +kcS50) accumulates a column.
                //   Both live only inside that GEMM.
                LocalTensor<float> gTile = tQbV;
                LocalTensor<float> gAcc  = tQbV[n * kcS50];
                M1DSolve2(cUb, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                          SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, Q, &gTile, &gAcc, n);
                PostMGSAndNormalizeCols(Q, n);
            }


            {
                SetFlag<HardEvent::S_MTE3>(evt1);
                WaitFlag<HardEvent::S_MTE3>(evt1);
                DataCopyExtParams cpW(1, (uint32_t)(n * 4), 0, 0, 0);
                DataCopyPad(gW, W, cpW);
            }

            // [W424] column sign canonicalisation: argmax
            for (int64_t c = 0; c < n; ++c) {
                int64_t pick = 0; float best = -1.0f;
                for (int64_t i = 0; i < n; ++i) {
                    float x = Q.GetValue(i * n + c);
                    float av = (x < 0.0f ? -x : x);
                    if (av > best) { best = av; pick = i; }
                }
                if (Q.GetValue(pick * n + c) < 0.0f)
                    for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + c, -Q.GetValue(i * n + c));
            }
            {
                SetFlag<HardEvent::S_MTE3>(evt1);
                WaitFlag<HardEvent::S_MTE3>(evt1);
                DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
                DataCopyPad(gV, Q, cpV);
            }
        } else {






            constexpr int64_t kSysReserved = static_cast<int64_t>(EIGH_WS_PAD_BYTES);
            GM_ADDR wsUser = workspace_ + kSysReserved;
            __gm__ float* const wsB = reinterpret_cast<__gm__ float*>(wsUser) + (b % blkNum) * EighGmSliceFloats(n);
            __gm__ float* const gmQ = wsB + 2 * EighGmTfSlots(n);

            __gm__ float* const redGm = gmQ + n * n;
            TfCtx tGm{nullptr, wsB};
            LocalTensor<int32_t> it = tI.Get<int32_t>();
            int64_t P = 0;
            const int64_t AB  = P; P += n * n;
            const int64_t ZB  = P; P += n * n;
            const int64_t VB  = P; P += n * n;
            const int64_t DB  = P; P += n + 2;
            const int64_t EB  = P; P += n + 2;
            const int64_t TB2 = P; P += n + 2;
            const int64_t CB  = P; P += n + 2;
            const int64_t SBt = P; P += n + 2;
            const int64_t QL  = P; P += n * n + 8;
            const int64_t TMP = P; P += n * n + 8;
            const int64_t DLM = P; P += 2 * n + 60;
            const int64_t WB  = P; P += n + 2;
            const int64_t Z1  = P; P += n + 2;
            const int64_t S   = P; P += n * n + 8;
            const int64_t SC1 = P; P += n + 2;
            const int64_t SC2 = P; P += n + 2;
            const int64_t SC3 = P; P += n + 2;










            if (n > 100) {
                for (int64_t z = 0; z < n * n; ++z) tf_set(tGm, ZB + z, tf_mk(0.0f));
            }
            const __gm__ float* srcA = reinterpret_cast<const __gm__ float*>(Agm) + b * n * n;

            // [W439] M1DTridiagBulkF32 rewrites both A planes from `original`, so this
            // scalar GM symmetrise is dead work for every n >= 128 with nSub == 1
            // (n=200: 40 000 GM writes).  n=256 unchanged: nSub is always 1.
            if (!(n >= 128 && nSub == 1)) {
            for (int64_t i = sub; i < n; i += nSub) {
                for (int64_t j = 0; j < n; ++j) {
                    const float aij = (uplo == 0)
                        ? ((i >= j) ? srcA[i * n + j] : srcA[j * n + i])
                        : ((i <= j) ? srcA[i * n + j] : srcA[j * n + i]);
                    tf_set(tGm, AB + i * n + j, tf_mk(aij));
                }
            }
            }
            const int64_t IW = 0, IQ = (n + 8), IX = 2 * (n + 8), IC = 3 * (n + 8);
            const int64_t IP = 4 * (n + 8), CT = 5 * (n + 8);
            for (int64_t j = 0; j < 6 * (n + 8); ++j) it.SetValue(j, 0);
            if (nSub > 1) EighParSync();

            (void)M1DSolve2Gm(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmQ,
                            tQbV, tSzV, Q, tSvV, RBv, redGm, srcA, uplo, gsec, sub, nSub);


            // [W424] GM-path column sign canonicalisation: argmax
            for (int64_t c = 0; c < n; ++c) {
                int64_t pick = 0; float best = -1.0f;
                for (int64_t i = 0; i < n; ++i) {
                    float x = gmQ[i * n + c];
                    float av = (x < 0.0f ? -x : x);
                    if (av > best) { best = av; pick = i; }
                }
                if (gmQ[pick * n + c] < 0.0f)
                    for (int64_t i = 0; i < n; ++i) gmQ[i * n + c] = -gmQ[i * n + c];
            }
            if (sub == 0) {
                M1DExactSmallRowMode(srcA, gmQ, W, n, uplo);
            {
                SetFlag<HardEvent::S_MTE3>(evt1);
                WaitFlag<HardEvent::S_MTE3>(evt1);
                DataCopyExtParams cpW(1, (uint32_t)(n * 4), 0, 0, 0);
                DataCopyPad(gW, W, cpW);
            }
            {
                DataCopyExtParams cpRow(1, (uint32_t)(n * 4), 0, 0, 0);
                for (int64_t r = 0; r < n; ++r) {
                    for (int64_t c = 0; c < n; ++c) {
                        Q.SetValue(c, gmQ[r * n + c]);
                    }
                    SetFlag<HardEvent::S_MTE3>(evt1);
                    WaitFlag<HardEvent::S_MTE3>(evt1);
                    DataCopyPad(gV[r * n], Q, cpRow);
                    SetFlag<HardEvent::MTE3_S>(evt1);
                    WaitFlag<HardEvent::MTE3_S>(evt1);
                }
            }
            }
        }


        if (parOk) {
            if (nSub > 1) EighParSync();
        }

        if (b + batchStride < batch) {
            if (n <= 50) {
                SetFlag<HardEvent::S_MTE2>(evS2);
            }
            SetFlag<HardEvent::MTE3_S>(ev3S);
        }
        firstIter = false;
    }

}
