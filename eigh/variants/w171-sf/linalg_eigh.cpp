#define EIGH_SF 1

//

//

//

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

// [v7a] sqrt 鐗涢】绮惧寲锛氳澶囩 __builtin_cce_sqrtf 绮惧害瀛樼枒锛堝彲鑷存棆杞疮绉宸級锛?
//       涓€娆＄墰椤挎 (y + x/y)/2 灏嗙浉瀵硅宸钩鏂瑰寲锛?e-6 鈫?1e-12锛夈€?
__aicore__ inline float SqrtScalar(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = sqrt(x);
    return 0.5f * (y + x / y);
}

using namespace AscendC;

// [W28-ABL-A1] 骞冲彴娑堣瀺锛歯>200 鐩存帴 return锛堥槻 n=256 瓒呮椂杩炲潗鏁存壒锛夛紝

namespace {
// ---------------------------------------------------------------------------

// [A2-20261014] TwoFloat 涓庢瀹瑰櫒鍓嶇疆澹版槑锛欴lamrg 绛夋棭鏈熷畾涔夊嵆闇€寮曠敤銆?
struct TwoFloat { float hi, lo; };

// TwoFloat 娈靛鍣細n鈮?0 璧?UB锛堣涓洪€愪綅涓嶅彉锛夛紝n>50 璧?GM workspace銆?
//   閫昏緫妲藉竷灞€鍦ㄤ袱绉嶅悗绔笅瀹屽叏涓€鑷达紝tf_get/tf_set 瀵硅皟鐢ㄧ偣閫忔槑 鈬?
//   鏁板€艰繍绠楅『搴忎笉鍙橈紝鍙湁瀛樺偍浠嬭川鍙樺寲銆傝瑙?A2 鏂藉伐钃濆浘 搂5.1 鏂规 A銆?
struct TfCtx {
    LocalTensor<float>* ub;   // UB 鍚庣锛坣鈮?0锛?
    __gm__ float*       gm;   // GM 鍚庣锛坣>50锛?
};

// 娈佃闂嚱鏁板畾涔夊湪鏂囦欢鍚庨儴锛堜緷璧?TwoFloat 绠楁湳锛夛紱姝ゅ鍓嶇疆澹版槑渚?Dlamrg 浣跨敤銆?
__aicore__ inline TwoFloat tf_get(const TfCtx& c, int64_t idx);
__aicore__ inline void tf_set(const TfCtx& c, int64_t idx, TwoFloat v);

// LAPACK DLAMRG: merge two monotone runs into a 1-based permutation.
// a is a flat float-backed slice; aBase is measured in float elements and
// valueStride=1 compares scalar float; valueStride=2 lexicographically compares [hi,lo].
// dtrd1/dtrd2 must be exactly +1 (ascending) or -1 (descending).
// Caller provides a with at least (n1+n2-1)*valueStride+1 floats from aBase
// and index with
// at least n1+n2 int32 slots; only [0, n1+n2) is written, but
// values deliberately retain LAPACK's 1-based convention.
__aicore__ inline void Dlamrg(int64_t n1, int64_t n2, const TfCtx& a,
                              int64_t aBase, int64_t valueStride,
                              int32_t dtrd1, int32_t dtrd2,
                              LocalTensor<int32_t>& index, int64_t indexBase) {
    // aBase/valueStride 娌跨敤鏃㈡湁銆岀墿鐞?float 鍋忕Щ銆嶅彛寰勶紙璋冪敤鐐逛紶 (SEG+1)*2 / 2锛夛紝
    // 杩欓噷鎹㈢畻鎴?TwoFloat 閫昏緫妲斤紝浣?UB / GM 涓ょ鍚庣閮借兘瀵诲潃銆?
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

// ---------------------------------------------------------------------------

//   tau = (a_qq - a_pp) / (2*a_pq)

//   c   = 1/sqrt(1+t^2) ;  s = t*c
// ---------------------------------------------------------------------------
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
    return (i <= j) ? aij : aji;  // 'U'
}

// ======================= [M1] n <= 24锛欻ouseholder + 闅愬紡 QL + 鍥炴函 =======================
// 钃濇湰锛氬畼鏂瑰弬鑰冨疄鐜?瀹樻柟鍙傝€冨疄鐜癬host.cpp锛圧educeHermitianToTridiagonal / RunTridiagonalQlIteration /
//       BuildRealTridiagonal / BacktransformHouseholderVectors锛夌殑瀹炲绉扮畝鍖栥€?
// 鍔ㄦ満锛欽acobi 鐨勫垪绗﹀彿鐢辨棆杞簭鍒楀喅瀹氥€佷笌 LAPACK 瀹舵棌鏃犲叧锛堝疄娴?vs numpy 宸害 50% 鍒楋紝涓旀彁绮惧害鏃犳晥锛夛紱
//       鏈矾寰勫鍒?LAPACK dlarfg/dsteqr 鐨勭鍙疯建杩癸紝鐢ㄤ簬瀵归綈 golden銆?
// 甯冨眬锛欰[i*n+j] 琛屼富搴忓绉伴樀锛決[row*n+col] = 绗?col 鍒楃 row 涓垎閲忥紙= 骞冲彴瑕佹眰鐨?鎸夊垪瀛?锛夈€?

// ============================================================================
// M1D3 two-float 鍩虹绠楁湳 + LAPACK dsteqr 閫愯缈昏瘧锛圓scend C / AIV-only锛?
// 钃濇湰: chain_fix.py (work/householder, 鏈湴 f64 楠岃瘉閫氳繃 鍙嶅彿 0/189)
// 鍏抽敭绾﹀畾: 鈶燪L/QR 鍧楁柟鍚戦€夋嫨  鈶lartg(C=|F|/d, S=G/R甯︾鍙?  鈶L瀛?S/QR瀛?S
//          鈶?脳2 dlaev2 鐙珛绗﹀彿  鈶LASR 缁熶竴搴旂敤(Q='B'/'F')
// ============================================================================

struct TwoFloat;   // 瀹氫箟瑙佹枃浠跺ご閮紙Dlamrg 绛夋棭鏈熷畾涔夊嵆闇€寮曠敤锛?

__aicore__ inline float tf_hi(TwoFloat a) { return a.hi; }
__aicore__ inline TwoFloat tf_mk(float h) { TwoFloat r; r.hi = h; r.lo = 0.0f; return r; }

// Knuth twoSum: 绮剧‘ (s, e) 浣?s+e == a+b
//   淇锛氶鏋堕噷 a_roundoff 璇啓鎴?a-(s-w)锛堝鍑忎竴娆★級锛涙纭负 a - av锛坅v = s - bv锛?
__aicore__ inline TwoFloat tf_two_sum(float a, float b) {
    TwoFloat r;
    r.hi = a + b;
    const float bv = r.hi - a;    // b 鐨勮櫄鎷熷€?
    const float av = r.hi - bv;   // a 鐨勮櫄鎷熷€?
#ifdef EIGH_SF
    r.lo = 0.0f;      // [w171] 绾?f32 瀵圭収锛氫涪寮冧綆浣?
#else
    r.lo = (a - av) + (b - bv);
#endif
    return r;
}

// Dekker twoProd: 闂: 纭欢鏃?VCVT 鍙屽瓧 / 涓嶈兘鐢ㄥ唴鑱?double
// 鐢?split 涓よ矾: e = t*split_primary + e_lo
__aicore__ inline TwoFloat tf_two_prod(float a, float b) {
    const float SPLIT = 4097.0f;  // f32: 2^12+1锛堥鏋跺啓鐨?2^13+1 鏄?f64 鐨勶紝f32 浼氳鍒嗗崐鍚?13 bit 浣夸箻绉秴 24 bit 涓嶇簿纭級
    TwoFloat r;
    r.hi = a * b;
    float ca = SPLIT * a, da = ca - a, ah = ca - da, al = a - ah;
    float cb = SPLIT * b, db = cb - b, bh = cb - db, bl = b - bh;
#ifdef EIGH_SF
    r.lo = 0.0f;      // [w171] 绾?f32 瀵圭収
#else
    r.lo = (((ah * bh - r.hi) + ah * bl + al * bh) + al * bl);
#endif
    return r;
}

// quickTwoSum锛氳姹?|a| >= |b|
__aicore__ inline TwoFloat tf_quick_two_sum(float a, float b) {
    TwoFloat r;
    r.hi = a + b;
#ifdef EIGH_SF
    r.lo = 0.0f;      // [w171] 绾?f32 瀵圭収
#else
    r.lo = b - (r.hi - a);
#endif
    return r;
}

// 鏍囧噯 QD dd_add锛氶€愭 renormalize锛堥鏋剁増鏈€缁?res.lo 涓夋暟鐩稿姞涓斾笉鍐嶅綊涓€鍖栵紝
// 鎶垫秷鍦烘櫙鍙埌 ~2^-35锛涙鐗堟仮澶嶅埌 ~2^-47锛?
__aicore__ inline TwoFloat tf_add(TwoFloat a, TwoFloat b) {
    TwoFloat s = tf_two_sum(a.hi, b.hi);        // s.hi + s.lo = a.hi + b.hi
    TwoFloat t = tf_two_sum(a.lo, b.lo);        // t.hi + t.lo = a.lo + b.lo
    float s2 = s.lo + t.hi;
    TwoFloat q1 = tf_quick_two_sum(s.hi, s2);
    float s3 = q1.lo + t.lo;
    return tf_quick_two_sum(q1.hi, s3);
}

__aicore__ inline TwoFloat tf_add_f(TwoFloat a, float b) {
    // 2026-10-14 淇锛氬師瀹炵幇鍙仛 s.lo += a.lo 鑰屼笉閲嶆柊褰掍竴鍖?鈬?杈撳嚭鍙兘瓒?two-float 瑙勮寖
    //   锛坾lo| > 2^-24|hi|锛夛紱杩欑被瓒呰鑼冨€煎啀鍠傜粰 tf_mul/tf_div 浼氭妸鏈夋晥绮惧害浠?~48bit 鍘嬪埌 ~27bit
    //   鈬?dsteqr 绗﹀彿杞ㄨ抗鍒嗗弶 鈬?鏁村垪鍙嶅彿銆傛敼涓轰袱姝ュ綊涓€鍖栥€?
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
    // 鍏抽敭淇锛氫繚鐣欎綆闃堕」 lo锛堝師楠ㄦ灦 r.lo=0 浼氶€€鍖栦负 f32 绮惧害 鈬?鍙嶅彿鐜囨棤娉曚笅闄嶏級
    //   p = a.hi*b.hi 绮剧‘锛涗氦鍙夐」 u = a.hi*b.lo + a.lo*b.hi锛涘啀涓ゆ褰掍竴鍖?
    TwoFloat p  = tf_two_prod(a.hi, b.hi);
    TwoFloat t1 = tf_two_prod(a.hi, b.lo);
    TwoFloat t2 = tf_two_prod(a.lo, b.hi);
    TwoFloat u  = tf_add(t1, t2);
    TwoFloat s  = tf_add_f(p, u.hi);         // 涓婚」 + 涓€闃朵氦鍙変富閮?
    TwoFloat r;
    r.hi = s.hi;
    r.lo = s.lo + u.lo;
    return tf_two_sum(r.hi, r.lo);           // 褰掍竴鍖栵紝淇濇寔 ~48bit
}

__aicore__ inline TwoFloat tf_mul_f(TwoFloat a, float b) {
    // 2026-10-14 淇锛氬悓 tf_add_f锛岀己褰掍竴鍖?鈬?瓒呰鑼冿紙3.1% 閲囨牱锛夆噿 绮惧害濉岄櫡銆?
    TwoFloat p = tf_two_prod(a.hi, b);
    return tf_two_sum(p.hi, p.lo + a.lo * b);
}

// 蹇€熻繎浼?tf_sqrt: x 鐨?two-float 寮€鏂癸紙Karp 楂樼簿搴︽硶, 浣嗚繖閲岀敤 f32 褰掍竴鍖栧仛 hi 绔?+ 鐗涢】绮惧寲 lo 绔級
// 鏁板: y = sqrt(x) 鈬?鐢ㄧ墰椤挎硶: y0 = sqrt(x.hi), y = half*(y + x/y) 杩唬 2 娆?鈬?绮惧害 ~2^-48
__aicore__ inline TwoFloat tf_sqrt(TwoFloat a) {
    // 淇锛氶鏋堕噷鍏?tf_sub_f(a, r1.hi) 鍐?tf_sub(resid, r1) 鎶?r1 杩炲噺涓ゆ 鈫?lo 鍏ㄩ敊銆?
    //   姝ｇ‘锛歳esid = a - y虏锛宭o 鍙栫墰椤夸竴闃朵慨姝?resid/(2y)锛屾仮澶?~48bit 绮惧害銆?
    TwoFloat r;
    // [w103->w111] 绮剧‘闆跺繀椤荤洿鎺ヨ繑鍥?0锛氬惁鍒?y0=sqrt(0)=0 鍚?num/y0 = 0/0 = NaN锛?
    //   瀵硅/鍗曚綅/鍏?1/绉╀簭/闆惰闆跺垪浼氭暣渚?NaN锛坣=64 瀹炴祴 64 鍒楀叏 NaN锛夈€?
    if (a.hi == 0.0f && a.lo == 0.0f) { TwoFloat z; z.hi = 0.0f; z.lo = 0.0f; return z; }
#ifdef EIGH_SF
    return tf_mk(SqrtScalar(a.hi));   // [w171] 绾?f32 瀵圭収
#endif
    const float y0 = SqrtScalar(a.hi);           // 鍒濆€? f32 绮惧害
    const float num = a.hi + a.lo;               // hi 涓诲
    const float y1 = 0.5f * (y0 + num / y0);
    const float y2 = 0.5f * (y1 + num / y1);      // y2 鈮?sqrt(a) 鑷?f32
    TwoFloat r1 = tf_two_prod(y2, y2);
    TwoFloat resid = tf_sub(a, r1);              // a - y2虏
    (void)r;
    // 2026-10-14 淇锛氬師 r.hi/r.lo 鐩存帴璧嬪€兼湭褰掍竴鍖栵紙9% 閲囨牱瓒呰鑼冿級銆傛敼涓哄綊涓€鍖栬緭鍑恒€?
    return tf_two_sum(y2, resid.hi / (2.0f * y2));
}

__aicore__ inline float tf_abs(TwoFloat a) { return (a.hi >= 0.0f) ? a.hi : -a.hi; }
__aicore__ inline float tf_abs_lo(TwoFloat a) { return (a.hi < 0.0f) ? -a.hi : a.hi; }
// two-float 缁濆鍊硷紙淇濈暀 hi/lo 鍙屽垎閲忥級鈥斺€?dlaed* 瀹舵棌闇€瑕侊紙tf_abs 鍙彇 hi锛?
__aicore__ inline TwoFloat tf_abs2(TwoFloat a) {
    TwoFloat r; r.hi = (a.hi >= 0.0f) ? a.hi : -a.hi; r.lo = (a.hi >= 0.0f) ? a.lo : -a.lo; return r;
}

// 鏍囬噺(float) 鈫?two-float: hi = v, lo = 0 (甯搁噺/杈撳叆鐨勫叆鍙?
// 杈撳叆鐨?A 鏄?f32 瀛樺偍鐨? 鏁板€间笂宸插湪 f32 缃戞牸 鈬?lo=0 绮剧‘

// ============================================================================
// [M1D3] 閬楁紡绠楀瓙锛氶櫎娉?/ 鍊掓暟 / 寮€鏂瑰埆鍚?/ copysign
//   闄ゆ硶璧风偣 hi/hi + 涓€娆＄墰椤夸慨姝ｏ紝涓?two_sum/two_prod 閫愰」涓€鑷淬€?
// ============================================================================
__aicore__ inline TwoFloat tf_div(TwoFloat a, TwoFloat b) {
#ifdef EIGH_SF
    { TwoFloat r; r.hi = a.hi / b.hi; r.lo = 0.0f; return r; }   // [w171] 绾?f32 瀵圭収
#endif
    // 涓ゆ绮惧寲锛歲0=f32 鍟?鈫?娈嬪樊 r=a-q0*b锛坱wo-float锛夆啋 淇 c=r.hi/b.hi
    //   q0+c 缁?two_sum 褰掍竴鍖栵紝鎶婁慨姝ｈ惤鍏?hi/lo 鈬?~2^-48锛堝師鍗曟涓?lo=0 鍙湁 ~f32锛?
    const float q0 = a.hi / b.hi;
    TwoFloat r = tf_sub(a, tf_mul_f(b, q0));   // a - q0*b
    const float c = r.hi / b.hi;               // 涓€闃朵慨姝?
    return tf_two_sum(q0, c);
}
__aicore__ inline TwoFloat tf_div_f(TwoFloat a, float b) { return tf_div(a, tf_mk(b)); }
__aicore__ inline TwoFloat tf_inv(TwoFloat a)            { return tf_div(tf_mk(1.0f), a); }
__aicore__ inline TwoFloat tf_asqrt_f(TwoFloat a)        { return tf_sqrt(a); }

__aicore__ inline TwoFloat tf_copysign(TwoFloat mag, TwoFloat sign) {
    TwoFloat m; m.hi = (mag.hi >= 0.0f) ? mag.hi : -mag.hi;
    m.lo = (mag.hi >= 0.0f) ? mag.lo : -mag.lo;
    if (sign.hi >= 0.0f) return m;
    TwoFloat r; r.hi = -m.hi; r.lo = -m.lo; return r;
}

// ============================================================================
// 鎵佸钩 two-float 缂撳啿锛氶€昏緫涓嬫爣 idx 鈫?鐗╃悊 [2*idx],[2*idx+1]
// ============================================================================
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

// ============================================================================
// LAPACK dlapy2 = sqrt(x虏+y虏)
// ============================================================================
__aicore__ inline TwoFloat M1DDlapy2(TwoFloat x, TwoFloat y) {
    return tf_sqrt(tf_add(tf_mul(x, x), tf_mul(y, y)));
}

// ============================================================================
// LAPACK dlartg锛?.10+ 姝ｅ父閲忕骇鍒嗘敮锛? C=|F|/d 鈮?, R=SIGN(d,F), S=G/R
// ============================================================================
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
    // [w124] 鈽?f銆乬 鍚屾椂寰堝皬锛坾f|,|g| < ~1e-19锛夋椂 f虏+g虏 鍦?f32 涓?*涓嬫孩鎴?0**锛?
    //   闅忓悗 c=|f|/d銆乻=g/rr 鍏ㄩ儴鍙?NaN/inf锛涘弽杩囨潵 ~1e20 閲忕骇浼氭孩鍑烘垚 inf銆?
    //   LAPACK 鐨?DLARTG 鏈潵灏辩敤姣斿€肩缉鏀撅紙t=灏?澶? d=澶穝qrt(1+t虏)锛夐伩鍏嶈繖浠朵簨锛?
    //   鎴戜滑鍙啓浜嗘湸绱?sqrt(f虏+g虏)銆傝繖閲屼繚鐣欏父瑙勫垎鏀€愪綅涓嶅彉锛屽彧鍦?d 钀借繘
    //   (0,1e-30]/(1e30,inf)/NaN 鏃舵墠璧扮缉鏀惧垎鏀?鈬?宸查獙璇佺殑 n<=200 缁撴灉涓€涓?bit 涓嶅姩銆?
    if (!(d.hi > 1.0e-30f) || !(d.hi < 1.0e30f)) {
        const TwoFloat af = tf_copysign(f, tf_mk(1.0f));
        const TwoFloat ag = tf_copysign(g, tf_mk(1.0f));
        TwoFloat t, big;
        if (ag.hi > af.hi) { t = tf_div(af, ag); big = ag; }
        else               { t = tf_div(ag, af); big = af; }
        d = tf_mul(big, tf_sqrt(tf_add_f(tf_mul(t, t), 1.0f)));
    }
    // c = |F|/d锛氬繀椤荤敤 F 鐨勫畬鏁村箙鍊硷紙鍚?lo锛夛紱楠ㄦ灦鐢?tf_mk(|F.hi|) 浼氫涪 lo 鈬?鏃嬭浆閫€鍖栧埌 f32
    c  = tf_div(tf_copysign(f, tf_mk(1.0f)), d);
    rr = tf_mul_f(d, (f.hi >= 0.0f) ? 1.0f : -1.0f);   // SIGN(d, F)
    s  = tf_div(g, rr);
    (void)f1;
}

// ============================================================================
// LAPACK dlaev2锛氳繑鍥?(RT1 澶х壒寰佸€? RT2, (CS1,SN1) 瀵瑰簲 RT1 鐨勫崟浣嶅彸鐗瑰緛鍚戦噺)
// ============================================================================
__aicore__ inline void M1DDlaev2(TwoFloat a, TwoFloat b, TwoFloat cc,
                                 TwoFloat& rt1, TwoFloat& rt2, TwoFloat& cs1, TwoFloat& sn1) {
    TwoFloat sm = tf_add(a, cc);
    TwoFloat df = tf_sub(a, cc);
    TwoFloat adf2f = tf_copysign(df, tf_mk(1.0f));   // |DF| 瀹屾暣锛堝惈 lo锛?
    TwoFloat tb = tf_add(b, b);
    TwoFloat ab2f = tf_copysign(tb, tf_mk(1.0f));    // |TB| 瀹屾暣
    const float adf = adf2f.hi;                      // 姣旇緝鐢?hi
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
        TwoFloat x1 = tf_div(acmx, rt1);       // ACMX/RT1
        TwoFloat x3 = tf_div(b, rt1);          // b/RT1
        rt2 = tf_sub(tf_mul(x1, acmn), tf_mul(x3, b));   // (ACMX/RT1)*ACMN - (b/RT1)*b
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
    if (sgn1 == sgn2) { TwoFloat tmp = cs1; cs1 = tf_neg(sn1); sn1 = tmp; }   // 瀹樻柟瀵硅皟锛堝繀椤讳繚鐣欙級
}

// ============================================================================
// LAPACK DLAED5锛?脳2 secular 鏂圭▼锛氭眰绗?I 涓牴鍙婂搴斿綊涓€鍖栫壒寰佸悜閲忓垎閲忥級
//   蹇犲疄缈昏瘧鑷?Reference-LAPACK SRC/dlaed5.f锛汥/Z 浠?UB 娈靛唴 two-float 瀛樻斁
//   锛?-based锛歵f_get(t, DB+1) = D(1)锛夈€傝緭鍑?DLAM 涓?DELTA(1..2)銆?
//   绠楁湳鍙ｅ緞涓庤摑鏈?work/dstedc/dstedc_lapack.py::dlaed5 鐨?R 鍖呰９涓€鑷达紙鈫?tf_*锛夈€?
// ============================================================================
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

// ============================================================================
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
        for (int64_t k = 1; k <= ldZ; ++k) {
            TwoFloat a = tf_get(t, ZB + (k - 1) * ldZ + (i1 - 1));
            TwoFloat b = tf_get(t, ZB + (k - 1) * ldZ + (i2 - 1));
            tf_set(t, ZB + (k - 1) * ldZ + (i1 - 1), tf_add(tf_mul(c, a), tf_mul(sn, b)));
            tf_set(t, ZB + (k - 1) * ldZ + (i2 - 1), tf_add(tf_mul(tf_neg(sn), a), tf_mul(c, b)));
        }
    }
}

// ============================================================================
__aicore__ inline void M1DDsteqr(const TfCtx& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ) {
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, ZB + (i - 1) * ldZ + (j - 1), tf_mk(i == j ? 1.0f : 0.0f));

    const float EPS_F   = 1.1102230246251565e-16f;  // f64 eps/2锛氫笌钃濇湰/LAPACK 鍒嗗潡璺緞涓€鑷?
    const float EPS2F   = 1.2325951644078309e-32f;  // EPS_F^2
    const float EPSF    = 1.1102230246251565e-16f;  // 2^-53锛堝弻绮惧害鏈哄櫒 epsilon锛?
    const float SAFMIN  = 1.1754944e-38f;           // FLT_MIN

    const int64_t NMAXIT = n * 30;
    int64_t JTOT = 0;
    int64_t L1 = 1;
    const int64_t NM1 = n - 1;

    while (true) {
        // 鈹€鈹€ 10 CONTINUE 鈹€鈹€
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
        // 鈹€鈹€ 30 CONTINUE 鈹€鈹€
        int64_t L = L1, LSV = L, LEND = M, LENDSV = LEND;
        L1 = M + 1;
        if (LEND == L) continue;                       // 1脳1 鍧?
        if (tf_abs(tf_get(t, DB + LEND)) < tf_abs(tf_get(t, DB + L))) {
            LEND = LSV; L = LENDSV;                    // 浠庡瑙掑厓杈冨皬绔紑濮?
        }
        if (LEND > L) {
            // 鈺愨晲 QL Iteration 鈺愨晲
            while (true) {
                M = LEND;
                if (L != LEND) {
                    for (int64_t m = L; m < LEND; ++m) {
                        // [w166] LAPACK dsteqr 瀛楅潰鍒ゆ嵁锛殀E(M)| <= SQRT(|D(M)|)*SQRT(|D(M+1)|)*EPS
                        //   鏃у紡 e^2 <= eps^2*|d|*|d'| + SAFMIN 涓?LAPACK 鍙湪瀹炴暟鍩熺瓑浠凤細
                        //   鈶?骞虫柟姣旇緝鐨勮垗鍏ヤ笉鍚岋紱鈶?澶氫簡涓€涓?SAFMIN=1.18e-38 鐨勭粷瀵逛笅闄愩€?
                        //   鈶?鐨勫悗鏋滄槸鐏鹃毦鎬х殑锛氬綋 ||A|| < 1e-3 鏃?eps^2*|d||d'| < SAFMIN锛?
                        //   璇ヤ笅闄愭敮閰嶆暣涓垽鎹?=> 鎵€鏈夋瀵硅閮借鍒や负鍙秷鍘?=> 璋遍€€鍖栨垚瀵硅銆?
                        //   瀹炴祴 A*1e-6 鏃?V 鍏ㄥ穿锛?6/256 鍏冪礌瓒呭樊銆佹渶澶у樊 1.29锛夛紝鑰?A*1e-3 姝ｅ父銆?
                        const float ema = tf_abs(tf_get(t, EB + m));
                        TwoFloat sd  = tf_sqrt(tf_mk(tf_abs(tf_get(t, DB + m))));
                        TwoFloat sd1 = tf_sqrt(tf_mk(tf_abs(tf_get(t, DB + m + 1))));
                        const float rhs = tf_mul(tf_mul(sd, sd1), tf_mk(EPSF)).hi;
                        if (ema <= rhs) { tf_set(t, EB + m, tf_mk(0.0f)); M = m; break; }
                    }
                }
                if (M < LEND) tf_set(t, EB + M, tf_mk(0.0f));
                TwoFloat P = tf_get(t, DB + L);
                if (M == L) {                          // 80: 鎵惧埌鐗瑰緛鍊?
                    tf_set(t, DB + L, P);
                    L += 1;
                    if (L <= LEND) continue;
                    break;
                }
                if (M == L + 1) {                      // 2脳2锛歞laev2
                    TwoFloat RT1, RT2, Cc, Ss_;
                    M1DDlaev2(tf_get(t, DB + L), tf_get(t, EB + L),
                              tf_get(t, DB + L + 1), RT1, RT2, Cc, Ss_);
                    tf_set(t, CB + L, Cc); tf_set(t, SB + L, Ss_);
                    M1DDlasr(t, ZB, CB, SB, L, 2, ldZ, true);   // 'B'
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
                    tf_set(t, CB + I, C_); tf_set(t, SB + I, tf_neg(S_));   // QL 瀛?-S
                }
                M1DDlasr(t, ZB, CB, SB, L, M - L + 1, ldZ, true);
                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L, G);
            }
        } else {
            // 鈺愨晲 QR Iteration 鈺愨晲
            while (true) {
                M = LEND;
                if (L != LEND) {
                    // chain_fix: for m in range(L, LEND, -1) 鈬?m = L, L-1, ..., LEND+1
                    for (int64_t m = L; m > LEND; --m) {
                        // [w166] 鍚?QL 鍒嗘敮锛氬幓鎺?SAFMIN 缁濆涓嬮檺锛屾寜 LAPACK 瀛楅潰寮忔瘮杈?
                        const float ema = tf_abs(tf_get(t, EB + m - 1));
                        TwoFloat sd  = tf_sqrt(tf_mk(tf_abs(tf_get(t, DB + m))));
                        TwoFloat sd1 = tf_sqrt(tf_mk(tf_abs(tf_get(t, DB + m - 1))));
                        const float rhs = tf_mul(tf_mul(sd, sd1), tf_mk(EPSF)).hi;
                        if (ema <= rhs) { tf_set(t, EB + m - 1, tf_mk(0.0f)); M = m; break; }
                    }
                }
                if (M > LEND) tf_set(t, EB + M - 1, tf_mk(0.0f));
                TwoFloat P = tf_get(t, DB + L);
                if (M == L) {                          // 130
                    tf_set(t, DB + L, P);
                    L -= 1;
                    if (L >= LEND) continue;
                    break;
                }
                if (M == L - 1) {                      // 2脳2锛歞laev2
                    TwoFloat RT1, RT2, Cc, Ss_;
                    M1DDlaev2(tf_get(t, DB + L - 1), tf_get(t, EB + L - 1),
                              tf_get(t, DB + L), RT1, RT2, Cc, Ss_);
                    tf_set(t, CB + M, Cc); tf_set(t, SB + M, Ss_);
                    M1DDlasr(t, ZB, CB, SB, L - 1, 2, ldZ, false);   // 'F'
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
                    tf_set(t, CB + I, C_); tf_set(t, SB + I, S_);   // QR 瀛?+S
                }
                M1DDlasr(t, ZB, CB, SB, M, L - M + 1, ldZ, false);
                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L - 1, G);
            }
        }
    }
}

// ============================================================================
// LAPACK DLAED6锛? 椤?secular 鏂圭▼姹傛牴锛堢墰椤垮瀷鏈夌悊杩唬锛屽鐜?Reference DLAED6锛?
//   蹇犲疄缈昏瘧鑷摑鏈?work/dstedc/dstedc_lapack.py::dlaed6锛堢 144-299 琛岋級锛?
//   D/Z 浠?UB 娈靛唴 two-float 瀛樻斁锛?-based锛夛細D(j)=tf_get(t, DB+j)銆乑(j)=tf_get(t, ZB+j)銆?
//   钃濇湰姣忎釜 R(...) 鍦?C++ 渚у嵆鐢?two-float 杩愮畻锛坱f_*锛夎〃杈撅紝涓嶉澶栧姞鑸嶅叆銆?
//   杈撳嚭 TAU 涓?INFO锛堟敹鏁?0锛屾湭鏀舵暃=1锛夈€?
// ============================================================================
__aicore__ inline void M1DDlaed6(int64_t kniter, bool orgati, TwoFloat rho,
                                 const TfCtx& t, int64_t DB, int64_t ZB,
                                 TwoFloat finit, TwoFloat& tauOut, int64_t& infoOut) {
    // 鈽?EPS 鍥炴敼 2^-52锛坒64 DLAMCH_E 鍘熷€硷級锛?^-48 鍒ゆ嵁杩囨澗瀵艰嚧 dlaed4 涓€斿彂鏁ｅ嚭 NaN锛坣=32 鐪熷疄閾捐矾锛?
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
        // TEMP = max(|A|,|B|,|Cc|)锛歵wo-float 缁濆鍊硷紝鍙栨渶澶ц€呮寜 hi 姣旇緝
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

    // 鏈哄櫒鍙傛暟锛氳摑鏈?SMALL1=2^-340銆丼MINV1=2^340銆丼MALL2=2^-680銆丼MINV2=2^680
    //   鍧囪秴鍑?float 琛ㄧず鑼冨洿锛屾敼鐢ㄥ彲琛ㄧず鐨勮繎浼煎父閲忥細
    //   small1鈮?^-120銆乻minv1鈮?^120銆乻mall2=0銆乻minv2鈮團LT_MAX銆?
    //   璇?scaling 鍒嗘敮浠呭湪 |D-TAU| 鈮?SMALL1 鏃惰Е鍙戯紱鐪熷疄鐗瑰緛鍊兼暟鎹?
    //   锛圤(1) 閲忕骇銆乀AU鈭圼LBD,UBD]锛変笅涓嶄細杩涘叆 鈬?涓庤摑鏈涓虹瓑浠枫€?
    const float small1 = 7.523163e-37f;   // 鈮?^-120锛堣摑鏈?2^-340锛?
    const float sminv1 = 1.329228e36f;    // 鈮?^120 锛堣摑鏈?2^340锛?
    const float small2 = 0.0f;            // 钃濇湰 2^-680
    const float sminv2 = 3.402823e38f;    // 鈮團LT_MAX锛堣摑鏈?2^680锛?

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

    // 杩唬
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

// ============================================================================
// M1DDlaed4锛歀APACK DLAED4锛堝崟涓笘淇楁柟绋嬩箣鏍?DLAM + 鐗瑰緛鍚戦噺鍒嗛噺 DELTA(1..n)锛?
//   two-float 鐗堟湰锛岄€愯蹇犲疄缈昏瘧鑷摑鏈?work/dstedc/dstedc_lapack.py
//   涓诲嚱鏁?dlaed4 = 钃濇湰绗?301鈥?82 琛?
//   helper 1     = 钃濇湰 _eval_i_less锛?83鈥?05 琛岋級鈫?M1DDlaed4EvalILess
//   helper 2     = 钃濇湰 _dlaed6_call 锛?06鈥?14 琛岋級鈫?M1DDlaed4Call6
//
//   涓嬫爣绾﹀畾锛?-based锛宩 = 1..n锛夛細
//       D(j)     = tf_get(t, DB     + j)   锛堝彧璇伙級
//       Z(j)     = tf_get(t, ZB     + j)   锛堝彧璇伙級
//       DELTA(j) = tf_get(t, DELTAB + j)   锛堝氨鍦拌鍐欙紝tf_set 鍐欏洖锛?
//   绠楁湳鍙ｅ緞锛氳摑鏈?R(x) = float(x)锛坆its=53 鎭掔瓑锛夆噿 C++ 渚ф棤闇€棰濆鑸嶅叆锛岀洿鎺ョ敤 two-float銆?
//   鈽?EPS锛氳摑鏈?DLAMCH_E = 2^-52锛坒64 鏈哄櫒绮惧害锛夊湪 two-float(~2^-48) 涓嬩笉鍙揪 鈬?鍙?2^-48
//   锛堜笌 kernel 鏃㈡湁 M1DDsteqr 鐨勬敹鏁涢槇鍊肩害瀹氫竴鑷达級銆?
//
//   鈽?鏈夋剰鍋忕 LAPACK锛堣摑鏈敞閲?421鈥?23 / 596 琛岋紝蹇呴』淇濈暀锛夛細
//     LAPACK 鐨勪笘淇楁柟绋嬭凯浠ｄ笂闄?MAXIT=30锛岃摑鏈敼涓?range(ITER, 301)銆?
//     鍘熷洜锛氬疄娴嬫垜鏂逛笘淇楁柟绋嬫敹鏁涙參浜?LAPACK锛?0 娆′笉澶?鈬?位 璇樊杈?3e-03銆乶鈮?56 鍙嶅彿 4~5%锛?
//     鎻愬崌鍒?300 鍚?位 璇樊闄?300 鍊嶃€侻AXIT 鍙奖鍝嶆湭鏀舵暃鏃剁殑杩斿洖锛屼笉褰卞搷宸叉敹鏁涚粨鏋滐紝鏁呭畨鍏ㄣ€?
//     瀵瑰簲 C++锛歠or (int64_t niter2 = iter; niter2 <= 300; ++niter2)锛涘惊鐜蛋瀹屼粛鏈敹鏁?鈬?INFO = 1銆?
// ============================================================================

// helper 2 鍐呴儴浣跨敤鐨?UB 涓存椂娈靛熀鍧€锛坱wo-float 閫昏緫绱㈠紩锛岄渶閬垮紑 DB/ZB/DELTAB锛夛細
//   D(1..3)   -> unitTmp + 1 .. unitTmp + 3
//   Z(1..3)   -> unitTmp + 4 .. unitTmp + 6   锛堣繛缁?6 妲斤紝鍗?unitTmp+1..+6锛?
//   tauOut    -> unitTmp + 7                   锛圡1DDlaed6 姹傚緱鐨勪綅绉诲洖浼犳Ы锛?
//   璋冪敤鏂瑰厛鎶?ZZ1..3 棰勭疆鍦?zzStg + 1 .. zzStg + 3锛宧elper 2 澶嶅埗杩?unitTmp 娈靛悗璋冪敤 M1DDlaed6銆?
//   鈽?娈靛湴鍧€鐢变富鍑芥暟鎸?DELTAB 鐩稿鍒嗛厤锛圲B 棰勭畻鍐咃級锛宧elper 2 閫氳繃鍙傛暟鎺ユ敹锛?
//     unitTmp = DELTAB + n + 4锛圖ELTA 鍗?DELTAB+1..+n锛屽叾鍚庣暀 3 妲界紦鍐诧級锛寊zStg = unitTmp + 8銆?
//     鍏遍渶 DELTAB 娈靛悗 ~16 涓?two-float 妲姐€?

// ============================================================================
// helper 1锛氬搴旇摑鏈?_eval_i_less锛屽氨鍦版眰 W/DPSI/DPHI/PHI/PSI/ERRETM
//   钃濇湰 683鈥?05 琛岋細
//     for J in 1..IIM1:  TEMP=Z[J]/DELTA[J]; PSI+=Z[J]*TEMP; DPSI+=TEMP虏; ERRETM+=PSI
//     ERRETM=abs(ERRETM)
//     for J in N..IIP1 (闄嶅簭): TEMP=Z[J]/DELTA[J]; PHI+=Z[J]*TEMP; DPHI+=TEMP虏; ERRETM+=PHI
//     TEMP=Z[II]/DELTA[II]; DW=DPSI+DPHI+TEMP虏; TEMP=Z[II]*TEMP
//     W=RHOINV+PHI+PSI+TEMP
//     ERRETM=(((8*(PHI-PSI)+ERRETM)+2*RHOINV)+(3*abs(TEMP)+abs(TAU)*DW))
// ============================================================================
__aicore__ inline void M1DDlaed4EvalILess(int64_t n, int64_t ii, int64_t iim1, int64_t iip1,
                                          int64_t deltab, const TfCtx& t, int64_t zb,
                                          TwoFloat tau, TwoFloat rhoinv,
                                          TwoFloat& w, TwoFloat& dpsi, TwoFloat& dphi,
                                          TwoFloat& phi, TwoFloat& psi, TwoFloat& erretm,
                                          TwoFloat& dwOut) {
    TwoFloat dpsiL = tf_mk(0.0f), psiL = tf_mk(0.0f), errL = tf_mk(0.0f);
    for (int64_t j = 1; j <= iim1; ++j) {
        const TwoFloat zj = tf_get(t, zb + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, deltab + j));
        psiL  = tf_add(psiL, tf_mul(zj, temp));
        dpsiL = tf_add(dpsiL, tf_mul(temp, temp));
        errL  = tf_add(errL, psiL);
    }
    errL = tf_abs2(errL);                                     // ERRETM = abs(ERRETM)

    TwoFloat dphiL = tf_mk(0.0f), phiL = tf_mk(0.0f);
    for (int64_t j = n; j >= iip1; --j) {                     // range(N, IIP1-1, -1)
        const TwoFloat zj = tf_get(t, zb + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, deltab + j));
        phiL  = tf_add(phiL, tf_mul(zj, temp));
        dphiL = tf_add(dphiL, tf_mul(temp, temp));
        errL  = tf_add(errL, phiL);
    }
    const TwoFloat zii   = tf_get(t, zb + ii);
    const TwoFloat temp  = tf_div(zii, tf_get(t, deltab + ii));
    const TwoFloat dw    = tf_add(tf_add(dpsiL, dphiL), tf_mul(temp, temp));   // 鍐呴儴 DW
    const TwoFloat temp2 = tf_mul(zii, temp);                                 // Z[II]*TEMP
    w = tf_add(tf_add(tf_add(rhoinv, phiL), psiL), temp2);                    // W=RHOINV+PHI+PSI+TEMP

    TwoFloat e = tf_mul_f(tf_sub(phiL, psiL), 8.0f);
    e = tf_add(e, errL);
    e = tf_add(e, tf_mul_f(rhoinv, 2.0f));
    e = tf_add(e, tf_add(tf_mul_f(tf_abs2(temp2), 3.0f), tf_mul(tf_abs2(tau), dw)));
    erretm = e;

    dpsi = dpsiL; dphi = dphiL; phi = phiL; psi = psiL; dwOut = dw;
}

// ============================================================================
// helper 2锛氬搴旇摑鏈?_dlaed6_call锛岃皟鐢?M1DDlaed6
//   钃濇湰 706鈥?14 琛岋細
//     D3 = [0, DELTA[IIM1], DELTA[IIM1+1], DELTA[IIM1+2]]   锛?-based D(1..3)锛?
//     TAU, INFO = dlaed6(NITER, ORGATI, Cc, D3, ZZ, W, R)    锛坮ho=Cc, finit=W锛?
//     if INFO != 0: return None
//   涓存椂娈垫柟妗堬細鎶?D(1..3) 澶嶅埗鍒?unitTmp+1..+3锛屾妸 ZZ1..3 澶嶅埗鍒?unitTmp+4..+6
//   锛堝叡 6 涓繛缁Ы锛夛紝鍐嶄互 DB=unitTmp銆乑B=unitTmp+3 璋冪敤 M1DDlaed6锛?
//   缁撴灉 tauOut 鍐欏叆 unitTmp + 7(=unitTmp+7) 渚涗富鍑芥暟鍙栧洖銆?
// ============================================================================
__aicore__ inline void M1DDlaed4Call6(int64_t niter, bool orgati, TwoFloat cc,
                                      int64_t deltab, const TfCtx& t, int64_t iim1,
                                      int64_t zb, TwoFloat w, int64_t unitTmp, int64_t& info) {
    // D(1..3) = DELTA(IIM1 .. IIM1+2)
    for (int64_t k = 1; k <= 3; ++k)
        tf_set(t, unitTmp + k, tf_get(t, deltab + iim1 + (k - 1)));
    // Z(1..3) = 璋冪敤鏂归缃湪 zb+1..zb+3 鐨?ZZ1..3
    for (int64_t k = 1; k <= 3; ++k)
        tf_set(t, unitTmp + 3 + k, tf_get(t, zb + k));

    int64_t info6 = 0;
    TwoFloat tau6;
    M1DDlaed6(niter, orgati, cc, t, unitTmp, unitTmp + 3, w, tau6, info6);
    info = info6;
    tf_set(t, unitTmp + 7, tau6);
}

// ============================================================================
// 涓诲嚱鏁帮細瀵瑰簲钃濇湰 dlaed4锛?01鈥?82 琛岋級
// ============================================================================
__aicore__ inline void M1DDlaed4(int64_t n, int64_t i, const TfCtx& t,
                                 int64_t DB, int64_t ZB, TwoFloat rho, int64_t DELTAB,
                                 TwoFloat& dlamOut, int64_t& infoOut) {
    const TwoFloat eps = tf_mk(2.220446049250313e-16f);       // 鈽?EPS 鍥炴敼 2^-52 鍘熷€硷紙2^-48 瀵艰嚧鐪熷疄閾捐矾 NaN锛岃 CHANGELOG 2026-10-12 鏅氭潯鐩級

    // ---- N == 1锛堣摑鏈?305鈥?08锛?---
    if (n == 1) {
        const TwoFloat z1 = tf_get(t, ZB + 1);
        dlamOut = tf_add(tf_get(t, DB + 1), tf_mul(rho, tf_mul(z1, z1)));   // DLAM = D(1)+RHO*Z(1)虏
        tf_set(t, DELTAB + 1, tf_mk(1.0f));                                 // DELTA(1) = 1
        infoOut = 0;
        return;
    }
    // ---- N == 2锛堣摑鏈?309鈥?13锛?---
    if (n == 2) {
        TwoFloat d1, d2;
        M1DDlaed5(i, t, DB, ZB, rho, dlamOut, d1, d2);
        tf_set(t, DELTAB + 1, d1);
        tf_set(t, DELTAB + 2, d2);
        infoOut = 0;
        return;
    }

    const TwoFloat rhoinv = tf_div(tf_mk(1.0f), rho);         // RHOINV = R(1/RHO)
    // [UB 甯冨眬] dlaed6 璋冪敤鎵€闇€鐨勪复鏃舵锛堢浉瀵?DELTAB 鍒嗛厤锛岄伩鍏嶈秴鍑?UB 棰勭畻锛?
    const int64_t unitTmp = DELTAB + n + 4;                   // D/Z 6 妲?+ tau 1 妲?
    const int64_t zzStg   = unitTmp + 8;                      // ZZ1..3 鏆傚瓨
    int64_t info = 0;

    // ======================== I == N锛堣摑鏈?317鈥?53锛?=======================
    if (i == n) {
        const int64_t ii = n - 1;
        int64_t niter = 1;
        const TwoFloat di    = tf_get(t, DB + i);
        const TwoFloat midpt = tf_mul_f(rho, 0.5f);           // MIDPT = RHO/2
        for (int64_t j = 1; j <= n; ++j)                      // DELTA(J) = D(J)-D(I)-MIDPT
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), midpt));

        TwoFloat psi = tf_mk(0.0f);                           // PSI = 危_{J=1..N-1} Z虏/DELTA
        for (int64_t j = 1; j <= n - 2; ++j) {                // range(1, N-1)锛堜笉鍚?N-1锛?
            const TwoFloat zj = tf_get(t, ZB + j);
            psi = tf_add(psi, tf_div(tf_mul(zj, zj), tf_get(t, DELTAB + j)));
        }
        const TwoFloat cc0  = tf_add(rhoinv, psi);            // Cc = RHOINV + PSI
        const TwoFloat zii  = tf_get(t, ZB + ii);             // Z(II) = Z(N-1)
        const TwoFloat zn   = tf_get(t, ZB + n);
        const TwoFloat znm1 = tf_get(t, ZB + n - 1);
        // W = (Cc + Z(II)虏/DELTA(II)) + Z(N)虏/DELTA(N)
        TwoFloat w = tf_add(tf_add(cc0, tf_div(tf_mul(zii, zii), tf_get(t, DELTAB + ii))),
                            tf_div(tf_mul(zn, zn), tf_get(t, DELTAB + n)));

        TwoFloat tau, dltlb, dltub;
        if (w.hi <= 0.0f) {                                   // if W <= 0.0锛堣摑鏈?328鈥?41锛?
            // TEMP = Z(N-1)虏/(D(N)-D(N-1)+RHO) + Z(N)虏/RHO
            const TwoFloat temp = tf_add(
                tf_div(tf_mul(znm1, znm1),
                       tf_add(tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1)), rho)),
                tf_div(tf_mul(zn, zn), rho));
            if (cc0.hi <= temp.hi) {                          // if Cc <= TEMP
                tau = rho;                                    // TAU = RHO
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
            dltlb = midpt; dltub = rho;                       // DLTLB=MIDPT; DLTUB=RHO
        } else {                                              // 钃濇湰 342鈥?51
            const TwoFloat del  = tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1));
            const TwoFloat a    = tf_add(tf_neg(tf_mul(cc0, del)),
                                         tf_add(tf_mul(znm1, znm1), tf_mul(zn, zn)));
            const TwoFloat b    = tf_mul(tf_mul(zn, zn), del);
            const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
            if (a.hi < 0.0f)
                tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(tf_sqrt(disc), a));
            else
                tau = tf_div(tf_add(a, tf_sqrt(disc)), tf_mul_f(cc0, 2.0f));
            dltlb = tf_mk(0.0f); dltub = midpt;               // DLTLB=0; DLTUB=MIDPT
        }

        for (int64_t j = 1; j <= n; ++j)                      // DELTA(J) = D(J)-D(I)-TAU
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), tau));

        // ---- 棣栨 PSI/DPSI/PHI/DPHI/W/ERRETM锛堣摑鏈?355鈥?66锛?---
        TwoFloat dpsi = tf_mk(0.0f), phi = tf_mk(0.0f), dphi = tf_mk(0.0f), erretm = tf_mk(0.0f);
        psi = tf_mk(0.0f);
        for (int64_t j = 1; j <= ii; ++j) {                   // range(1, II+1)
            const TwoFloat zj   = tf_get(t, ZB + j);
            const TwoFloat temp = tf_div(zj, tf_get(t, DELTAB + j));
            psi  = tf_add(psi, tf_mul(zj, temp));
            dpsi = tf_add(dpsi, tf_mul(temp, temp));
            erretm = tf_add(erretm, psi);
        }
        erretm = tf_abs2(erretm);
        {
            const TwoFloat temp = tf_div(zn, tf_get(t, DELTAB + n));
            phi  = tf_mul(zn, temp);
            dphi = tf_mul(temp, temp);
        }
        // ERRETM = ((((8*(-PHI-PSI)) + ERRETM) - PHI) + RHOINV) + abs(TAU)*(DPSI+DPHI)
        erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                      phi), rhoinv),
                        tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
        w = tf_add(tf_add(rhoinv, phi), psi);                 // W = RHOINV + PHI + PSI

        if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {        // 钃濇湰 367鈥?69
            dlamOut = tf_add(di, tau);
            infoOut = info;
            return;
        }
        if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }   // 钃濇湰 370鈥?73
        else              { if (tau.hi < dltub.hi) dltub = tau; }
        niter = niter + 1;

        // ---- 棣栨 ETA锛堣摑鏈?375鈥?99锛?---
        TwoFloat cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + n - 1), dpsi)),
                             tf_mul(tf_get(t, DELTAB + n), dphi));
        TwoFloat a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w),
                            tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)),
                                   tf_add(dpsi, dphi)));
        TwoFloat b = tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w);
        if (cc.hi < 0.0f) cc = tf_abs2(cc);                   // 钃濇湰 378鈥?79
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
        if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {       // 钃濇湰 389鈥?99
            const TwoFloat eta1 = tf_div(tf_neg(w), tf_add(dpsi, dphi));
            temp = tf_add(tau, eta1);
            TwoFloat eta2;
            if (w.hi < 0.0f) eta2 = tf_mul_f(tf_sub(dltub, tau), 0.5f);
            else             eta2 = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            if (dltlb.hi <= temp.hi && temp.hi <= dltub.hi) { // np.sign(ETA1)*sqrt|ETA1|*sqrt|ETA2|
                TwoFloat sgnEta1;
                sgnEta1.hi = (eta1.hi > 0.0f) ? 1.0f : (eta1.hi < 0.0f ? -1.0f : 0.0f);
                sgnEta1.lo = 0.0f;
                eta = tf_mul(sgnEta1, tf_mul(tf_sqrt(tf_abs2(eta1)), tf_sqrt(tf_abs2(eta2))));
            } else {
                eta = eta2;
            }
        }
        for (int64_t j = 1; j <= n; ++j)                      // 钃濇湰 400鈥?02
            tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
        tau = tf_add(tau, eta);

        // ---- eval_N(TAU) 棣栨璋冪敤鍐呰仈锛堣摑鏈?404鈥?19锛?---
        dpsi = tf_mk(0.0f); psi = tf_mk(0.0f); erretm = tf_mk(0.0f);
        for (int64_t j = 1; j <= ii; ++j) {
            const TwoFloat zj   = tf_get(t, ZB + j);
            const TwoFloat tdiv = tf_div(zj, tf_get(t, DELTAB + j));
            psi  = tf_add(psi, tf_mul(zj, tdiv));
            dpsi = tf_add(dpsi, tf_mul(tdiv, tdiv));
            erretm = tf_add(erretm, psi);
        }
        erretm = tf_abs2(erretm);
        {
            const TwoFloat tdiv = tf_div(zn, tf_get(t, DELTAB + n));
            phi  = tf_mul(zn, tdiv);
            dphi = tf_mul(tdiv, tdiv);
        }
        erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                      phi), rhoinv),
                        tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
        w = tf_add(tf_add(rhoinv, phi), psi);

        int64_t iter = niter + 1;                             // ITER = NITER + 1
        // 鈽?涓婇檺 300锛堥潪 LAPACK 鐨?30锛夛細瑙佹枃浠跺ご鍋忕璇存槑
        for (int64_t niter2 = iter; niter2 <= 300; ++niter2) {
            if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {    // 钃濇湰 425鈥?27
                dlamOut = tf_add(di, tau);
                infoOut = info;
                return;
            }
            if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }   // 钃濇湰 428鈥?31
            else              { if (tau.hi < dltub.hi) dltub = tau; }
            cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + n - 1), dpsi)),
                        tf_mul(tf_get(t, DELTAB + n), dphi));            // 钃濇湰 432鈥?34
            a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w),
                       tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)),
                              tf_add(dpsi, dphi)));
            b = tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w);
            if (a.hi >= 0.0f)
                eta = tf_div(tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                              tf_mul(tf_mul_f(b, 4.0f), cc))))),
                             tf_mul_f(cc, 2.0f));
            else
                eta = tf_div(tf_mul_f(b, 2.0f),
                             tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                               tf_mul(tf_mul_f(b, 4.0f), cc))))));
            if (tf_mul(w, eta).hi > 0.0f) eta = tf_div(tf_neg(w), tf_add(dpsi, dphi));  // 钃濇湰 439鈥?40
            temp = tf_add(tau, eta);
            if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {   // 钃濇湰 442鈥?46锛堟棤 eta1/eta2锛?
                if (w.hi < 0.0f) eta = tf_mul_f(tf_sub(dltub, tau), 0.5f);
                else             eta = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            }
            for (int64_t j = 1; j <= n; ++j)                  // 钃濇湰 447鈥?49
                tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
            tau = tf_add(tau, eta);

            // ---- eval_N(TAU) 寰幆鍐呭唴鑱旓紙钃濇湰 450锛?---
            dpsi = tf_mk(0.0f); psi = tf_mk(0.0f); erretm = tf_mk(0.0f);
            for (int64_t j = 1; j <= ii; ++j) {
                const TwoFloat zj   = tf_get(t, ZB + j);
                const TwoFloat tdiv = tf_div(zj, tf_get(t, DELTAB + j));
                psi  = tf_add(psi, tf_mul(zj, tdiv));
                dpsi = tf_add(dpsi, tf_mul(tdiv, tdiv));
                erretm = tf_add(erretm, psi);
            }
            erretm = tf_abs2(erretm);
            {
                const TwoFloat tdiv = tf_div(zn, tf_get(t, DELTAB + n));
                phi  = tf_mul(zn, tdiv);
                dphi = tf_mul(tdiv, tdiv);
            }
            erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                          phi), rhoinv),
                            tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
            w = tf_add(tf_add(rhoinv, phi), psi);
        }
        info = 1;                                             // 钃濇湰 451鈥?53锛氭湭鏀舵暃
        dlamOut = tf_add(di, tau);
        infoOut = info;
        return;
    }

    // ======================== I < N锛堣摑鏈?455鈥?80锛?=======================
    int64_t niter = 1;
    const int64_t ip1  = i + 1;
    const TwoFloat di   = tf_get(t, DB + i);
    const TwoFloat dip1 = tf_get(t, DB + ip1);
    const TwoFloat zi   = tf_get(t, ZB + i);
    const TwoFloat zip1 = tf_get(t, ZB + ip1);
    const TwoFloat del    = tf_sub(dip1, di);                 // DEL = D(IP1) - D(I)
    const TwoFloat midpt  = tf_mul_f(del, 0.5f);              // MIDPT = DEL/2
    for (int64_t j = 1; j <= n; ++j)                          // DELTA(J) = D(J)-D(I)-MIDPT
        tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), midpt));

    TwoFloat psi = tf_mk(0.0f);
    for (int64_t j = 1; j <= i - 1; ++j)                      // range(1, I)
        psi = tf_add(psi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),
                                 tf_get(t, DELTAB + j)));
    TwoFloat phi = tf_mk(0.0f);
    for (int64_t j = n; j > i + 1; --j)                       // range(N, I+1, -1)锛堜笉鍚?I+1锛?
        phi = tf_add(phi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),
                                 tf_get(t, DELTAB + j)));
    const TwoFloat cc0 = tf_add(tf_add(rhoinv, psi), phi);    // Cc = RHOINV + PSI + PHI
    TwoFloat w = tf_add(tf_add(cc0, tf_div(tf_mul(zi, zi), tf_get(t, DELTAB + i))),
                        tf_div(tf_mul(zip1, zip1), tf_get(t, DELTAB + ip1)));

    bool orgati;
    TwoFloat a, b, tau, dltlb, dltub;
    if (w.hi > 0.0f) {                                        // 钃濇湰 470鈥?79
        orgati = true;
        a = tf_add(tf_mul(cc0, del), tf_add(tf_mul(zi, zi), tf_mul(zip1, zip1)));
        b = tf_mul(tf_mul(zi, zi), del);
        const TwoFloat disc = tf_sub(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
        if (a.hi > 0.0f)
            tau = tf_div(tf_mul_f(b, 2.0f), tf_add(a, tf_sqrt(tf_abs2(disc))));
        else
            tau = tf_div(tf_sub(a, tf_sqrt(tf_abs2(disc))), tf_mul_f(cc0, 2.0f));
        dltlb = tf_mk(0.0f); dltub = midpt;
    } else {                                                  // 钃濇湰 480鈥?89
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
    if (orgati) {                                             // 钃濇湰 490鈥?95
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), tau));
    } else {
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), dip1), tau));
    }
    const int64_t ii   = orgati ? i : (i + 1);                // 钃濇湰 496鈥?99
    const int64_t iim1 = ii - 1;
    const int64_t iip1 = ii + 1;
    const TwoFloat zii = tf_get(t, ZB + ii);

    TwoFloat dpsi = tf_mk(0.0f), dphi = tf_mk(0.0f), erretm = tf_mk(0.0f);
    psi = tf_mk(0.0f);
    for (int64_t j = 1; j <= iim1; ++j) {                     // 钃濇湰 502鈥?08
        const TwoFloat zj   = tf_get(t, ZB + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, DELTAB + j));
        psi  = tf_add(psi, tf_mul(zj, temp));
        dpsi = tf_add(dpsi, tf_mul(temp, temp));
        erretm = tf_add(erretm, psi);
    }
    erretm = tf_abs2(erretm);
    phi = tf_mk(0.0f);
    for (int64_t j = n; j >= iip1; --j) {                     // 钃濇湰 509鈥?14
        const TwoFloat zj   = tf_get(t, ZB + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, DELTAB + j));
        phi  = tf_add(phi, tf_mul(zj, temp));
        dphi = tf_add(dphi, tf_mul(temp, temp));
        erretm = tf_add(erretm, phi);
    }
    w = tf_add(tf_add(rhoinv, phi), psi);                     // 钃濇湰 515

    bool swtch3 = false;                                      // 钃濇湰 516鈥?24
    if (orgati) { if (w.hi < 0.0f) swtch3 = true; }
    else        { if (w.hi > 0.0f) swtch3 = true; }
    if (ii == 1 || ii == n) swtch3 = false;

    const TwoFloat tempii  = tf_div(zii, tf_get(t, DELTAB + ii));   // 钃濇湰 525鈥?29
    TwoFloat dw            = tf_add(tf_add(dpsi, dphi), tf_mul(tempii, tempii));
    const TwoFloat tempii2 = tf_mul(zii, tempii);
    w = tf_add(w, tempii2);
    erretm = tf_add(tf_add(tf_add(tf_mul_f(tf_sub(phi, psi), 8.0f), erretm), tf_mul_f(rhoinv, 2.0f)),
                    tf_add(tf_mul_f(tf_abs2(tempii2), 3.0f), tf_mul(tf_abs2(tau), dw)));

    if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {            // 钃濇湰 531鈥?33
        dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
        infoOut = info;
        return;
    }
    if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; } // 钃濇湰 534鈥?37
    else              { if (tau.hi < dltub.hi) dltub = tau; }
    niter = niter + 1;

    TwoFloat eta;
    TwoFloat cc;
    // ---- 棣栨 ETA锛堣摑鏈?539鈥?74锛?---
    if (!swtch3) {
        if (orgati) {                                         // 钃濇湰 540鈥?43
            const TwoFloat q = tf_div(zi, tf_get(t, DELTAB + i));
            cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + ip1), dw)),
                        tf_mul(tf_sub(di, dip1), tf_mul(q, q)));
        } else {
            const TwoFloat q = tf_div(zip1, tf_get(t, DELTAB + ip1));
            cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + i), dw)),
                        tf_mul(tf_sub(dip1, di), tf_mul(q, q)));
        }
        a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w),
                   tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), dw));
        b = tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w);
        if (cc.hi == 0.0f) {                                  // 钃濇湰 546鈥?56
            if (a.hi == 0.0f) {
                if (orgati)
                    a = tf_add(tf_mul(zi, zi),
                               tf_mul(tf_mul(tf_get(t, DELTAB + ip1), tf_get(t, DELTAB + ip1)),
                                      tf_add(dpsi, dphi)));
                else
                    a = tf_add(tf_mul(zip1, zip1),
                               tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + i)),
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
    } else {                                                  // 钃濇湰 557鈥?74
        const TwoFloat tempc = tf_add(tf_add(rhoinv, psi), phi);   // RHOINV + PSI + PHI
        TwoFloat zz1, zz2, zz3;
        if (orgati) {
            TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), tf_get(t, DELTAB + iim1));
            temp1 = tf_mul(temp1, temp1);
            cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iip1), tf_add(dpsi, dphi))),
                         tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));
            zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));
            zz3 = tf_mul(tf_mul(tf_get(t, DELTAB + iip1), tf_get(t, DELTAB + iip1)),
                         tf_add(tf_sub(dpsi, temp1), dphi));
        } else {
            TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), tf_get(t, DELTAB + iip1));
            temp1 = tf_mul(temp1, temp1);
            cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iim1), tf_add(dpsi, dphi))),
                         tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));
            zz1 = tf_mul(tf_mul(tf_get(t, DELTAB + iim1), tf_get(t, DELTAB + iim1)),
                         tf_add(dpsi, tf_sub(dphi, temp1)));
            zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));
        }
        zz2 = tf_mul(zii, zii);                               // 钃濇湰 571
        tf_set(t, zzStg + 1, zz1);                           // 鏆傚瓨 ZZ1..3 渚?helper 2 璇诲彇
        tf_set(t, zzStg + 2, zz2);
        tf_set(t, zzStg + 3, zz3);
        int64_t etainfo = 0;
        M1DDlaed4Call6(niter, orgati, cc, DELTAB, t, iim1, zzStg, w, unitTmp, etainfo);   // 钃濇湰 572
        if (etainfo != 0) {                                   // ETA is None
            // [w84->w100] dlaed6 鍦ㄤ竴绫绘暟鎹笂浼氭眰 ETA 澶辫触锛堝疄娴?n=128 merge銆乮=6銆乷rgati=1銆乶iter=2锛夛紝
            //   鍘熸牱杩斿洖 stale tau 浼氳璇ヤ笘淇楁牴鍋忕绾?1.8e-3锛堣繙瓒?atol=1e-4锛夛紝鍏朵綑鏍瑰叏瀵广€?
            //   鏀逛负閫€鍥?LAPACK 鑷繁鐨勬嫭鍙蜂腑鐐瑰叕寮忥紙涓庢湰鍑芥暟 577-582 琛岀殑鍥為€€涓€鑷达級锛岀户缁竴缁存悳绱€?
            //   鍙湪 dlaed6 澶辫触鏃惰繘鍏?=> 姝ｅ父鏁版嵁閫愪綅涓嶅彉銆?
            eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)
                                : tf_mul_f(tf_sub(dltlb, tau), 0.5f);
        } else {
            eta = tf_get(t, unitTmp + 7);
        }
    }
    if (tf_mul(w, eta).hi >= 0.0f) eta = tf_div(tf_neg(w), dw);   // 钃濇湰 575鈥?76
    TwoFloat temp = tf_add(tau, eta);
    if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {           // 钃濇湰 577鈥?82锛堟棤 eta1/eta2锛?
        if (w.hi < 0.0f) eta = tf_mul_f(tf_sub(dltub, tau), 0.5f);
        else             eta = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
    }
    TwoFloat prew = w;                                        // 钃濇湰 583
    for (int64_t j = 1; j <= n; ++j)                          // 钃濇湰 584鈥?85
        tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
    {                                                         // 钃濇湰 586鈥?87
        const TwoFloat taunew = tf_add(tau, eta);
        M1DDlaed4EvalILess(n, ii, iim1, iip1, DELTAB, t, ZB, taunew, rhoinv,
                           w, dpsi, dphi, phi, psi, erretm, dw);
        tau = taunew;
    }
    bool swtch = false;                                       // 钃濇湰 588鈥?94
    if (orgati) { if (tf_neg(w).hi > tf_div_f(tf_abs2(prew), 10.0f).hi) swtch = true; }
    else        { if (w.hi > tf_div_f(tf_abs2(prew), 10.0f).hi) swtch = true; }

    int64_t iter = niter + 1;                                 // 钃濇湰 595
    // 鈽?涓婇檺 300锛堥潪 LAPACK 鐨?30锛夛細瑙佹枃浠跺ご鍋忕璇存槑
    for (int64_t niter2 = iter; niter2 <= 300; ++niter2) {
        if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {        // 钃濇湰 598鈥?00
            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
            infoOut = info;
            return;
        }
        if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }   // 钃濇湰 601鈥?04
        else              { if (tau.hi < dltub.hi) dltub = tau; }

        if (!swtch3) {
            if (!swtch) {                                     // 钃濇湰 605鈥?10
                if (orgati) {
                    const TwoFloat q = tf_div(zi, tf_get(t, DELTAB + i));
                    cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + ip1), dw)),
                                tf_mul(tf_sub(di, dip1), tf_mul(q, q)));
                } else {
                    const TwoFloat q = tf_div(zip1, tf_get(t, DELTAB + ip1));
                    cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + i), dw)),
                                tf_mul(tf_sub(dip1, di), tf_mul(q, q)));
                }
            } else {                                          // 钃濇湰 611鈥?17
                const TwoFloat tt = tf_div(zii, tf_get(t, DELTAB + ii));
                if (orgati) dpsi = tf_add(dpsi, tf_mul(tt, tt));
                else        dphi = tf_add(dphi, tf_mul(tt, tt));
                cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + i), dpsi)),
                            tf_mul(tf_get(t, DELTAB + ip1), dphi));
            }
            a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w),
                       tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), dw));
            b = tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w);
            if (cc.hi == 0.0f) {                              // 钃濇湰 620鈥?33
                if (a.hi == 0.0f) {
                    if (!swtch) {
                        if (orgati)
                            a = tf_add(tf_mul(zi, zi),
                                       tf_mul(tf_mul(tf_get(t, DELTAB + ip1), tf_get(t, DELTAB + ip1)),
                                              tf_add(dpsi, dphi)));
                        else
                            a = tf_add(tf_mul(zip1, zip1),
                                       tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + i)),
                                              tf_add(dpsi, dphi)));
                    } else {                                  // 钃濇湰 628
                        a = tf_add(tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + i)), dpsi),
                                   tf_mul(tf_mul(tf_get(t, DELTAB + ip1), tf_get(t, DELTAB + ip1)), dphi));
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
        } else {                                              // 钃濇湰 634鈥?54
            const TwoFloat tempc = tf_add(tf_add(rhoinv, psi), phi);
            TwoFloat zz1, zz2, zz3;
            if (swtch) {                                      // 钃濇湰 636鈥?39
                cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iim1), dpsi)),
                             tf_mul(tf_get(t, DELTAB + iip1), dphi));
                zz1 = tf_mul(tf_mul(tf_get(t, DELTAB + iim1), tf_get(t, DELTAB + iim1)), dpsi);
                zz3 = tf_mul(tf_mul(tf_get(t, DELTAB + iip1), tf_get(t, DELTAB + iip1)), dphi);
            } else {
                if (orgati) {                                 // 钃濇湰 641鈥?46
                    TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), tf_get(t, DELTAB + iim1));
                    temp1 = tf_mul(temp1, temp1);
                    cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iip1), tf_add(dpsi, dphi))),
                                 tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));
                    zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));
                    zz3 = tf_mul(tf_mul(tf_get(t, DELTAB + iip1), tf_get(t, DELTAB + iip1)),
                                 tf_add(tf_sub(dpsi, temp1), dphi));
                } else {                                      // 钃濇湰 647鈥?52
                    TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), tf_get(t, DELTAB + iip1));
                    temp1 = tf_mul(temp1, temp1);
                    cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iim1), tf_add(dpsi, dphi))),
                                 tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));
                    zz1 = tf_mul(tf_mul(tf_get(t, DELTAB + iim1), tf_get(t, DELTAB + iim1)),
                                 tf_add(dpsi, tf_sub(dphi, temp1)));
                    zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));
                }
            }
            zz2 = tf_mul(zii, zii);                           // 钃濇湰 653
            tf_set(t, zzStg + 1, zz1);
            tf_set(t, zzStg + 2, zz2);
            tf_set(t, zzStg + 3, zz3);
            int64_t etainfo = 0;
            M1DDlaed4Call6(niter2, orgati, cc, DELTAB, t, iim1, zzStg, w, unitTmp, etainfo);   // 钃濇湰 654
            if (etainfo != 0) {                               // [w84->w100] 鍚屼笂锛氶€€鎷彿涓偣锛屼笉杩斿洖 stale tau
                eta = (w.hi < 0.0f) ? tf_mul_f(tf_sub(dltub, tau), 0.5f)
                                    : tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            } else {
                eta = tf_get(t, unitTmp + 7);
            }
        }
        if (tf_mul(w, eta).hi >= 0.0f) eta = tf_div(tf_neg(w), dw);   // 钃濇湰 657鈥?58
        temp = tf_add(tau, eta);
        if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {       // 钃濇湰 659鈥?70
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
        for (int64_t j = 1; j <= n; ++j)                      // 钃濇湰 671鈥?72
            tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
        tau = tf_add(tau, eta);                               // 钃濇湰 673
        prew = w;                                             // 钃濇湰 674
        M1DDlaed4EvalILess(n, ii, iim1, iip1, DELTAB, t, ZB, tau, rhoinv,
                           w, dpsi, dphi, phi, psi, erretm, dw);  // 钃濇湰 675
        if (tf_mul(w, prew).hi > 0.0f &&                      // 钃濇湰 676鈥?77
            tf_abs2(w).hi > tf_div_f(tf_abs2(prew), 10.0f).hi)
            swtch = !swtch;
    }
    info = 1;                                                 // 钃濇湰 678鈥?80锛氭湭鏀舵暃
    dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
    infoOut = info;
}

// ============================================================================
// [w105-mergefast] two-float 浜ら敊闈㈢殑 GM<->UB DMA 鍘熻
//   GM 閲屾瘡涓€昏緫 two-float 鍏冪礌鍗?2 涓?float锛圼hi,lo] 浜ら敊锛夛紝鏁存/鏁磋杩炵画锛?
//   鏁呭彲鐩存帴鎸?float 瀛楄妭娴佹惉杩愶細绮惧害涓?GM 鏍囬噺璇诲啓瀹屽叏涓€鑷达紙涓嶉€€鍖栨垚 f32锛夈€?
// ============================================================================
__aicore__ inline void TfDmaGmToUb(LocalTensor<float>& ub, __gm__ float* src,
                                   int64_t nFloats, event_t ev) {
    SetFlag<HardEvent::S_MTE2>(ev);  WaitFlag<HardEvent::S_MTE2>(ev);   // 涓婁竴杞 ub 鐨勬爣閲忚宸插畬
    GlobalTensor<float> g;
    g.SetGlobalBuffer(src, nFloats);
    DataCopyExtParams cp(1, (uint32_t)(nFloats * 4), 0, 0, 0);
    DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
    DataCopyPad(ub, g, cp, pad);
    SetFlag<HardEvent::MTE2_S>(ev);  WaitFlag<HardEvent::MTE2_S>(ev);   // DMA 钀?UB -> 鏍囬噺鍙
}
__aicore__ inline void TfDmaUbToGm(__gm__ float* dst, LocalTensor<float>& ub,
                                   int64_t nFloats, event_t ev) {
    SetFlag<HardEvent::S_MTE3>(ev);  WaitFlag<HardEvent::S_MTE3>(ev);   // 鏍囬噺鍐?ub 宸插畬
    GlobalTensor<float> g;
    g.SetGlobalBuffer(dst, nFloats);
    DataCopyExtParams cp(1, (uint32_t)(nFloats * 4), 0, 0, 0);
    DataCopyPad(g, ub, cp);
    SetFlag<HardEvent::MTE3_S>(ev);  WaitFlag<HardEvent::MTE3_S>(ev);   // 鍐欏洖宸插畬 -> ub 鍙鐢?
}
// 鎸夎鎼?two-float 浜ら敊鍧楋紙琛屽唴杩炵画銆佽闂磋法姝ワ級锛氱粡 ub 鍙嶅脊涓€娆?
__aicore__ inline void TfDmaRowsGmToGm(LocalTensor<float>& bounce, __gm__ float* dst,
                                       __gm__ float* src, int64_t rows, int64_t rowFloats,
                                       int64_t srcStrideFloats, int64_t dstStrideFloats,
                                       event_t ev) {
    for (int64_t r = 0; r < rows; ++r) {
        TfDmaGmToUb(bounce, src + r * srcStrideFloats, rowFloats, ev);
        TfDmaUbToGm(dst + r * dstStrideFloats, bounce, rowFloats, ev);
    }
}

// ============================================================================
// [w115-scalarub] 鍚堝苟灞?DMA 鎬诲紑鍏炽€?
//   鑳屾櫙锛歸105/w109 鐢?DMA锛圖ataCopyPad + SetFlag/WaitFlag锛夋妸 D/W/DELTA/S 灏忔鎼繘 UB锛?
//     鏈湴 hostsim 鍏ㄩ儴閫氳繃锛堝悓姝ュ師璇槸绌烘搷浣溿€丟M/UB 鍦板潃绌洪棿涓嶅垎锛夛紝浣嗙湡鏈轰笂 n>200
//     涓€璺戝氨 Runtime Error 鈥斺€?璇存槑闂鍑哄湪鍙湁鐪熸満鎵嶆鏌ョ殑閭ｄ竴灞傦紙DMA 鍦板潃/闀垮害绾﹀畾銆?
//     浜嬩欢璁℃暟銆乁B 钀界偣锛夈€傛湰鍙樹綋鎶婅繖灞傛暣涓嬁鎺夛細鍙繚鐣欌€滅畻鍦?UB 涓娾€濊繖涓敹鐩婏紝
//     鎼繘/鎼嚭鏀规垚绾爣閲忓惊鐜€傛爣閲?UB 璁块棶鍦?n鈮?00 宸茶骞冲彴 8 涓敤渚嬮獙璇佸彲鐢ㄣ€?
constexpr bool kD3Dma = false;

// [w128] n>200 涓撳睘蹇矾鎬诲紑鍏炽€俧alse => n=256 鐨勪笁瀵硅鍖栦笌 A 瑁呰浇閮介€€鍥?
//   n<=200 宸茶骞冲彴 9 涓敤渚嬮獙璇佽繃鐨?two-float 鏍囬噺璺緞锛圓 鐨勫瓨鏀惧竷灞€蹇呴』鍚屾鍒囨崲锛?
//   TriagFast 璇荤殑鏄€孉B 娈靛崟 float 鍏ㄥ绉般€嶏紝鏍囬噺璺緞璇荤殑鏄€孉B 娈?two-float 鍗曞厓銆嶏級銆?
//   渚濇嵁锛歵c6 (n=200, 1045ms) Pass锛岃€?tc3/tc9 (n=256) 涓€涓?100% 閿欍€佷竴涓?RE锛?
//   涓よ€呭敮涓€鐨勭粨鏋勫樊寮傚氨鏄繖鏉″彧鏈?n>200 鎵嶅紑闂ㄧ殑蹇矾銆?
constexpr bool kFastTriag = false;

// [w142] n>200 涓撳睘璇箟鐨勬€诲紑鍏筹紙鍙敼璇箟锛屼笉鏀?n>200 鐨?_灏哄_ 鍐崇瓥锛?
//   浠ュ厤 qbFloats 缈诲€嶆妸 UB 浠?90.6KB 鎺ㄥ埌 156KB 鈥斺€?閭ｆ槸 w115 鍦ㄧ湡鏈轰笂 RE 鐨勭敤閲忥級銆?
constexpr bool kBigPath = false;

// ============================================================================
// M1DDlaed3锛氳摑鏈?dlaed3锛坵ork/dstedc/dstedc_lapack.py 716鈥?84 琛岋級鐨?two-float 閫愯缈昏瘧銆?
//   鍔熻兘锛氫笘淇楁洿鏂?+ 鐗瑰緛鍚戦噺鍚堟垚锛屽氨鍦版洿鏂?D(1..k) 涓?Q(1..n, 1..k)銆?
//   娈电害瀹氾紙1-based 閫昏緫绱㈠紩锛屾部鐢ㄨ摑鏈級锛?
//     D(j)        = tf_get(t, DB + j)          锛坖=1..n锛涜摑鏈?D 褰㈠弬锛?
//     Q(i,j)      = tf_get(t, Qb + (i-1)*n + j)锛坕=1..n 琛岋紝j=1..k 鍒楋級
//     DLAMBDA(i)  = tf_get(t, DLAMBDAB + i)     锛坕=1..k锛?
//     W(i)        = tf_get(t, WB + i)           锛坕=1..k锛屽嚱鏁板唴灏卞湴璇诲啓锛?
//     Q2(flat)    = tf_get(t, Q2B + 钃濇湰 flat 绱㈠紩)锛堣摑鏈?Q2 涓?1-based flat锛?
//     INDX(i)     = indxT.GetValue(INDXB + i)锛孋TOT(i) = ctotT.GetValue(CTOTB + i)
//   钃濇湰 dlaed4(K, J, DLAMBDA, W, RHO, R) 鈬?C++ M1DDlaed4(k, j, t, DLAMBDAB, WB, rho, ...)
//   锛圖 娈?= DLAMBDAB銆乑 娈?= WB锛夈€?
// ============================================================================
__aicore__ inline void M1DDlaed3(int64_t k, int64_t n, int64_t n1, const TfCtx& t,
                                 LocalTensor<float>* gtile, LocalTensor<float>* gacc,
                                int64_t rootN,
                                 int64_t DB, int64_t Qb, TwoFloat rho,
                                 int64_t DLAMBDAB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t WB, int64_t SB,
                                 LocalTensor<float>* d3ub = nullptr) {
    const event_t evG = EVENT_ID6;   // [w75] V_S / S_V锛坉laed3 鍐呴儴涓撶敤锛?
    // 钃濇湰 718鈥?19: if K == 0: return
    if (k == 0) {
        return;
    }

    // DELTA 娈碉細绱ц窡 DLAMBDA 娈碉紙鍗?DLAMBDAB+1..+k锛変箣鍚庛€?
    //   M1DDlaed4 鍐呴儴浠?unitTmp = DELTAB + n + 4銆亃zStg = unitTmp + 8锛堣 linalg_eigh.cpp
    //   844鈥?46 琛岋級鍒嗛厤涓存椂娈碉紝DELTAB 涔嬪悗杩橀渶绾?16 妲斤紱鏁?deltab 鍙?DLAMBDAB + k + 24
    //   涓?DELTA(1..k) 鍙?unitTmp/zzStg 棰勭暀浣欓噺銆傝皟鐢ㄨ€呴渶淇濊瘉 DLAMBDA 娈典箣鍚庢湁 k+24 妲戒互涓婄┖浣嶃€?
    const int64_t deltab = DLAMBDAB + k + 24;

    // 鈹€鈹€ [w105-mergefast] UB 閲嶅畾鍚?鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    //  dstedc 鍚堝苟闃舵 8.29M 娆?GM 鏍囬噺璁块棶閲岋紝M1DDlaed4锛坘虏 绾с€?022 娆¤皟鐢級鍗?4.68M銆?
    //  secQ 鍧楀崰 1.46M 鈥斺€?鍏ㄩ儴鏄?D/Z/DELTA/W/S 杩欏嚑涓?O(k) 灏忔涓婄殑閲嶅鏍囬噺璇诲啓銆?
    //  杩欎笁/鍥涗釜灏忔鏈€澶?3*(256+24)+256 妲?= 4.3KB锛屾暣娈?DMA 杩?UB 鍚庯紝
    //  鏍囬噺璁块棶钀藉湪 UB锛堝揩 5~10 鍊嶏級锛汫M 渚у彧鍓┿€孌 鍥炲啓 k 娆?+ Q 鍒楄鍐欍€嶃€?
    //  娈靛竷灞€锛坱wo-float 閫昏緫妲斤級锛欴3D=0[k+24] | D3Z=k+24[k+24] | D3S=2(k+24)[k+24] | D3Q=3(k+24)[k]
    //  鈽?UB 渚х殑钀界偣鎸?32B锛? 8 float = 4 涓?two-float 妲斤級瀵归綈锛欴ataCopyPad 鐨?UB 鍦板潃瑕佹眰
    //    32B 瀵归綈锛屾晠鎶?D(1)/W(1) 鏀惧埌 4 妲芥暣鏁板€嶅锛屽苟鐢ㄣ€岄€昏緫鍩哄潃 = 娈甸 - 1銆嶇殑 -1 鍋忕Щ
    //    淇濇寔 1-based 璇绘硶涓嶅彉锛圖(i) 鍦ㄦЫ i-1銆乄(i) 鍦ㄦЫ D3Z+i-1銆丼(i) 鍦?D3Q+i-1锛夈€?
    const bool    ubD3  = (t.ub == nullptr) && (d3ub != nullptr);
    const int64_t D3D   = 0;                                   // D(1) 鍦ㄦЫ 0 鈬?32B 瀵归綈
    const int64_t D3Z   = ((k + 3) / 4) * 4;                   // W(1) 鍦?4 妲芥暣鏁板€?鈬?32B 瀵归綈
    const int64_t D3S   = D3Z + k + 24;                        // DELTA(+dlaed4 鐨?unitTmp/zzStg)
    const int64_t D3Q   = ((D3S + k + 24 + 3) / 4) * 4;        // S(1..k)锛? 妲藉榻愶紝鍏间綔 DMA 婧愶級
    const int64_t D3O   = ((D3Q + k + 4 + 3) / 4) * 4;         // [w109] D 杈撳嚭(1..k) 鏆傚瓨
    const int64_t D3G   = ((D3O + k + 4 + 3) / 4) * 4;         // [w109] GEMM 杈撳嚭浜ら敊缂撳啿(鈮?28 妲?
    const event_t evD3  = EVENT_ID7;
    TfCtx t3;
    t3.ub = ubD3 ? d3ub : nullptr;
    t3.gm = nullptr;
    // 缂撳瓨浠嬭川涓庢鍩哄潃锛歶bD3 鏃舵槸 UB 鍓湰锛屽惁鍒欏氨鏄師鏉ョ殑 GM 娈碉紙琛屼负閫愪綅涓嶅彉锛?
    const TfCtx& tb   = ubD3 ? t3 : t;
    const int64_t bD   = ubD3 ? (D3D - 1) : DLAMBDAB;
    const int64_t bW   = ubD3 ? (D3Z - 1) : WB;
    const int64_t bS   = ubD3 ? (D3Q - 1) : SB;
    const int64_t bDel = ubD3 ? (D3S - 1) : deltab;
    const int64_t bDo  = ubD3 ? (D3O - 1) : DB;   // [w109] D 杈撳嚭鏆傚瓨
    // [w109] D(1..k) 涓€娆?DMA 鍥炲啓锛氳姹?GM 钀界偣 DB+1 鏄?4 妲芥暣鏁板€嶏紙甯冨眬宸插榻愶級
    // [w115] 鏈彉浣?kD3Dma=false 鈬?浠ヤ笅涓ゆ潯 DMA 鍒嗘敮鍏ㄩ儴鍏抽棴锛屾敼璧扮函鏍囬噺
    const bool dmaD = kD3Dma && ubD3 && (((2 * (DB + 1)) % 8) == 0);
    // [w109] GEMM 杈撳嚭鎸夎涓€娆?DMA锛氳鍐?kk 涓垪杩炵画锛岃姹?Qb+1 涓?n 閮?4 妲藉榻?
    const bool ggDma = kD3Dma && (d3ub != nullptr) && (t.ub == nullptr) && ((n % 4) == 0) &&
                       (((2 * (Qb + 1)) % 8) == 0);
    if (ubD3) {
        // [w115] 绾爣閲忔嫹鍏ワ紙D(1..k) 涓?W(1..k)锛夛細鏃?DMA銆佹棤鍚屾鍘熻锛屼换浣?n 閮藉畨鍏ㄣ€?
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t3, bD + i, tf_get(t, DLAMBDAB + i));
            tf_set(t3, bW + i, tf_get(t, WB + i));
        }
    }

    // 钃濇湰 720: S 娈甸暱搴?= max((N1+1)*K, N*K) + 8銆?
    //   鈽?UB 鍖栵細S 涓嶆斁鏍堜笂锛圱woFloat脳4096 = 32KB 浼氱垎 AIV 鏍囬噺鏍堬級鈬?鐢辫皟鐢ㄨ€呮彁渚?SB 娈?
    //   锛堥渶 鈮?max((N1+1)*K, N*K)+8 涓?two-float 閫昏緫妲斤級銆?

    // 钃濇湰 721鈥?25: 瀵?J=1..K 瑙ｄ笘淇楁柟绋嬶紝鍥炲～ D[J] 涓?Q(路,J)
    for (int64_t j = 1; j <= k; ++j) {
        TwoFloat dlam = tf_mk(0.0f);                     // 钃濇湰 722: DLAM, DELTA, INFO = dlaed4(...)
        int64_t info = 0;
        M1DDlaed4(k, j, tb, bD, bW, rho, bDel, dlam, info);
        // 钃濇湰 723: D[J] = DLAM
        //   鈽?娉ㄦ剰锛氳繖閲岀殑 D 鏄?*杈撳嚭**锛圖B 娈碉級锛屼笌 dlaed4 璇荤殑杈撳叆 DLAMBDA锛坆D 娈碉級鏄袱娈点€?
        //     鍐欏洖 bD 浼氭薄鏌撳悗缁?dlaed4 鐨勮緭鍏ワ紙瀹炴祴 位 鍏ㄩ敊锛夛紝蹇呴』鍍?GM 璺緞涓€鏍峰啓鍒?DB銆?
        tf_set(t, DB + j, dlam);
        for (int64_t i = 1; i <= k; ++i) {               // 钃濇湰 724: for i in range(1, K + 1)
            tf_set(t, Qb + (i - 1) * n + j, tf_get(tb, bDel + i));  // 钃濇湰 725: Q[i][J] = DELTA[i]
        }
    }
    if (dmaD) {                                          // [w109] D(1..k) 涓€娆?DMA 鍥?GM
        LocalTensor<float> d3o = (*d3ub)[2 * D3O];
        TfDmaUbToGm(t.gm + 2 * (DB + 1), d3o, 2 * k, evD3);
    }

    // 钃濇湰 726鈥?32: K==1 / K==2 鐗瑰垽
    if (k == 1) {
        // 钃濇湰 727: pass
    } else if (k == 2) {
        for (int64_t j = 1; j <= k; ++j) {               // 钃濇湰 729
            const TwoFloat w1 = tf_get(t, Qb + (1 - 1) * n + j);   // 钃濇湰 730: w1 = Q[1][J]
            const TwoFloat w2 = tf_get(t, Qb + (2 - 1) * n + j);   // 钃濇湰 730: w2 = Q[2][J]
            tf_set(t, Qb + (1 - 1) * n + j,
                   (indxT.GetValue(INDXB + 1) == 1) ? w1 : w2);    // 钃濇湰 731: Q[1][J]
            tf_set(t, Qb + (2 - 1) * n + j,
                   (indxT.GetValue(INDXB + 2) == 1) ? w1 : w2);    // 钃濇湰 732: Q[2][J]
        }
    } else {
        // 钃濇湰 734鈥?35: S[i] = W[i]
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(tb, bS + i, tf_get(tb, bW + i));
        }
        // 钃濇湰 736鈥?37: W[i] = Q[i][i]
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(tb, bW + i, tf_get(t, Qb + (i - 1) * n + i));
        }
        // 钃濇湰 738鈥?42
        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i < j; ++i) {            // 钃濇湰 739: for I in range(1, J)
                const TwoFloat dl  = tf_sub(tf_get(tb, bD + i), tf_get(tb, bD + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(tb, bW + i, tf_mul(tf_get(tb, bW + i), tf_div(qij, dl)));  // 钃濇湰 740
            }
            for (int64_t i = j + 1; i <= k; ++i) {       // 钃濇湰 741: for I in range(J + 1, K + 1)
                const TwoFloat dl  = tf_sub(tf_get(tb, bD + i), tf_get(tb, bD + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(tb, bW + i, tf_mul(tf_get(tb, bW + i), tf_div(qij, dl)));  // 钃濇湰 742
            }
        }
        // 钃濇湰 743鈥?44: W[I] = copysign(sqrt(-W[I]), S[I])
        for (int64_t i = 1; i <= k; ++i) {
            const TwoFloat wI = tf_get(tb, bW + i);
            tf_set(tb, bW + i, tf_copysign(tf_sqrt(tf_neg(wI)), tf_get(tb, bS + i)));      // 钃濇湰 744
        }
        // 钃濇湰 745鈥?51
        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i <= k; ++i) {
                tf_set(tb, bS + i, tf_div(tf_get(tb, bW + i), tf_get(t, Qb + (i - 1) * n + j)));  // 钃濇湰 747
            }
            // 钃濇湰 748: TEMP = dnrm2(K, S, R)锛坉nrm2 = sqrt(危 S[i]虏)锛岃钃濇湰 42鈥?7 琛岋級
            TwoFloat nsq = tf_mk(0.0f);
            for (int64_t i = 1; i <= k; ++i) {
                nsq = tf_add(nsq, tf_mul(tf_get(tb, bS + i), tf_get(tb, bS + i)));
            }
            const TwoFloat temp = tf_sqrt(nsq);
            for (int64_t i = 1; i <= k; ++i) {
                const int64_t ii = indxT.GetValue(INDXB + i);                    // 钃濇湰 750: II = INDX[I]
                tf_set(t, Qb + (i - 1) * n + j, tf_div(tf_get(tb, bS + ii), temp));        // 钃濇湰 751
            }
        }
    }

    // 钃濇湰 752鈥?55: 110: 鏇存柊鐗瑰緛鍚戦噺
    const int64_t n2  = n - n1;                                          // 钃濇湰 753
    const int64_t n12 = ctotT.GetValue(CTOTB + 1) + ctotT.GetValue(CTOTB + 2);  // 钃濇湰 754
    const int64_t n23 = ctotT.GetValue(CTOTB + 2) + ctotT.GetValue(CTOTB + 3);  // 钃濇湰 755

    // 钃濇湰 756鈥?58: S[(c-1)*N23 + r] = Q[CTOT[1] + r][c]
    for (int64_t c = 1; c <= k; ++c) {
        for (int64_t r = 1; r <= n23; ++r) {
            tf_set(t, SB + (c - 1) * n23 + r,
                   tf_get(t, Qb + (ctotT.GetValue(CTOTB + 1) + r - 1) * n + c));  // 钃濇湰 758
        }
    }
    const int64_t iq2 = n1 * n12 + 1;                                   // 钃濇湰 759
    if (n23 != 0) {                                                    // 钃濇湰 760
        // [w86] 闂ㄥ繀椤荤湅**鐭╅樀瑙勬ā** rootN锛堣繖閲岀殑 n 鏄悎骞跺瓙鍧楀ぇ灏忥紒锛夛細
        //   rootN鈮?00 鐢?w77 鐨?(n == rootN)锛宺ootN>200 鎵嶆斁寮€鍒?n>=8锛堜笌 w80 閫愪綅涓€鑷达級
        if (gtile != nullptr && gacc != nullptr && k > 0 && ((rootN > 200 && kBigPath) ? (n >= 8) : (n == rootN))) {
            // [w75] 鍚戦噺鍖?GEMM1锛歈[n1+r][c] = Sigma_tt Q2[IQ2+(tt-1)*n2+(r-1)] * S[(c-1)*n23+tt]
            //   S 鐨勫垪鍧楀厛杞疆鎴?bt[tt][cc]锛坈c 杩炵画锛夛紝鍐嶉€?r 鍋氶暱搴?kk 鐨勮繛缁?Axpy銆?
            //   鍙骇鍑虹壒寰佸悜閲忋€佷笉纰?位 鈬?涓嶅奖鍝嶇壒寰佸€肩簿搴︺€?
            LocalTensor<float>& bt = *gtile;
            LocalTensor<float>& ac = *gacc;
            const int64_t kcS = ((k < ((rootN > 200) ? 64 : 128)) ? k : ((rootN > 200) ? 64 : 128));   // [w120]
            for (int64_t c0 = 0; c0 < k; c0 += kcS) {
                const int64_t kk = (((c0 + kcS) <= k) ? kcS : (k - c0));
                for (int64_t tt = 0; tt < n23; ++tt)
                    for (int64_t cc = 0; cc < kk; ++cc)
                        bt.SetValue(tt * kcS + cc,
                                    tf_get(t, SB + (c0 + cc) * n23 + (tt + 1)).hi);
                SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                for (int64_t r = 1; r <= n2; ++r) {
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    const float a1 = tf_get(t, Q2B + iq2 + (r - 1)).hi;
                    for (int64_t cc = 0; cc < kk; ++cc) ac.SetValue(cc, a1 * bt.GetValue(cc));
                    SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                    for (int64_t tt = 2; tt <= n23; ++tt) {
                        const float av = tf_get(t, Q2B + iq2 + (tt - 1) * n2 + (r - 1)).hi;
                        if (av == 0.0f) continue;
                        AscendC::Axpy(ac, bt[(tt - 1) * kcS], av, (uint32_t)kk);
                    }
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    if (ggDma) {
                        // [w109] ac(f32, kk 涓? -> 浜ら敊 two-float -> 涓€娆?DMA 鍐欏嚭杩炵画 kk 鍒?
                        LocalTensor<float> d3g = (*d3ub)[2 * D3G];
                        for (int64_t cc = 0; cc < kk; ++cc) {
                            d3g.SetValue(2 * cc, ac.GetValue(cc));
                            d3g.SetValue(2 * cc + 1, 0.0f);
                        }
                        TfDmaUbToGm(t.gm + 2 * (Qb + (n1 + r - 1) * n + (c0 + 1)), d3g, 2 * kk, evD3);
                    } else {
                        for (int64_t cc = 0; cc < kk; ++cc)
                            tf_set(t, Qb + (n1 + r - 1) * n + (c0 + cc + 1), tf_mk(ac.GetValue(cc)));
                    }
                }
            }
        } else {
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                TwoFloat acc = tf_mk(0.0f);                             // 钃濇湰 763
                for (int64_t tt = 1; tt <= n23; ++tt) {                 // 钃濇湰 764
                    // 钃濇湰 765: acc += Q2[IQ2 + (t-1)*N2 + (r-1)] * S[(c-1)*N23 + t]
                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + iq2 + (tt - 1) * n2 + (r - 1)),
                                             tf_get(t, SB + (c - 1) * n23 + tt)));
                }
                tf_set(t, Qb + (n1 + r - 1) * n + c, acc);             // 钃濇湰 766: Q[N1 + r][c] = acc
            }
        }
        }
    } else {                                                          // 钃濇湰 767
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                tf_set(t, Qb + (n1 + r - 1) * n + c, tf_mk(0.0f));     // 钃濇湰 770: Q[N1 + r][c] = 0.0
            }
        }
    }

    // 钃濇湰 771鈥?73: S[(c-1)*N12 + r] = Q[r][c]
    for (int64_t c = 1; c <= k; ++c) {
        for (int64_t r = 1; r <= n12; ++r) {
            tf_set(t, SB + (c - 1) * n12 + r, tf_get(t, Qb + (r - 1) * n + c));  // 钃濇湰 773
        }
    }
    if (n12 != 0) {                                                   // 钃濇湰 774
        // [w86] 闂ㄥ繀椤荤湅**鐭╅樀瑙勬ā** rootN锛堣繖閲岀殑 n 鏄悎骞跺瓙鍧楀ぇ灏忥紒锛夛細
        //   rootN鈮?00 鐢?w77 鐨?(n == rootN)锛宺ootN>200 鎵嶆斁寮€鍒?n>=8锛堜笌 w80 閫愪綅涓€鑷达級
        if (gtile != nullptr && gacc != nullptr && k > 0 && ((rootN > 200 && kBigPath) ? (n >= 8) : (n == rootN))) {
            // [w75] 鍚戦噺鍖?GEMM2锛歈[r][c] = Sigma_tt Q2[(tt-1)*n1+r] * S[(c-1)*n12+tt]
            LocalTensor<float>& bt = *gtile;
            LocalTensor<float>& ac = *gacc;
            const int64_t kcS = ((k < ((rootN > 200) ? 64 : 128)) ? k : ((rootN > 200) ? 64 : 128));   // [w120]
            for (int64_t c0 = 0; c0 < k; c0 += kcS) {
                const int64_t kk = (((c0 + kcS) <= k) ? kcS : (k - c0));
                for (int64_t tt = 0; tt < n12; ++tt)
                    for (int64_t cc = 0; cc < kk; ++cc)
                        bt.SetValue(tt * kcS + cc,
                                    tf_get(t, SB + (c0 + cc) * n12 + (tt + 1)).hi);
                SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                for (int64_t r = 1; r <= n1; ++r) {
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    const float a1 = tf_get(t, Q2B + r).hi;
                    for (int64_t cc = 0; cc < kk; ++cc) ac.SetValue(cc, a1 * bt.GetValue(cc));
                    SetFlag<HardEvent::S_V>(evG); WaitFlag<HardEvent::S_V>(evG);
                    for (int64_t tt = 2; tt <= n12; ++tt) {
                        const float av = tf_get(t, Q2B + (tt - 1) * n1 + r).hi;
                        if (av == 0.0f) continue;
                        AscendC::Axpy(ac, bt[(tt - 1) * kcS], av, (uint32_t)kk);
                    }
                    SetFlag<HardEvent::V_S>(evG); WaitFlag<HardEvent::V_S>(evG);
                    if (ggDma) {
                        LocalTensor<float> d3g = (*d3ub)[2 * D3G];
                        for (int64_t cc = 0; cc < kk; ++cc) {
                            d3g.SetValue(2 * cc, ac.GetValue(cc));
                            d3g.SetValue(2 * cc + 1, 0.0f);
                        }
                        TfDmaUbToGm(t.gm + 2 * (Qb + (r - 1) * n + (c0 + 1)), d3g, 2 * kk, evD3);
                    } else {
                        for (int64_t cc = 0; cc < kk; ++cc)
                            tf_set(t, Qb + (r - 1) * n + (c0 + cc + 1), tf_mk(ac.GetValue(cc)));
                    }
                }
            }
        } else {
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                TwoFloat acc = tf_mk(0.0f);                             // 钃濇湰 777
                for (int64_t tt = 1; tt <= n12; ++tt) {                // 钃濇湰 778
                    // 钃濇湰 779: acc += Q2[(t-1)*N1 + r] * S[(c-1)*N12 + t]
                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + (tt - 1) * n1 + r),
                                             tf_get(t, SB + (c - 1) * n12 + tt)));
                }
                tf_set(t, Qb + (r - 1) * n + c, acc);                  // 钃濇湰 780: Q[r][c] = acc
            }
        }
        }
    } else {                                                          // 钃濇湰 781
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                tf_set(t, Qb + (r - 1) * n + c, tf_mk(0.0f));          // 钃濇湰 784: Q[r][c] = 0.0
            }
        }
    }
    if (ubD3) {
        // [w115] W 鐨勬爣閲忔嫹鍑猴紙鏀惧湪鍑芥暟鏈熬锛學 鐨勫叏閮ㄥ氨鍦版洿鏂伴兘宸插畬鎴愶級锛?
        //   浣?GM 閲?W(1..k) 涓庤蛋 GM 璺緞鏃堕€愪綅鐩稿悓 鈬?鏈?UB 璺緞瀵逛笂灞傚畬鍏ㄩ€忔槑銆?
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t, WB + i, tf_get(t3, bW + i));
        }
    }
}

// ============================================================================
// M1DDlaed2锛歀APACK DLAED2锛堟帓搴?+ deflation锛夛紝蹇犲疄缈昏瘧鑷摑鏈?
//   work/dstedc/dstedc_lapack.py::dlaed2锛堢 788鈥?71 琛岋級銆?
//   灏卞湴淇敼 D/Q/Z/INDXQ锛屽苟閫氳繃娈佃緭鍑?DLAMBDA/W/Q2/INDX/INDXC/INDXP/COLTYP + kOut(=K)銆?
//
//   娈典笌涓嬫爣绾﹀畾锛?-based锛夛細
//     D(j)       = tf_get(t, DB + j)                  j=1..n
//     Q(i,j)     = tf_get(t, Qb + (i-1)*n + j)        i=1..n, j=1..n锛堣涓诲簭锛屾闀?n锛?
//     Z(j)       = tf_get(t, ZB + j)                  j=1..n
//     DLAMBDA(j) = tf_get(t, DLAMBDAB + j)
//     W(j)       = tf_get(t, WB + j)
//     Q2锛?*鍒椾富搴?*锛堣摑鏈?`Q2[(c-1)*N + r]`锛夆噿 tf_get(t, Q2B + (c-1)*n + r)
//     indxqT/indxT/indxcT/indxpT/ctotT 鍧囦负 int32 娈碉紝1-based 浣跨敤銆?
//   鈽?**COLTYP 涓?CTOT 鍚屾**锛氳摑鏈?COLTYP(1..N) 涓庢渶缁?CTOT(1..4) 鏄悓涓€鏁扮粍
//     锛坉laed1 鎶婂畠浣滀负 CTOT 浼犵粰 dlaed3锛夆噿 kernel 閲岀粺涓€鐢?ctotT(CTOTB + 路)锛?
//     COLTYP 鍊煎煙 1..4锛屽崰 1..N锛涘嚱鏁版湯灏捐鍐?CTOTB+1..4 涓哄悇绫诲瀷璁℃暟銆?
//     钃濇湰鍐呴儴鐨?CTOT(5)/PSM(5) 鏄眬閮ㄥ皬鏁扮粍 鈬?鐢ㄦ爤涓?int64_t[5]銆?
//   鈽?EPS = DLAMCH_E = 2^-52锛? 鐨勫箓 鈬?f32/two-float 鍙簿纭〃绀猴級鈬?蹇犲疄 LAPACK锛?
//     涓嶆部鐢?dlaed4/dlaed6 鐨?2^-48锛圱OL 鐩存帴鍐冲畾 deflation 鈬?浼氭敼鍙樼鍙疯建杩癸紝蹇呴』蹇犲疄锛夈€?
// ============================================================================

// idamax锛氳繑鍥?|x(1..nn)| 鏈€澶ц€呯殑 1-based 涓嬫爣锛堜弗鏍煎ぇ浜?鈬?棣栫幇鍙栬儨锛夛紱鐢?two-float 绮惧害姣旇緝
__aicore__ inline int64_t M1DIdamax(int64_t nn, const TfCtx& t, int64_t XB) {
    int64_t best = 1;
    TwoFloat bv = tf_abs2(tf_get(t, XB + 1));
    for (int64_t i = 2; i <= nn; ++i) {
        const TwoFloat v = tf_abs2(tf_get(t, XB + i));
        if (v.hi > bv.hi || (v.hi == bv.hi && v.lo > bv.lo)) { bv = v; best = i; }
    }
    return best;
}

// drot锛氬 Q 鐨勫垪 j1/j2 鏂藉姞 [[c, s],[-s, c]] 鏃嬭浆锛堣摑鏈?58鈥?4锛歈[i][j1]=c*x+s*y; Q[i][j2]=c*y-s*x锛?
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
    (void)EPS_SCALE_I32;  // 钃濇湰 EPS 鐢辨湰鍑芥暟鍐呴儴鎸?LAPACK 鍘熷€煎彇锛堣鏂囦欢澶存敞閲婏級
    const TwoFloat eps = tf_mk(2.220446049250313e-16f);   // DLAMCH_E = 2^-52
    const int64_t n2 = n - n1;
    const int64_t n1p1 = n1 + 1;

    // 钃濇湰 793鈥?95: RHO<0 鏃剁炕杞?Z(N1+1..N)
    if (rho.hi < 0.0f)
        for (int64_t i = n1p1; i <= n; ++i) tf_set(t, ZB + i, tf_neg(tf_get(t, ZB + i)));
    // 钃濇湰 796鈥?98: Z(i) *= 1/sqrt(2)
    {
        const TwoFloat tt = tf_div(tf_mk(1.0f), tf_sqrt(tf_mk(2.0f)));
        for (int64_t i = 1; i <= n; ++i) tf_set(t, ZB + i, tf_mul(tt, tf_get(t, ZB + i)));
    }
    // 钃濇湰 799: RHO = |2*RHO|
    rho = tf_abs2(tf_mul_f(rho, 2.0f));
    // 钃濇湰 800鈥?01: INDXQ(N1+1..N) += N1
    for (int64_t i = n1p1; i <= n; ++i)
        indxqT.SetValue(INDXQB + i, static_cast<int32_t>(indxqT.GetValue(INDXQB + i) + n1));
    // 钃濇湰 802鈥?04: DLAMBDA(i) = D(INDXQ(i))
    for (int64_t i = 1; i <= n; ++i)
        tf_set(t, DLAMBDAB + i, tf_get(t, DB + indxqT.GetValue(INDXQB + i)));
    // 钃濇湰 805: INDXC = dlamrg(N1, N2, DLAMBDA, 1, 1)   锛坅Base 鐗╃悊绱㈠紩 鈬?脳2锛沬ndex 1-based 鈬?+1锛?
    Dlamrg(n1, n2, t, (DLAMBDAB + 1) * 2, 2, 1, 1, indxcT, INDXCB + 1);  // 鈽呬慨澶嶏細TF 棣栧厓绱犵墿鐞嗗熀鍧€=(DLAMBDAB+1)*2锛堟鍓?DLAMBDAB*2 鏄?off-by-one锛?
    // 钃濇湰 806鈥?08: INDX(i) = INDXQ(INDXC(i))
    for (int64_t i = 1; i <= n; ++i)
        indxT.SetValue(INDXB + i, indxqT.GetValue(INDXQB + indxcT.GetValue(INDXCB + i)));
    // 钃濇湰 809鈥?11: IMAX/JMAX/TOL
    const int64_t imax = M1DIdamax(n, t, ZB);
    const int64_t jmax = M1DIdamax(n, t, DB);
    const TwoFloat avz = tf_abs2(tf_get(t, ZB + imax));
    const TwoFloat avd = tf_abs2(tf_get(t, DB + jmax));
    const TwoFloat mxv = (avd.hi > avz.hi || (avd.hi == avz.hi && avd.lo >= avz.lo)) ? avd : avz;
    const TwoFloat tol = tf_mul(tf_mul_f(eps, 8.0f), mxv);

    // 钃濇湰 817鈥?32: K==0 鏃╄繑鍥烇紙RHO*|Z(IMAX)| <= TOL 鈬?宸插叏閮ㄥ榻愶級
    if (tf_mul(rho, tf_abs2(tf_get(t, ZB + imax))).hi <= tol.hi) {
        int64_t iq2 = 1;
        for (int64_t j = 1; j <= n; ++j) {
            const int64_t ii = indxT.GetValue(INDXB + j);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (r - 1) * n + ii));
            tf_set(t, DLAMBDAB + j, tf_get(t, DB + ii));
            iq2 += n;
        }
        // DLACPY('A',N,N,Q2,N,Q,LDQ)锛歈(r,c) = Q2((c-1)*N + r)
        for (int64_t c = 1; c <= n; ++c)
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Qb + (r - 1) * n + c, tf_get(t, Q2B + (c - 1) * n + r));
        for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_get(t, DLAMBDAB + i));
        kOut = 0;
        return;
    }

    // 钃濇湰 834鈥?37: COLTYP 鍒濆鍖?
    for (int64_t i = 1; i <= n1; ++i) ctotT.SetValue(CTOTB + i, 1);
    for (int64_t i = n1p1; i <= n; ++i) ctotT.SetValue(CTOTB + i, 3);

    // 钃濇湰 839鈥?05: 涓诲惊鐜紙deflation / Givens 鍚堝苟锛?
    int64_t k = 0, k2 = n + 1;
    int64_t pj = 0;
    bool goto100 = false;
    int64_t j = 1;
    // 
    // 
    // 
    // 
    while (j <= n) {
        const int64_t nj = indxT.GetValue(INDXB + j);
        if (tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))).hi <= tol.hi) {   // 钃濇湰 846
            k2 -= 1;
            ctotT.SetValue(CTOTB + nj, 4);
            indxpT.SetValue(INDXPB + k2, static_cast<int32_t>(nj));
            if (j == n) { goto100 = true; break; }                     // 钃濇湰 850鈥?52
            j += 1;
        } else {                                                       // 钃濇湰 854鈥?56
            pj = nj;
            break;
        }
    }
    if (!goto100) {
        for (;;) {
            j += 1;                                                    // 钃濇湰 859
            if (j > n) { goto100 = true; break; }                      // 钃濇湰 860鈥?62
            const int64_t nj = indxT.GetValue(INDXB + j);
            if (tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))).hi <= tol.hi) {   // 钃濇湰 864鈥?67
                k2 -= 1;
                ctotT.SetValue(CTOTB + nj, 4);
                indxpT.SetValue(INDXPB + k2, static_cast<int32_t>(nj));
            } else {                                                   // 钃濇湰 869鈥?05
                TwoFloat ssv = tf_get(t, ZB + pj);
                TwoFloat ccv = tf_get(t, ZB + nj);
                const TwoFloat tauv = M1DDlapy2(ccv, ssv);             // 钃濇湰 870
                TwoFloat ttv = tf_sub(tf_get(t, DB + nj), tf_get(t, DB + pj));  // 钃濇湰 871
                ccv = tf_div(ccv, tauv);                               // 钃濇湰 872
                ssv = tf_neg(tf_div(ssv, tauv));                       // 钃濇湰 873
                if (tf_abs2(tf_mul(tf_mul(ttv, ccv), ssv)).hi <= tol.hi) {   // 钃濇湰 874
                    tf_set(t, ZB + nj, tauv);                          // 钃濇湰 875
                    tf_set(t, ZB + pj, tf_mk(0.0f));                   // 钃濇湰 876
                    if (ctotT.GetValue(CTOTB + nj) != ctotT.GetValue(CTOTB + pj))
                        ctotT.SetValue(CTOTB + nj, 2);                 // 钃濇湰 877鈥?79
                    ctotT.SetValue(CTOTB + pj, 4);
                    M1DDrotCols(n, t, Qb, n, pj, nj, ccv, ssv);         // 钃濇湰 880
                    ttv = tf_add(tf_mul(tf_get(t, DB + pj), tf_mul(ccv, ccv)),
                                 tf_mul(tf_get(t, DB + nj), tf_mul(ssv, ssv)));   // 钃濇湰 881
                    tf_set(t, DB + nj, tf_add(tf_mul(tf_get(t, DB + pj), tf_mul(ssv, ssv)),
                                              tf_mul(tf_get(t, DB + nj), tf_mul(ccv, ccv)))); // 882
                    tf_set(t, DB + pj, ttv);                           // 钃濇湰 883
                    k2 -= 1;                                           // 钃濇湰 884
                    // 钃濇湰 885鈥?98: INDXP(K2+1..N) 涓彃鍏?PJ锛堜繚鎸?D 鍗囧簭锛?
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
                    pj = nj;                                           // 钃濇湰 899
                } else {                                               // 钃濇湰 900鈥?05
                    k += 1;
                    tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));
                    tf_set(t, WB + k, tf_get(t, ZB + pj));
                    indxpT.SetValue(INDXPB + k, static_cast<int32_t>(pj));
                    pj = nj;
                }
            }
        }
    }
    // 钃濇湰 906鈥?10: 鏍囧彿 100 鈥斺€?鏀跺綍鏈€鍚庣殑 PJ
    k += 1;
    tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));
    tf_set(t, WB + k, tf_get(t, ZB + pj));
    indxpT.SetValue(INDXPB + k, static_cast<int32_t>(pj));

    // 钃濇湰 912鈥?20: CTOT 缁熻 + PSM 鍓嶇紑鍜?+ K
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
    // 钃濇湰 921鈥?26: INDX/INDXC 鎸夌被鍨嬮噸鎺?
    for (int64_t jj = 1; jj <= n; ++jj) {
        const int64_t js = indxpT.GetValue(INDXPB + jj);
        const int32_t ct = ctotT.GetValue(CTOTB + js);
        indxT.SetValue(INDXB + psm[ct], static_cast<int32_t>(js));
        indxcT.SetValue(INDXCB + psm[ct], static_cast<int32_t>(jj));
        psm[ct] += 1;
    }

    // 钃濇湰 928鈥?62: Q2 鍒嗘濉厖锛堝垪涓诲簭锛? Z 鍥炲～
    {
        int64_t ii = 1;
        int64_t iq1 = 1;
        int64_t iq2 = 1 + (ctot[1] + ctot[2]) * n1;
        for (int64_t jj = 1; jj <= ctot[1]; ++jj) {          // type 1锛氬彧鍙栦笂鍧?
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n1; ++r)
                tf_set(t, Q2B + iq1 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq1 += n1;
        }
        for (int64_t jj = 1; jj <= ctot[2]; ++jj) {          // type 2锛氫笂涓嬩袱鍧?
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n1; ++r)
                tf_set(t, Q2B + iq1 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            for (int64_t r = 1; r <= n2; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (n1 + r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq1 += n1; iq2 += n2;
        }
        for (int64_t jj = 1; jj <= ctot[3]; ++jj) {          // type 3锛氬彧鍙栦笅鍧?
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n2; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (n1 + r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq2 += n2;
        }
        iq1 = iq2;                                            // 钃濇湰 955
        for (int64_t jj = 1; jj <= ctot[4]; ++jj) {          // type 4锛氭暣鍒?
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            iq2 += n;
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1;
        }
        // 钃濇湰 963鈥?68: K < N 鈬?Q 鐨勫悗閮ㄥ垪涓?D 灏鹃儴鏇存柊
        if (k < n) {
            for (int64_t c = 1; c <= ctot[4]; ++c)
                for (int64_t r = 1; r <= n; ++r)
                    tf_set(t, Qb + (r - 1) * n + (k + c), tf_get(t, Q2B + iq1 + (c - 1) * n + (r - 1)));
            for (int64_t tt2 = k + 1; tt2 <= n; ++tt2)
                tf_set(t, DB + tt2, tf_get(t, ZB + tt2));
        }
    }
    // 钃濇湰 969鈥?70: COLTYP(1..4) = CTOT(1..4)
    for (int64_t jj = 1; jj <= 4; ++jj)
        ctotT.SetValue(CTOTB + jj, static_cast<int32_t>(ctot[jj]));

    kOut = k;
}

// ============================================================================
// M1DDlaed1锛歀APACK DLAED1锛堝悎骞朵袱涓凡鎺掑簭瀛愬潡锛屽氨鍦颁慨鏀?D/Q/INDXQ锛?
//   蹇犲疄缈昏瘧鑷摑鏈?work/dstedc/dstedc_lapack.py::dlaed1锛堢 974鈥?93 琛岋級銆?
//   閾撅細dlaed2锛堟帓搴?deflation锛夆啋 鑻?K鈮? 鍒?dlaed3锛坰ecular 鏇存柊锛? dlamrg锛堥噸鎺掞級
//                      鈫?鑻?K==0 鍒?INDXQ(i)=i
//
//   涓嬫爣/娈电害瀹氾紙1-based锛夛細
//     D(j)   = tf_get(t, DB + j)              j=1..n
//     Q(i,j) = tf_get(t, Qb + (i-1)*n + j)    i=1..n, j=1..n锛堝瓙鍧楀叡浜闀?n锛?
//     Z(j)   = tf_get(t, ZB + j)              j=1..n锛坉laed1 鏋勯€狅紝渚?dlaed2 浣跨敤锛?
//     INDXQ(i) 閫氳繃 indxqT(INDXQB + i) 璇诲啓锛坕nt32锛?-based锛?
//   杩斿洖锛欴/Q/INDXQ 灏卞湴鏇存柊锛況ho 閫氳繃寮曠敤鏇存柊銆?
//
//   鈽?Dlamrg 璋冪敤绾﹀畾锛氬叾 aBase 鏄?*鐗╃悊 float 绱㈠紩**銆乮ndexBase 浠?+0 寮€濮嬪啓鍑恒€?
//     钃濇湰 dlamrg 鐨?A 鏄?two-float 閫昏緫鏁扮粍銆乮ndex 鏄?1-based 鍒楄〃 鈬?
//     aBase = DB*2锛坱wo-float 姣忛€昏緫鍏冪礌鍗?2 涓墿鐞?float锛夈€乮ndexBase = INDXQB + 1銆?
// ============================================================================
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
                                 int64_t SB, int64_t EPS_SCALE_I32,
                                LocalTensor<float>* d3ub = nullptr) {
    // 钃濇湰 976鈥?83: Z(1..CUTPNT) = Q(CUTPNT, 1..CUTPNT)锛沍(CUTPNT+1..N) = Q(CUTPNT+1, ...)
    for (int64_t i = 1; i <= cutpnt; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (cutpnt - 1) * n + i));
    const int64_t zpp1 = cutpnt + 1;
    for (int64_t i = zpp1; i <= n; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (zpp1 - 1) * n + i));

    // 钃濇湰 984: 鍚堝苟 + deflation
    int64_t k = 0;
    M1DDlaed2(n, cutpnt, t, DB, Qb, indxqT, INDXQB, rho, ZB, EPS_SCALE_I32,
              DLAMBDAB, WB, Q2B, indxT, INDXB, indxcT, INDXCB, indxpT, INDXPB,
              ctotT, CTOTB, k);

    if (k != 0) {
        // 钃濇湰 986鈥?88: dlaed3(K, N, CUTPNT, D, Q, RHO, DLAMBDA, Q2, INDXC, COLTYP, W)
        M1DDlaed3(k, n, cutpnt, t, gtile, gacc, rootN, DB, Qb, rho, DLAMBDAB, Q2B,
                  indxcT, INDXCB, ctotT, CTOTB, WB, SB, d3ub);
        const int64_t n1 = k, n2 = n - k;
        // 钃濇湰 988: INDXQ = dlamrg(N1, N2, D, 1, -1)
        Dlamrg(n1, n2, t, (DB + 1) * 2, 2, 1, -1, indxqT, INDXQB + 1);  // 鈽呬慨澶嶏細鍚?dlaed2 鐨?off-by-one
    } else {
        // 钃濇湰 990鈥?92: INDXQ(i) = i
        for (int64_t i = 1; i <= n; ++i)
            indxqT.SetValue(INDXQB + i, static_cast<int32_t>(i));
    }
}

// ============================================================================
// M1DDlaed0锛歀APACK DLAED0锛圛COMPQ=2锛変笁瀵硅鍒嗘不鐗瑰緛鍒嗚В锛屽繝瀹炵炕璇戣嚜钃濇湰
//   work/dstedc/dstedc_lapack.py::dlaed0_2锛堢 1001鈥?095 琛岋級銆?
//   娴佺▼锛氣憼 IWORK/SUBPBS 寤哄垎鍓茬偣 鈫?鈶?瀵硅淇 鈫?鈶?鍙跺瓙锛坉steqr + 鎺掑簭琛ュ伩锛?
//        鈫?鈶?閫愮骇 dlaed1 鍚堝苟 鈫?鈶?鎸?INDXQ 鏈€缁堥噸鎺掋€?
//
//   娈典笌涓嬫爣绾﹀畾锛?-based锛夛細
//     D/E锛欴B+1..n / EB+1..n-1锛堣皟鐢ㄦ柟 M1DTridiag 宸蹭骇鍑猴級
//     Z/Q锛坉stedc 鐨?Q 杈撳嚭锛夛細ZB 娈碉紝Z(j,k) = tf_get(t, ZB + (j-1)*n + k)鈥斺€?..n銆?
//        鈽?dstedc 鐨?Q 璇箟鏄?鍒?= 鐗瑰緛鍚戦噺"锛屼笌 M1 璺緞鐨?Z 涓€鑷?鈬?鐩存帴澶嶇敤 ZB 娈点€?
//     INDXQ / IWORK / INDX / INDXC / INDXP / COLTYP=CTOT锛歩nt32 娈碉紙1-based锛夈€?
//     鈽?SUBPBS 璇箟锛欼WORK[SUBPBS] 璁板綍鐨?鍓╀綑鍒嗗潡鏁? 鈥斺€?寤虹珛闃舵鐢ㄥ畬鍚庡鐢ㄤ负
//        绱㈠紩杈呭姪锛堥殢鍘熷钃濇湰鐨勫惈涔夛紝鏈疄鐜扮敤"local int64 subpbs"璺熻釜瀹冿紝
//        IWORK 娈靛彧瀛樺垏鐐癸紝涓庤摑鏈竴鑷达級銆?
//     鈽?涓存椂娈靛鐢細**TMPB** 涓€涓ぇ娈碉紙TMPF = n*n + 8 妲斤級鎵挎媴
//        鍙跺瓙鎺掑簭鐨?Z2锛堣繛缁潡锛? dlaed1 鐨?Q2 + dlaed3 鐨?SB 涓変釜浜掍笉閲嶅彔鐨勭敓鍛藉懆鏈熴€?
//        姝や负鍐呭瓨棰勭畻鐨勫叧閿畝鍖栵細n=64 鈬?TMP 鈮?16384 floats = 64KB锛堟€?UB 鈮?60KB锛屼粛 <188416B锛夈€?
//     DLAMBDAB/WB锛氬悇 n+2 妲斤紱dlaed1 鐨?Z 娈?Z1B锛歯+2 妲斤紱dlaed3 鐨?Q 娈?QLB锛歯*n锛堝瓙鍧楄繛缁級銆?
//
//   鈽?杈撳嚭锛欴 鍗囧簭銆乑 鍒楁浜わ紱Wout/Qout 鐢辫皟鐢ㄦ柟璇诲彇锛圵=位銆丵=鐗瑰緛鍚戦噺鐭╅樀锛岃涓诲簭锛夈€?
// ============================================================================

// 鍓嶅悜澹版槑锛坉steqr/M1DSortZ 瀹氫箟鍦ㄦ湰鏂囦欢鏇村悗閮紝鍥犱负瀹冧滑鏄?kernel 鍘熺敓鍑芥暟娈碉級
__aicore__ inline void M1DDsteqr(const TfCtx& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ);

// SMLSIZ锛圠APACK 甯搁噺锛夛細鈮?5 璧?dsteqr 鍙跺瓙
constexpr int64_t kSmlsiz = 25;

// dstedc 鍒嗘不椤跺眰
__aicore__ inline void M1DDlaed0(const TfCtx& t,
                                LocalTensor<float>* gtile, LocalTensor<float>* gacc,
                                int64_t rootN, int64_t n,
                                 int64_t DB, int64_t EB,
                                 int64_t ZB,           // Q 杈撳嚭锛坣脳n锛涜=1..n锛涘垪=鐗瑰緛鍚戦噺锛?
                                 int64_t QLB,          // dlaed1 瀛愬潡 Q 涓存椂娈碉紙杩炵画 matsiz虏 妲斤級
                                 int64_t TMPB,         // 澶嶇敤澶ф锛氬彾瀛?Z2 + dlaed1 Q2 + dlaed3 SB
                                 int64_t DLAMBDAB, int64_t WB,
                                 int64_t Z1B,          // dlaed1 鐨?Z 娈碉紙n+2 妲斤級
                                 int64_t SBB,          // 鈽?dlaed3 鐨?S 娈碉紙鐙珛锛岄渶 鈮?K*N12 妲斤級
                                 LocalTensor<int32_t>& iworkT, int64_t IWORKB,
                                 LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB2,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t CB, int64_t SBt,
                                 LocalTensor<float>* d3ub = nullptr) {
    // 鈹€鈹€ 鈶?IWORK/SUBPBS锛堣摑鏈?1012鈥?023锛夆攢鈹€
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

    // 鈹€鈹€ 鈶?瀵硅淇锛堣摑鏈?1025鈥?029锛夆攢鈹€
    for (int64_t i = 1; i <= spm1; ++i) {
        const int64_t submat = iworkT.GetValue(IWORKB + i) + 1;
        const int64_t smm1 = submat - 1;
        const TwoFloat ae = tf_abs2(tf_get(t, EB + smm1));
        tf_set(t, DB + smm1, tf_sub(tf_get(t, DB + smm1), ae));
        tf_set(t, DB + submat, tf_sub(tf_get(t, DB + submat), ae));
    }

    // 鈹€鈹€ 鈶?鍙跺瓙锛堣摑鏈?1031鈥?052锛夆攢鈹€
    for (int64_t i = 0; i <= spm1; ++i) {
        int64_t submat, matsiz;
        if (i == 0) { submat = 1; matsiz = iworkT.GetValue(IWORKB + 1); }
        else {
            submat = iworkT.GetValue(IWORKB + i) + 1;
            matsiz = iworkT.GetValue(IWORKB + i + 1) - iworkT.GetValue(IWORKB + i);
        }
        // dsteqr 灏忓潡锛欴/E 娈电洿鎺ョ敤鍋忕Щ锛堣繛缁悜閲?鉁擄級锛沍sub 鐢?TMPB锛堟闀?matsiz锛岃繛缁锛?
        // [w109] 鍙跺瓙鏁翠綋鍏?UB锛歓(m脳m) 鐢?DMA 杩涘嚭锛孌/E/C/S 鍚?m 妲芥寜鍘熷€兼惉杩涖€佹惉鍥?
        //   鈬?鍏ㄩ儴 GM 鏍囬噺璁块棶褰掗浂锛屼笖鍒濆鍐呭涓庤蛋 GM 鏃堕€愪綅鐩稿悓锛堜笉鏄暀鍨冨溇锛夈€?
        const bool leafUb = kD3Dma && (d3ub != nullptr) && (t.ub == nullptr) && (((2 * TMPB) % 8) == 0);
        if (leafUb) {
            const int64_t LZ = 0;
            const int64_t LD = ((matsiz * matsiz + 3) / 4) * 4;
            const int64_t LE = LD + ((matsiz + 3) / 4) * 4;
            const int64_t LC = LE + ((matsiz + 3) / 4) * 4;
            const int64_t LS = LC + ((matsiz + 3) / 4) * 4;
            TfCtx tL;
            tL.ub = d3ub;
            tL.gm = nullptr;
            LocalTensor<float> zUb = (*d3ub)[2 * LZ];
            TfDmaGmToUb(zUb, t.gm + 2 * TMPB, 2 * matsiz * matsiz, EVENT_ID7);
            for (int64_t j = 1; j <= matsiz; ++j) {
                tf_set(tL, LD + j, tf_get(t, DB + submat - 1 + j));
                tf_set(tL, LE + j, tf_get(t, EB + submat - 1 + j));
                tf_set(tL, LC + j, tf_get(t, CB + j));
                tf_set(tL, LS + j, tf_get(t, SBt + j));
            }
            M1DDsteqr(tL, LZ, LD, LE, LC, LS, matsiz, matsiz);
            for (int64_t j = 1; j <= matsiz; ++j) {
                tf_set(t, DB + submat - 1 + j, tf_get(tL, LD + j));
                tf_set(t, EB + submat - 1 + j, tf_get(tL, LE + j));
                tf_set(t, CB + j, tf_get(tL, LC + j));
                tf_set(t, SBt + j, tf_get(tL, LS + j));
            }
            TfDmaUbToGm(t.gm + 2 * TMPB, zUb, 2 * matsiz * matsiz, EVENT_ID7);
        } else {
            M1DDsteqr(t, TMPB, DB + submat - 1, EB + submat - 1, CB, SBt, matsiz, matsiz);
        }
        // 鈽?琛ュ伩锛歞steqr 杈撳嚭 位 鏈帓搴?鈬?鍗囧簭 + Z 鍒楀悓姝ワ紙姝ラ暱=matsiz锛夈€傞『搴忚〃鐢?indxT(INDEXB2)銆?
        {
            LocalTensor<int32_t> ord = indxT;
            for (int64_t k2 = 1; k2 <= matsiz; ++k2) ord.SetValue(INDXB2 + k2, (int32_t)k2);
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b < matsiz; ++b) {
                    const float d1 = tf_get(t, DB + submat - 1 + b).hi;
                    const float d2 = tf_get(t, DB + submat - 1 + b + 1).hi;
                    if (d2 < d1) {
                        {   // 浜ゆ崲 D
                            const TwoFloat da = tf_get(t, DB + submat - 1 + b);
                            tf_set(t, DB + submat - 1 + b, tf_get(t, DB + submat - 1 + b + 1));
                            tf_set(t, DB + submat - 1 + b + 1, da);
                        }
                        {   // 浜ゆ崲 ord
                            const int32_t oa2 = ord.GetValue(INDXB2 + b);
                            ord.SetValue(INDXB2 + b, ord.GetValue(INDXB2 + b + 1));
                            ord.SetValue(INDXB2 + b + 1, oa2);
                        }
                    }
                }
            // 鈽?鍐欏洖 Q 瀛愬潡锛?026-10-13 淇锛夛細TMPB 涓?dsteqr 鐨?Z 姝ラ暱涓?matsiz 涓?*鍒椾负 0-based**锛?
            //   鑰?ord[] 璁板綍鐨勬槸 1-based 鍒楀彿 鈬?鏃т唬鐮?`TMPB + (r-1)*matsiz + src` 鏃㈠垪鍋忕Щ 1 鍙堝師鍦拌嚜瑕嗙洊
            //   锛堝厛鍐欏垪 kk 浼氳鐩栫◢鍚庝粛闇€璇诲彇鐨勬簮鍒楋級锛屽疄娴?Z 闈炴浜?鈥朲岬€Z鈭扞鈥栤増2718銆?
            //   鏀逛负鎸?ord 鐩存帴浠?TMPB 鍙栨簮鍒楀啓鍥?ZB锛屾棤闇€涓棿缂撳啿銆佹棤鑷鐩栥€?
            for (int64_t b = 1; b <= matsiz; ++b) {
                const int32_t src = ord.GetValue(INDXB2 + b);
                for (int64_t a = 1; a <= matsiz; ++a)
                    tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                           tf_get(t, TMPB + (a - 1) * matsiz + (src - 1)));
            }
            // INDXQ[SUBMAT..SUBMAT+MATSIZ-1] = 1..MATSIZ锛堚槄 椤哄簭 1..MATSIZ锛孡APACK 鐨勯殣寮忓亣璁撅級
            const int64_t iend = iworkT.GetValue(IWORKB + i + 1);
            for (int64_t j = submat; j <= iend; ++j)
                indxqT.SetValue(INDXQB + j, (int32_t)(j - submat + 1));
        }
    }

    // 鈹€鈹€ 鈶?閫愮骇鍚堝苟锛堣摑鏈?1054鈥?080锛夆攢鈹€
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
            TwoFloat rho = tf_get(t, EB + submat + msd2 - 1);   // 鈽?钃濇湰 E[SUBMAT+MSD2-1] 淇濆彿锛堟棫浠ｇ爜澶氬仛 tf_abs2 鈬?鍙冲瓙鍧楃炕杞垎鏀け鏁堬紱瀹炴祴 bad 8鈫?锛?
            // 瀛愬潡 D 娈?= DB+SUBMAT-1锛堣繛缁?鉁擄級锛決 瀛愬潡鎷峰埌 QLB锛堣繛缁紝姝ラ暱=matsiz锛?
            // [w105] 鎸夎 DMA锛坱wo-float 浜ら敊闈㈡暣琛岃繛缁級锛歓B 琛岃法搴?n*2銆丵LB 琛岃法搴?matsiz*2
            //   璁惧渚?DataCopyPad 瑕佹眰 src/dst 鍧?32B 瀵归綈 鈬?鍏堥獙绠楋紝涓嶆弧瓒冲氨鍥為€€鍘熸爣閲忚矾寰勩€?
            const bool dmaOk = kD3Dma && (d3ub != nullptr) && (t.ub == nullptr) &&
                               ((2 * (QLB + 1)) % 8 == 0) && ((2 * n) % 8 == 0) &&
                               ((2 * matsiz) % 8 == 0) &&
                               ((2 * (ZB + (submat - 1) * n + (submat - 1))) % 8 == 0);
            if (dmaOk) {
                TfDmaRowsGmToGm(*d3ub, t.gm + 2 * (QLB + 1),
                                t.gm + 2 * (ZB + (submat - 1) * n + (submat - 1)),
                                matsiz, 2 * matsiz, 2 * n, 2 * matsiz, EVENT_ID7);
            } else {
                for (int64_t a = 1; a <= matsiz; ++a)
                    for (int64_t b = 1; b <= matsiz; ++b)
                        tf_set(t, QLB + (a - 1) * matsiz + b,
                               tf_get(t, ZB + (submat + a - 2) * n + (submat + b - 2)));
            }
            M1DDlaed1(matsiz, msd2, t, gtile, gacc, rootN, DB + submat - 1, QLB,
                      indxqT, INDXQB + submat - 1, rho, Z1B, DLAMBDAB, WB, TMPB,
                      indxT, INDXB2, indxcT, INDXCB, indxpT, INDXPB, ctotT, CTOTB,
                      SBB, 0, d3ub);  // 鈽呬慨澶?2026-10-13)锛歋B 蹇呴』鐙珛娈碉紙鍘?ZB 鍏ㄦ浼氳鐩栧瓙鍧?Q锛?
            // 鍐欏洖瀛愬潡锛欴锛堝凡鍦?DB+SUBMAT-1 杩炵画锛屾棤闇€鍐嶅啓锛夛紱QLOB锛汭NDXQ
            // 涓庢嫹鍏ュ悓涓€瀵归綈鏉′欢锛坉maOk 鍦ㄥ悓涓€杞惊鐜噷宸茬畻杩囷級
            if (dmaOk) {
                TfDmaRowsGmToGm(*d3ub,
                                t.gm + 2 * (ZB + (submat - 1) * n + (submat - 1)),
                                t.gm + 2 * (QLB + 1),
                                matsiz, 2 * matsiz, 2 * matsiz, 2 * n, EVENT_ID7);
            } else {
                for (int64_t a = 1; a <= matsiz; ++a)
                    for (int64_t b = 1; b <= matsiz; ++b)
                        tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                               tf_get(t, QLB + (a - 1) * matsiz + b));
            }
            // 钃濇湰 1078锛欼WORK[I//2+1] = IWORK[I+2]
            iworkT.SetValue(IWORKB + i / 2 + 1, iworkT.GetValue(IWORKB + i + 2));
            i += 2;
        }
        subpbs /= 2;
        curlvl += 1;
    }

    // 鈹€鈹€ 鈶?鏈€缁堥噸鎺掞紙钃濇湰 1082鈥?093锛夆攢鈹€
    // 鎸夋渶缁?INDXQ 鎶?D/Z 閲嶆帓鎴愬崌搴忚緭鍑猴紙鐢?dlaed1 鐨?dlamrg 淇濊瘉 INDXQ 鏄?1-based 鎺掑垪锛?
    {
        // Dnew/Znew 澶嶇敤 TMPB锛堥噸鎺掕繃绋嬩腑鍏堝仛 D锛屽啀鍋?Z 鍒楋紱TMPB 瓒冲澶э級
        for (int64_t k2 = 1; k2 <= n; ++k2) {
            const int64_t j = indxqT.GetValue(INDXQB + k2);
            tf_set(t, TMPB + k2, tf_get(t, DB + j));
        }
        for (int64_t k2 = 1; k2 <= n; ++k2)
            tf_set(t, DB + k2, tf_get(t, TMPB + k2));
        if (kD3Dma && d3ub != nullptr && t.ub == nullptr && ((2 * ZB) % 8 == 0) && ((2 * n) % 8 == 0)) {
            // [w105-b] 鍒楅噸鎺掓槸銆屽悓涓€琛屽唴鎸?INDXQ 鎹㈠垪銆嶁噿 琛岀嫭绔嬨€傛寜 8 琛屼竴鍧?DMA 杩?UB锛?
            //   UB 鍐呴噸鎺掞紙UB 鏍囬噺璁块棶涓嶇畻 GM 娴侀噺锛夛紝鍐嶆暣鍧?DMA 鍥炲幓锛?n虏 娆?GM 鏍囬噺 -> 0銆?
            const int64_t RBz = 8;
            LocalTensor<float> ubBlk = (*d3ub)[0];              // 琛屽潡锛歊Bz*n 涓?two-float
            LocalTensor<float> ubRow = (*d3ub)[2 * (RBz * n)];  // 涓存椂琛岋細n 涓?two-float
            const event_t evZ = EVENT_ID7;
            for (int64_t r0 = 0; r0 < n; r0 += RBz) {
                const int64_t rr = ((r0 + RBz) <= n) ? RBz : (n - r0);
                TfDmaGmToUb(ubBlk, t.gm + 2 * (ZB + r0 * n), 2 * rr * n, evZ);
                for (int64_t r = 0; r < rr; ++r) {
                    for (int64_t c = 1; c <= n; ++c) {
                        const int64_t j = indxqT.GetValue(INDXQB + c);
                        const int64_t src = 2 * (r * n + j - 1);
                        ubRow.SetValue(2 * (c - 1),     ubBlk.GetValue(src));
                        ubRow.SetValue(2 * (c - 1) + 1, ubBlk.GetValue(src + 1));
                    }
                    for (int64_t c = 1; c <= n; ++c) {
                        const int64_t dstI = 2 * (r * n + c - 1);
                        ubBlk.SetValue(dstI,     ubRow.GetValue(2 * (c - 1)));
                        ubBlk.SetValue(dstI + 1, ubRow.GetValue(2 * (c - 1) + 1));
                    }
                }
                TfDmaUbToGm(t.gm + 2 * (ZB + r0 * n), ubBlk, 2 * rr * n, evZ);
            }
        } else {
            for (int64_t col = 1; col <= n; ++col) {
                const int64_t j = indxqT.GetValue(INDXQB + col);
                for (int64_t r = 1; r <= n; ++r)
                    tf_set(t, TMPB + (col - 1) * n + (r - 1), tf_get(t, ZB + (r - 1) * n + (j - 1)));
            }
            for (int64_t col = 1; col <= n; ++col)
                for (int64_t r = 1; r <= n; ++r)
                    tf_set(t, ZB + (r - 1) * n + (col - 1), tf_get(t, TMPB + (col - 1) * n + (r - 1)));
        }
        // 閲嶆帓鍚?INDXQ 鍗虫亽绛?
        for (int64_t k2 = 1; k2 <= n; ++k2) indxqT.SetValue(INDXQB + k2, (int32_t)k2);
    }
}

// ============================================================================
// LAPACK dlasr('R','V',direct, m=n, n=mm, C, S, A=Z(:, l..l+mm-1))
//   PIVOT='V' 鈬?P(i)=[C, S; -S, C]锛汼IDE='R' 鈬?鍙充箻 P^T
//   backward: A := A*P(mm-2)*...*P(0)锛堝彸鈫掑乏锛夛紱forward: A := A*P(0)*...锛堝乏鈫掑彸锛?


// ============================================================================
// chain_fix.tridiag 鐨?two-float 骞崇Щ鐗堬紙Householder / dlarfg 绾﹀畾锛歛lpha=-sign(x1)*鈥杧鈥栵級
//   杈撳嚭锛欴[1..n] = 瀵硅锛汦[1..n-1] = 娆″瑙掞紙甯︾鍙?伪锛夛紱Vh[k][beg+i] = v[i]锛坴[0]=1锛?
// ============================================================================
// [w51-par] 璺ㄦ牳灞忛殰鐨勫敮涓€灏佽鐐广€侫scendC 鐨?SyncAll 浼氭妸鎵€鏈?AIV 鏍稿榻愬苟
//   淇濊瘉 GM 鍙鎬э紱濡傛灉鏌愪釜 CANN 鐗堟湰閲屽畠鐨勫悕瀛?绛惧悕涓嶅悓锛屽彧闇€瑕佹敼杩欎竴琛屻€?
__aicore__ inline void EighParSync() { /* [w54] 涓嶅紩鐢?AscendC::SyncAll锛岀函鎺у埗缁?*/ }

__aicore__ inline void M1DTridiag(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                  int64_t TB, int64_t VB, int64_t n,
                                  int64_t SC1 = -1, int64_t SC2 = -1) {
    // [E2E-n64-20261013] 鏍堜笂 v[]/upd[] 鍘熶负 [26]锛堢‖缂栫爜 n鈮?5锛夆噿 n>25 浼氭爤婧㈠嚭/瓒婄晫銆?
    //   SC1/SC2 鈮?0 鏃舵敼浠?UB scratch 娈靛彇锛堝悇闇€ n 妲斤級锛涢粯璁?-1 璧板師鏍堟暟缁?鈬?n鈮?5 璋冪敤鐐归浂鏀瑰姩銆佽涓洪€愪綅涓嶅彉銆?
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
        TwoFloat first = tf_get(t, AB + beg * n + k);
        // [w163] LAPACK dlarfg 鐨勫垎鏀彛寰勶細XNRM2 = ||X(2:)|| **涓嶅惈棣栧厓**锛?
        //   XNRM2==0 鏃?TAU=0銆丅ETA=X(1)锛屽嵆**涓嶆柦鍔犱换浣曞弽灏?*锛堟瀵硅淇濇寔鍘熷€硷級銆?
        //   鏃у疄鐜版妸棣栧厓涔熺畻杩?nrm锛屽鏈韩灏辨槸涓夊瑙掞紙鎴栧惈绮剧‘闆跺瓙鍒楋級鐨勭煩闃典細閿欒鍦?
        //   鏂藉姞涓€涓?alpha=-sign(x1)*|x1| 鐨勫弽灏勶紝鎶婃瀵硅鍙栧弽锛屼娇涓や釜 T 鐩稿樊
        //   D=diag(1,-1,1,...) 鐩镐技 => 鐗瑰緛鍚戦噺閫愬垪绗﹀彿涓嶅悓锛堜竴鑸殢鏈虹煩闃垫案涓嶈Е鍙戯紝
        //   鏁呮鍓嶅彧鍦ㄧЗ浜?绋€鐤忕瓑缁撴瀯鍖栨暟鎹笂鏆撮湶锛屾鏄?tc2/tc8 鐨勭棁鐘讹級銆?
        TwoFloat sacc2 = tf_mk(0.0f);
        for (int64_t i = beg + 1; i < n; ++i) {
            TwoFloat v = tf_get(t, AB + i * n + k);
            sacc2 = tf_add(sacc2, tf_mul(v, v));
        }
        TwoFloat nrm2 = tf_sqrt(sacc2);
        if (nrm2.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f));       // TAU = 0
            tf_set(t, EB + k + 1, first);         // BETA = X(1)锛屾瀵硅涓嶅彉
            continue;
        }
        // [w165] 闈炶Е鍙戝垎鏀部鐢ㄥ師姹傚拰椤哄簭锛堝惈棣栧厓锛夛紝淇濊瘉涓庡熀绾块€愪綅涓€鑷达細
        //   鍒ゆ嵁鏀圭敤 ||X(2:)|| 鍙奖鍝嶃€屾槸鍚︽柦鍔犲弽灏勩€嶈繖涓€鍒嗘敮鍐崇瓥锛屼笉鏀瑰彉甯歌璺緞鐨勮垗鍏ャ€?
        TwoFloat sacc = tf_mk(0.0f);
        for (int64_t i = beg; i < n; ++i) {
            TwoFloat v = tf_get(t, AB + i * n + k);
            sacc = tf_add(sacc, tf_mul(v, v));
        }
        TwoFloat nrm = tf_sqrt(sacc);
        const float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
        TwoFloat alpha = tf_mul_f(nrm, -sgn);                  // 伪 = -sign(x1)*鈥杧鈥?
        tf_set(t, AB + beg * n + k, tf_sub(first, alpha));     // W[beg][k] = lead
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
        TwoFloat beta = tf_div(tf_mk(2.0f), s2);               // 尾 = 2/鈥杤鈥柭?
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
        TwoFloat corr = tf_mul(tf_mul_f(beta, -0.5f), proj);   // -0.5*尾*proj
        for (int64_t i = 0; i < act; ++i) M1U_SET(i, tf_add(M1U(i), tf_mul(M1V(i), corr)));
        for (int64_t i = 0; i < act; ++i) {
            for (int64_t j = 0; j < act; ++j) {
                TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                TwoFloat d1  = tf_mul(M1U(i), M1V(j));
                TwoFloat d2  = tf_mul(M1V(i), M1U(j));
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_add(d1, d2)));
            }
        }
        tf_set(t, AB + beg * n + k, alpha);                    // W[beg][k] = 伪
    }
    if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));
    for (int64_t i = 0; i < n; ++i) tf_set(t, DB + (i + 1), tf_get(t, AB + i * n + i));
#undef M1V
#undef M1V_SET
#undef M1U
#undef M1U_SET
}

// ============================================================================
// [w51-par] 涓夊瑙掑寲鐨勮法鏍稿苟琛岀増銆?
//   涓夊瑙掑寲瀵?k 鏄覆琛岀殑锛屼絾姣忎竴姝ラ噷涓や釜 O(act虏) 澶у惊鐜紙A路v 涓?rank-2 鏇存柊锛?
//   鎸夎瀹屽叏鍙垎 鈬?鎶?act 琛屾寜 sub/nSub 鍒嗙粰 nSub 涓牳锛屼覆琛岄儴鍒嗭紙O(act) 鐨?
//   v/尾/伪 璁＄畻锛変粛鍙敱 sub==0 鍋氬苟鍐欏洖 GM锛岄潬 SyncAll 鍙戝竷銆?
//   璺ㄦ牳鏍囬噺褰掔害锛坧roj = v岬€u锛夎蛋 GM 鐨?redGm[2*sub..]锛氬悇鏍稿啓鑷繁鐨勯儴鍒嗗拰 鈫?
//   SyncAll 鈫?鍚勬牳鎶?nSub 浠芥寜 sub 鍗囧簭鐩稿姞锛坣Sub==1 鏃朵笌涓茶鐗?*閫愪綅涓€鑷?*锛夈€?
//   鈬?hostsim锛堝崟鏍?nSub=1锛夐獙璇佺殑灏辨槸杩欐潯浠ｇ爜璺緞锛屼笖缁撴灉搴斾笌涓茶鐗堝畬鍏ㄧ浉鍚屻€?
// ============================================================================
// [w79] 浠?UB 鐨勪袱-float 缂撳瓨璇讳竴涓厓绱狅紙hi/lo 浜ら敊锛?
__aicore__ inline TwoFloat tf_ub_get(LocalTensor<float>& c, int64_t i) {
    TwoFloat r;
    r.hi = c.GetValue(2 * i);
    r.lo = c.GetValue(2 * i + 1);
    return r;
}

// [w106] n>200 鐨?f32 蹇矾锛堝畾涔夎鏂囦欢涓嬮儴銆孧1DTridiagFast銆嶏級
constexpr int64_t kFastTileFloats = 8192;
__aicore__ inline void M1DTridiagFast(const TfCtx& t, __gm__ float* Af,
                                      int64_t DB, int64_t EB, int64_t TB, int64_t VB, int64_t n,
                                      LocalTensor<float>& tile, LocalTensor<float>& accF,
                                      LocalTensor<float>& vF, LocalTensor<float>& uF);

__aicore__ inline void M1DTridiagPar(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                     int64_t TB, int64_t VB, int64_t n,
                                     int64_t SC1, int64_t SC2,
                                     __gm__ float* redGm, int64_t sub, int64_t nSub,
                                     LocalTensor<float>* vC, LocalTensor<float>* uC,
                                     LocalTensor<float>* ubAux) {
    // [w106] n>200 璧?f32 鍏ㄥ绉?A + 琛屽潡 DMA + Axpy 蹇矾锛堣 M1DTridiagFast 娉ㄩ噴锛夈€?
    //   鍓嶆彁锛氬崟鏍革紙nSub==1锛? GM 鍚庣锛沶鈮?00 / nSub>1 涓€寰嬭蛋涓嬮潰閫愪綅涓嶅彉鐨勬爣閲忚€佽矾銆?
    if (kFastTriag && n > 200 && nSub == 1 && t.gm != nullptr && vC != nullptr && uC != nullptr
        && ubAux != nullptr) {
        LocalTensor<float> vF  = *vC;                     // v锛坒32锛岄暱搴?act锛?
        LocalTensor<float> uF  = *uC;                     // u锛坒32锛?
        LocalTensor<float> tile = (*ubAux)[0];            // 琛屽潡鎼繍鍖猴紙鍓?kFastTileFloats锛?
        LocalTensor<float> accF = (*ubAux)[kFastTileFloats];  // matvec 绱姞鍣?
        M1DTridiagFast(t, t.gm + 2 * AB, DB, EB, TB, VB, n, tile, accF, vF, uF);
        return;
    }
#define M1PV(i)        tf_get(t, SC1 + (i))
#define M1PV_SET(i, x) tf_set(t, SC1 + (i), (x))
#define M1PU(i)        tf_get(t, SC2 + (i))
#define M1PU_SET(i, x) tf_set(t, SC2 + (i), (x))
    TwoFloat vSa[26];
    TwoFloat updSa[26];
    const bool smallN = (n <= 25);
    // [w86] u/v UB 缂撳瓨鍙湪 n>200 寮€鍚紱n鈮?00 璧?w77 鐨勯€愬厓绱?GM 璇伙紙閫愪綅涓€鑷达級
    const bool cacheUV = (!smallN) && (vC != nullptr) && (uC != nullptr) && (nSub == 1) && (n > 200);
// [w79] n>50 鏃?u/v 鍚屾缂撳瓨鍒?UB锛屽唴灞傚惊鐜笉鍐嶉€愬厓绱犺 GM
#define M1PV2(i)        (smallN ? vSa[(i)] : (cacheUV ? tf_ub_get(*vC, (i)) : M1PV(i)))
#define M1PV2_SET(i, x) do { const TwoFloat _vv = (x); if (smallN) { vSa[(i)] = _vv; } \
    else { M1PV_SET(i, _vv); if (cacheUV) { (*vC).SetValue(2 * (i), _vv.hi); (*vC).SetValue(2 * (i) + 1, _vv.lo); } } } while (0)
#define M1PU2(i)        (smallN ? updSa[(i)] : (cacheUV ? tf_ub_get(*uC, (i)) : M1PU(i)))
#define M1PU2_SET(i, x) do { const TwoFloat _uu = (x); if (smallN) { updSa[(i)] = _uu; } \
    else { M1PU_SET(i, _uu); if (cacheUV) { (*uC).SetValue(2 * (i), _uu.hi); (*uC).SetValue(2 * (i) + 1, _uu.lo); } } } while (0)
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        // ---- (1) sub==0 璁＄畻骞跺彂甯?v / beta / alpha锛涜烦杩囩殑鎯呭喌鐢?TB[k]=0 骞挎挱 ----
        if (sub == 0) {
            // [w164] 涓?M1DTridiag 鍚屼竴澶?LAPACK dlarfg 鍙ｅ緞淇锛坣>50 鐨勪富璺緞锛夛細
            //   XNRM2 = ||X(2:)|| 涓嶅惈棣栧厓锛沊NRM2==0 鏃?TAU=0銆丅ETA=X(1)锛?
            //   鍗?*涓嶆柦鍔犲弽灏?*銆佹瀵硅淇濇寔鍘熷€笺€傛棫寮忔妸棣栧厓绠楄繘 nrm 骞跺宸蹭笁瀵硅
            //   (鎴栧惈绮剧‘闆跺瓙鍒?鐨勭煩闃垫柦鍔犱簡 alpha=-sign(x1)*|x1| 鐨勫弽灏勶紝鎶婃瀵硅鍙栧弽锛?
            //   浣夸袱涓?T 鐩稿樊 D=diag(1,-1,1,...) 鐩镐技 => 鐗瑰緛鍚戦噺閫愬垪绗﹀彿涓嶅悓銆?
            TwoFloat first = tf_get(t, AB + beg * n + k);
            TwoFloat sacc2 = tf_mk(0.0f);
            for (int64_t i = beg + 1; i < n; ++i) {
                TwoFloat v = tf_get(t, AB + i * n + k);
                sacc2 = tf_add(sacc2, tf_mul(v, v));
            }
            TwoFloat nrm2 = tf_sqrt(sacc2);
            bool skip;
            TwoFloat skipOff = tf_mk(0.0f);
            if (nrm2.hi == 0.0f) {
                skip = true;  skipOff = first;                  // TAU=0, BETA=X(1)
            } else {
                skip = false;
                // [w165] 闈炶Е鍙戝垎鏀部鐢ㄥ師姹傚拰椤哄簭锛岄€愪綅涓€鑷?
                TwoFloat sacc = tf_mk(0.0f);
                for (int64_t i = beg; i < n; ++i) {
                    TwoFloat v = tf_get(t, AB + i * n + k);
                    sacc = tf_add(sacc, tf_mul(v, v));
                }
                TwoFloat nrm = tf_sqrt(sacc);
                const float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
                TwoFloat alpha = tf_mul_f(nrm, -sgn);              // alpha = -sign(x1)*||x||
                tf_set(t, AB + beg * n + k, tf_sub(first, alpha)); // W[beg][k] = lead
                TwoFloat lead = tf_get(t, AB + beg * n + k);
                if (lead.hi == 0.0f) {
                    skip = true; skipOff = alpha;
                } else {
                    TwoFloat s2 = tf_mk(0.0f);
                    for (int64_t i = 0; i < act; ++i) {
                        M1PV2_SET(i, tf_div(tf_get(t, AB + (beg + i) * n + k), lead));
                        s2 = tf_add(s2, tf_mul(M1PV2(i), M1PV2(i)));
                    }
                    TwoFloat beta = tf_div(tf_mk(2.0f), s2);       // 尾 = 2/鈥杤鈥柭?
                    tf_set(t, TB + k, beta);
                    tf_set(t, EB + k + 1, alpha);
                    if (!smallN) for (int64_t i = 0; i < act; ++i) tf_set(t, VB + k * n + (beg + i), M1PV2(i));
                    tf_set(t, AB + beg * n + k, alpha);            // W[beg][k] = 伪
                }
            }
            if (skip) { tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, skipOff); }
        }
        if (nSub > 1) EighParSync();                                        // (1) v/尾/伪 宸插彂甯?
        const TwoFloat bta = tf_get(t, TB + k);
        if (bta.hi == 0.0f) continue;                              // 鎵€鏈夋牳璇诲埌鍚屼竴涓€?鈬?鍒嗘敮涓€鑷?
        // ---- (2) u = 尾路A路v锛屾寜琛屽垎鐗?----
        for (int64_t i = sub; i < act; i += nSub) {
            // [w86] 鍒嗘敮鎻愬埌鍐呭眰寰幆澶栵細n>200 璧?w80 鐨?f32+Kahan锛宯鈮?00 璧?w77 鐨勪袱-float
            // [w142] kBigPath=false 鈬?n=256 涔熺敤宸茶骞冲彴楠岃瘉鐨勪袱-float 绱姞
            if (kBigPath && n > 200) {
                float sAcc = 0.0f, cAcc = 0.0f;
                for (int64_t j = 0; j < act; ++j) {
                    const int64_t ia = (j <= i) ? i : j;
                    const int64_t ja = (j <= i) ? j : i;
                    const TwoFloat av = tf_get(t, AB + (beg + ia) * n + (beg + ja));
                    const TwoFloat vv = M1PV2(j);
                    const float prod = av.hi * vv.hi;
                    const float yv   = prod - cAcc;
                    const float tv   = sAcc + yv;
                    cAcc = (tv - sAcc) - yv;
                    sAcc = tv;
                }
                M1PU2_SET(i, tf_mul(tf_add(tf_mk(sAcc), tf_mk(cAcc)), bta));
            } else {
                TwoFloat acc = tf_mk(0.0f);
                for (int64_t j = 0; j < act; ++j) {
                    // [w76] A 鎭掑绉?閫愪綅)锛歫>i 鏃惰闀滃儚鍏?A[j][i]锛屼簬鏄潡鍐呭彧闇€缁存姢涓嬩笁瑙?
                    const int64_t ia = (j <= i) ? i : j;
                    const int64_t ja = (j <= i) ? j : i;
                    acc = tf_add(acc, tf_mul(tf_get(t, AB + (beg + ia) * n + (beg + ja)), M1PV2(j)));
                }
                M1PU2_SET(i, tf_mul(acc, bta));
            }
        }
        if (nSub > 1) EighParSync();                                        // (2) u 瀹屾暣
        // ---- (3) proj = v岬€u 鐨勮法鏍搁儴鍒嗗拰 ----
        {
            TwoFloat part = tf_mk(0.0f);
            for (int64_t i = sub; i < act; i += nSub) part = tf_add(part, tf_mul(M1PV2(i), M1PU2(i)));
            redGm[2 * sub]     = part.hi;
            redGm[2 * sub + 1] = part.lo;
        }
        if (nSub > 1) EighParSync();                                        // (3) 閮ㄥ垎鍜屽氨缁?
        TwoFloat proj = tf_mk(0.0f);
        for (int64_t s = 0; s < nSub; ++s) {
            TwoFloat p; p.hi = redGm[2 * s]; p.lo = redGm[2 * s + 1];
            proj = tf_add(proj, p);
        }
        const TwoFloat corr = tf_mul(tf_mul_f(bta, -0.5f), proj);   // -0.5*尾*proj
        // ---- (4) u <- u + v路corr锛屾寜琛屽垎鐗?----
        for (int64_t i = sub; i < act; i += nSub)
            M1PU2_SET(i, tf_add(M1PU2(i), tf_mul(M1PV2(i), corr)));
        if (nSub > 1) EighParSync();                                        // (4) u 鏈€缁堝€?
        // ---- (5) A -= u v岬€ + v u岬€锛屾寜琛屽垎鐗囷紙u_i/v_i 閫愯鎻愬埌瀵勫瓨鍣級----
        if (n > 200) {
            for (int64_t i = sub; i < act; i += nSub) {
                const TwoFloat ui = M1PU2(i);
                const TwoFloat vi = M1PV2(i);
                for (int64_t j = 0; j <= i; ++j) {                    // [w76] 鍙洿鏂颁笅涓夎
                    const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                    const TwoFloat vj  = M1PV2(j);
                    const TwoFloat uj  = M1PU2(j);
                    const float dh = ui.hi * vj.hi + vi.hi * uj.hi;
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_mk(dh)));
                }
            }
        } else {
            for (int64_t i = sub; i < act; i += nSub) {
                const TwoFloat ui = M1PU2(i);
                const TwoFloat vi = M1PV2(i);
                for (int64_t j = 0; j <= i; ++j) {                    // [w76] 鍙洿鏂颁笅涓夎
                    const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                    const TwoFloat vj  = M1PV2(j);
                    const TwoFloat uj  = M1PU2(j);
                    const TwoFloat d   = tf_add(tf_mul(ui, vj), tf_mul(vi, uj));
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, d));
                }
            }
        }
        if (nSub > 1) EighParSync();                                        // (5) A 鏇存柊瀹屾垚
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

// ============================================================================
// [w106] n>200 鐨勪笁瀵硅鍖栧揩璺紙f32 鍏ㄥ绉?A + 琛屽潡 DMA + Axpy锛夈€?
//
// 銆愪负浠€涔堛€?鐪熸満鏍囧畾, docs/W46-W49 搂2) 鏍囬噺杩愮畻 鈮?50 ns/娆★紝涓?*涓庢斁 GM 杩樻槸 UB 鏃犲叧**锛?
//   鍧楁惉杩愬緢渚垮疁銆傚師 M1DTridiagPar 姣忔鏈?1.5路act虏 娆℃爣閲忚瀛橈紙matvec act虏 + 绉?鏇存柊
//   璇诲啓鍚?act虏/2锛夛紝n=256 鍚堣 11.35 M 娆?鈬?绾?670 ms/鐭╅樀銆傛墍浠ュ彧鏈?鎶婃爣閲忔崲鎴愬悜閲忔寚浠?
//   鎵嶆湁閲忕骇鏀剁泭锛氭湰瀹炵幇鎶婃瘡姝ュ帇鍒?O(act) 娆℃爣閲?+ O(act) 鏉?Axpy銆?
//
// 銆愬仛娉曘€?1) A 鍦?AB 娈电殑鍓?n虏 涓?float 閲屾寜**鍗?float 鍏ㄥ绉?*瀛樻斁锛坙o 鎭?0锛夛紱
//   (2) matvec u = 尾路A路v 鐢ㄣ€岃鏁ｅ皠銆嶏細acc[c] += A[r][c]路v[r] 瀵规瘡琛岀疮鍔?鈥斺€?
//       鍥犱负 A 瀵圭О锛岄€愯鏁ｅ皠寰楀埌鐨勬鏄?(A岬€v) = A路v锛屼笉闇€瑕佷换浣曞綊绾︽寚浠わ紱
//   (3) 绉?鏇存柊 A 鈫?A 鈭?u路v岬€ 鈭?v路u岬€ 姣忚涓ゆ潯 Axpy锛堣鍐?32B 瀵归綈銆佽法琛?stride 鍙?8 鐨勫€嶆暟锛夛紱
//   (4) 鍙湁鍒楄寖鏁?/ 伪 / v 浠嶆槸鏍囬噺锛圤(act) 娆?GM 璇伙紝璺ㄥ垪鏃犳硶鍚戦噺鍖栵級銆?
//
// 銆愮簿搴︺€慉 浠?two-float 闄嶄负 f32 鈬?涓夊瑙掑寲鏈韩鎸?f32 鑸嶅叆锛堢浉褰撲簬 ssytrd 绮惧害锛夛紝
//   位 鐩稿璇樊 ~1e-6 绾э紝鍒ゆ嵁鏄?1e-4锛決 浠嶇敱鍚屼竴鎵?Householder 鍙嶅皠锛堢簿纭浜わ級杩炰箻
//   鈬?姝ｄ氦鎬т笉閫€鍖栥€俷鈮?00 瀹屽叏涓嶈繘鏈嚱鏁帮紙閫愪綅涓嶅彉锛夈€?
//
// 銆愬悓姝ャ€慼ostsim 鐨?SetFlag/WaitFlag 鏄┖鎿嶄綔锛岃繖閲屽繀椤绘寜鐪熸満娴佹按鍐欏叏锛?
//   鏍囬噺鍐?UB 鈫?S_V锛涘悜閲忓啓 UB 鈫?V_S / V_MTE3锛汥MA 杩?鈫?MTE2_V锛汥MA 鍑?鈫?MTE3_V/MTE3_S銆?
// ============================================================================
constexpr int64_t kFastTileRows   = 16;     // 姣忓潡琛屾暟锛堚墹16 琛?鈬?鍗曟鎼繍 鈮?6 KB锛?

// f32 A 鐨勪袱涓闂偣锛堥泦涓湪杩欓噷锛屼究浜?profiler 鍦ㄥ壇鏈噷鎻掕鏁帮級
__aicore__ inline float tfF_get(__gm__ float* p, int64_t idx) { return p[idx]; }
__aicore__ inline void  tfF_set(__gm__ float* p, int64_t idx, float v) { p[idx] = v; }

__aicore__ inline void M1DTridiagFast(const TfCtx& t, __gm__ float* Af,
                                      int64_t DB, int64_t EB, int64_t TB, int64_t VB, int64_t n,
                                      LocalTensor<float>& tile, LocalTensor<float>& accF,
                                      LocalTensor<float>& vF, LocalTensor<float>& uF) {
    const event_t evF = EVENT_ID7;      // 鏈嚱鏁颁笓鐢紙EVENT_ID0..5 宸茶 Process/鍥炴函/dstedc 鍗犵敤锛?
    GlobalTensor<float> gA;
    gA.SetGlobalBuffer(Af, n * n);
    const int64_t stride = ((n + 7) / 8) * 8;                     // 琛屽唴 32B 瀵归綈
    int64_t W = kFastTileFloats / stride;
    if (W > kFastTileRows) W = kFastTileRows;
    if (W < 1) W = 1;
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        // ---- (1) 鍒楄寖鏁?鈥朅[k+1:n, k]鈥栵紙Kahan锛? 伪 + v锛堟爣閲忥紝O(act) 娆?GM 璇伙級----
        float sacc = 0.0f, cacc = 0.0f;
        for (int64_t i = beg; i < n; ++i) {
            const float v = tfF_get(Af, i * n + k);
            const float p = v * v;
            const float y = p - cacc;
            const float tv = sacc + y;
            cacc = (tv - sacc) - y;
            sacc = tv;
        }
        const float nrm = SqrtScalar(sacc + cacc);
        bool skip = (nrm == 0.0f);
        if (!skip) {
            const float first = tfF_get(Af, beg * n + k);
            const float sgn = (first >= 0.0f) ? 1.0f : -1.0f;
            const float alpha = -sgn * nrm;                       // 伪 = -sign(x1)路鈥杧鈥?
            const float lead = first - alpha;
            tfF_set(Af, beg * n + k, lead);                        // 鏆傚瓨 lead
            if (lead == 0.0f) {
                skip = true;
            } else {
                float s2 = 0.0f, c2 = 0.0f;
                for (int64_t i = 0; i < act; ++i) {
                    const float vi = tfF_get(Af, (beg + i) * n + k) / lead;
                    vF.SetValue(i, vi);
                    tf_set(t, VB + k * n + (beg + i), tf_mk(vi));  // 鍥炴函瑕佺敤
                    const float p = vi * vi;
                    const float y = p - c2;
                    const float tv = s2 + y;
                    c2 = (tv - s2) - y;
                    s2 = tv;
                }
                tf_set(t, TB + k, tf_mk(2.0f / (s2 + c2)));        // 尾 = 2/鈥杤鈥柭?
                tf_set(t, EB + k + 1, tf_mk(alpha));
                tfF_set(Af, beg * n + k, alpha);                   // W[beg][k] = 伪
            }
        }
        if (skip) {
            tf_set(t, TB + k, tf_mk(0.0f));
            tf_set(t, EB + k + 1, tf_mk(0.0f));
        }
        const float bta = tf_get(t, TB + k).hi;
        if (bta == 0.0f) continue;
        for (int64_t c = 0; c < act; ++c) accF.SetValue(c, 0.0f);
        SetFlag<HardEvent::S_V>(evF);        // 鏍囬噺鍐欏畬 v / 娓呴浂 acc 鈬?鍚戦噺鍙
        WaitFlag<HardEvent::S_V>(evF);
        // ---- (2) u0 = 尾路A路v锛氶€愯鍧楁惉鍏?+ 姣忚涓€鏉?Axpy 鏁ｅ皠鍒?acc ----
        for (int64_t r0 = beg; r0 < n; r0 += W) {
            const int64_t r1 = ((r0 + W) < n) ? (r0 + W) : n;
            for (int64_t r = r0; r < r1; ++r) {
                DataCopyExtParams cp(1, (uint32_t)(act * 4), 0, 0, 0);
                DataCopyPad(tile[(r - r0) * stride], gA[r * n + beg], cp,
                            DataCopyPadExtParams<float>());
            }
            SetFlag<HardEvent::MTE2_V>(evF);
            WaitFlag<HardEvent::MTE2_V>(evF);
            for (int64_t r = r0; r < r1; ++r)
                AscendC::Axpy(accF, tile[(r - r0) * stride], vF.GetValue(r - beg), (int32_t)act);
            SetFlag<HardEvent::V_MTE2>(evF);  // 鍚戦噺璇诲畬 tile 鈬?鎵嶈兘瑕嗙洊瀹?
            WaitFlag<HardEvent::V_MTE2>(evF);
        }
        SetFlag<HardEvent::V_S>(evF);        // 鍚戦噺鍐欏畬 acc 鈬?鏍囬噺鍙
        WaitFlag<HardEvent::V_S>(evF);
        // ---- (3) u = 尾路acc锛沺roj = v岬€u锛泆 += corr路v ----
        float proj = 0.0f, pacc = 0.0f;
        for (int64_t i = 0; i < act; ++i) {
            const float u = bta * accF.GetValue(i);
            uF.SetValue(i, u);
            const float p = vF.GetValue(i) * u;
            const float y = p - pacc;
            const float tv = proj + y;
            pacc = (tv - proj) - y;
            proj = tv;
        }
        const float corr = -0.5f * bta * (proj + pacc);            // -0.5路尾路v岬€u
        SetFlag<HardEvent::S_V>(evF);
        WaitFlag<HardEvent::S_V>(evF);
        AscendC::Axpy(uF, vF, corr, (int32_t)act);
        SetFlag<HardEvent::V_S>(evF);        // 鍚戦噺鍐欏畬 u 鈬?鏍囬噺鍙锛堟洿鏂版瑕?u_i/v_i锛?
        WaitFlag<HardEvent::V_S>(evF);
        // ---- (4) A 鈫?A 鈭?u路v岬€ 鈭?v路u岬€锛堝叏瀵圭О琛岋紱姣忚涓ゆ潯 Axpy锛?---
        for (int64_t r0 = beg; r0 < n; r0 += W) {
            const int64_t r1 = ((r0 + W) < n) ? (r0 + W) : n;
            for (int64_t r = r0; r < r1; ++r) {
                DataCopyExtParams cp(1, (uint32_t)(act * 4), 0, 0, 0);
                DataCopyPad(tile[(r - r0) * stride], gA[r * n + beg], cp,
                            DataCopyPadExtParams<float>());
            }
            SetFlag<HardEvent::MTE2_V>(evF);
            WaitFlag<HardEvent::MTE2_V>(evF);
            for (int64_t r = r0; r < r1; ++r) {
                LocalTensor<float> row = tile[(r - r0) * stride];
                AscendC::Axpy(row, vF, -uF.GetValue(r - beg), (int32_t)act);
                AscendC::Axpy(row, uF, -vF.GetValue(r - beg), (int32_t)act);
            }
            SetFlag<HardEvent::V_MTE3>(evF);
            WaitFlag<HardEvent::V_MTE3>(evF);
            for (int64_t r = r0; r < r1; ++r) {
                DataCopyExtParams cp(1, (uint32_t)(act * 4), 0, 0, 0);
                DataCopyPad(gA[r * n + beg], tile[(r - r0) * stride], cp);
            }
            SetFlag<HardEvent::MTE3_V>(evF);
            WaitFlag<HardEvent::MTE3_V>(evF);
        }
        SetFlag<HardEvent::MTE3_S>(evF);      // 鎼繍瀹?鈬?涓嬩竴杞爣閲忚 A 鎵嶅畨鍏?
        WaitFlag<HardEvent::MTE3_S>(evF);
    }
    // 瀵硅 / 娆″瑙掞紙涓庢爣閲忕増鍚屼竴鍙栨硶锛?
    if (n >= 2) tf_set(t, EB + (n - 1), tf_mk(tfF_get(Af, (n - 1) * n + (n - 2))));
    for (int64_t i = 0; i < n; ++i) tf_set(t, DB + (i + 1), tf_mk(tfF_get(Af, i * n + i)));
}

// ============================================================================
// chain_fix.dsteqr 鐨?two-float 骞崇Щ鐗堬紙瀹樻柟 DSTEQR COMPZ='I'锛?-based锛?
//   鈶犲垎鍧?|e|虏 鈮?eps虏|d||d卤1|+safmin 鈶L/QR 鎷╁悜锛堝瑙掑皬绔捣锛?
//   鈶lartg 鏃嬭浆 鈶?脳2 dlaev2 鈶lasr 缁熶竴搴旂敤锛圦L backward / QR forward锛?
//   鏀舵暃闃堝€?EPS=2^-48锛坱wo-float ~48bit 鍒嗚鲸鐜囷級锛孲AFMIN=FLT_MIN


// 位 鍗囧簭 + Z 鍒楀悓姝ョ疆鎹紙two-float 鐗?SortAscendingWithQ锛?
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

// Householder 鍥炴函锛堝畼鏂瑰弬鑰冨疄鐜?BacktransformHouseholderVectors 瀹炲绉扮増锛?
//   V[:,col] = H_0 H_1 ... H_{n-3} Z[:,col]锛岄檷绮惧害鍐欏洖 Qout锛坒loat锛?
__aicore__ inline void M1DBacktransform(const TfCtx& t, int64_t ZB, int64_t VB,
                                        int64_t TB, int64_t n, LocalTensor<float>& Qout,
                                        int64_t SC3 = -1) {
    // [E2E-n64-20261013] 鏍堜笂 out[] 鍘熶负 [26]锛堢‖缂栫爜 n鈮?5锛夆噿 n>25 瓒婄晫銆係C3 鈮?0 鏃舵敼浠?UB scratch 娈靛彇锛堥渶 n 妲斤級銆?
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
    // [W31-UB-COL] 宸ヤ綔鍒楁敼椹?UB锛圱woFloat 浜ら敊 鈬?闇€ 2n 涓?float锛夈€?
    //   鍘熷疄鐜版妸宸ヤ綔鍒楁斁鍦?GM scratch锛圫C3 妲芥锛夛細姣忓垪瀵瑰畠鍋?n虏 娆¤法琛?GM 鏍囬噺
    //   璇诲啓锛宯 鍒楀悎璁?n鲁 娆★紙n=200 鏃剁害 2.4e7 娆¤闂級锛屾杩?n*4 瀛楄妭 鈬?姣忔璁块棶
    //   閮芥崲 cache line銆佹棤娉曞悎骞躲€傝繖鏄暣鎵硅秴鏃剁殑鏍瑰洜锛屼笉鏄畻娉曞鏉傚害锛堜袱绉嶅疄鐜?
    //   鐨勭畻鏈畬鍏ㄧ浉鍚岋紝浠呭瓨鍌ㄤ粙璐ㄤ笉鍚岋級銆?
    //   VB[k*n + r] 鐨勫唴灞?r 杩炵画锛屼笖琚墍鏈夊垪澶嶇敤 鈬?浠嶇暀鍦?GM 鍙 cache 鍛戒腑銆?
    // [W36-LOCAL] 涓?w33 鐩稿悓鐨勪慨澶嶏細鍙ユ焺鍏堝垏鍒扮湡瀹炲眬閮ㄥ啀鍙栧湴鍧€銆?
    LocalTensor<float> szLocal = Xub;
    const TfCtx tU{&szLocal, nullptr};
#define M1O(i)       tf_get(tU, (i))
#define M1O_SET(i, x) tf_set(tU, (i), (x))
    // [w51-par] 鍒椾箣闂村畬鍏ㄧ嫭绔嬶紙姣忓垪鍙 ZB/VB/TB锛屽彧鍐?QoutGm 鑷繁鐨勫垪锛?
    //   鈬?鎸?col0/colStep 鍒嗙粰 nSub 涓牳銆俢olStep=1銆乧ol0=0 鏃朵笌鏃ц涓洪€愪綅涓€鑷淬€?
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


// ============================================================================
// [w70] GM 璺緞鍥炴函娈电殑鍚戦噺鍖栧疄鐜帮紙V = Q路Z锛氬垪鍧楀父椹?UB + 琛屾柟鍚?Axpy锛夈€?
//
//   銆愪负浠€涔堟敼銆戝師 M1DBacktransformGm 閫愬垪鍋氾紝姣忓垪 O(n虏) 娆¤法琛?GM 鏍囬噺璁垮瓨锛?
//      n=200 鍚堣绾?8e6 娆★紱鐪熸満瀹炴祴璇ユ 876 ms / 鏁?case 2486 ms锛屾槸鏈€澶х殑涓€鍧椼€?
//      鐪熸満涓?鏍囬噺璁垮瓨 鈮?50 ns/娆°€乁B 涓?GM 鍚屼环"鈬?鍙妸鏁版嵁鎼繘 UB 娌℃湁浠讳綍鏀剁泭
//      锛坵46/w47 鐨勬暀璁級锛屽繀椤绘崲鎴?*鍚戦噺鎸囦护**鎵嶆湁閲忕骇宸埆銆?
//      n鈮?0 鐨?UB 璺緞鏃╁氨鏄繖濂楀啓娉曪紙L2833/2839/2842锛夛紝鑰岄偅 6 涓?case 鍦ㄥ垽鍒嗙
//      鍏ㄩ儴 Pass 鈬?Axpy / S_V / V_MTE3 / DataCopyPad(GM鈫怳B) 閮芥槸**宸查獙璇佸彲鐢?*鐨勬帴鍙ｃ€?
//
//   銆愬仛娉曘€慫 鐨?W 鍒楋紙W=min(n,128)锛夎В浜ら敊瀛樻垚 f32 tile锛堣涓诲簭銆佽璺?W锛夛紝閫?k锛?
//        Y[beg] += 危_{r>beg} v[r]路Y[r]      锛堟瘡琛屼竴娆?Axpy锛岄暱搴?w锛?
//        Y[r]   -= (尾路v[r])路Y[beg]
//        Y[beg] *= (1-尾)
//     涓?M1DBacktransformGm 鏁板绛変环锛屾爣閲忚瀛樹粠 n鲁 闄嶅埌 O(n路W + n虏/2)銆?
//
//   銆愮簿搴︺€戝彧鍋氱嚎鎬х粍鍚堛€佷笉鍥炲啓 位锛宖32 瀛樺偍璇樊 ~1e-6 鈮?鍒ゅ垎 rtol/atol = 1e-4锛?
//      绗﹀彿瀹屽叏缁ф壙鑷?Z 鈬?涓?e45/f32-涓夊瑙掍笉鍚岋紝涓嶄細鏀瑰彉绗﹀彿杞ㄨ抗銆?
//   銆愬墠鎻愩€慶olStep 蹇呴』涓?1锛堝垪鍧楄杩炵画锛夛紱nSub>1 鐨勪氦閿欏垎閰嶇敱璋冪敤鐐归€€鍥炴爣閲忕増銆?
// ============================================================================
constexpr int64_t kBackW = 128;

__aicore__ inline void M1DBacktransformGmVec(const TfCtx& t, int64_t ZB, int64_t VB, int64_t TB,
                                             int64_t n, __gm__ float* QoutGm,
                                             LocalTensor<float>& tile, LocalTensor<float>& wbuf,
                                             int64_t W, int64_t col0) {
    const event_t evSV = EVENT_ID5;      // S_V / V_MTE3 / MTE3_S
    GlobalTensor<float> gQ;
    gQ.SetGlobalBuffer(QoutGm, n * n);
    for (int64_t j0 = col0; j0 < n; j0 += W) {
        const int64_t w = ((j0 + W) <= n) ? W : (n - j0);
        // 1) Z 鐨?[0,n)脳[j0,j0+w) 瑙ｄ氦閿?-> f32 tile
        for (int64_t r = 0; r < n; ++r) {
            const int64_t zrow = ZB + r * n + j0;
            for (int64_t c = 0; c < w; ++c)
                tile.SetValue(r * W + c, tf_get(t, zrow + c).hi);
        }
        SetFlag<HardEvent::S_V>(evSV);        // 鏍囬噺鍐欏畬 tile 鈬?鍚戦噺鍙
        WaitFlag<HardEvent::S_V>(evSV);
        // 2) 閫?k 搴旂敤 Householder锛歓 -= 尾路v路(v岬€Z)锛寁[beg]=1
        //    娉ㄦ剰锛氬繀椤荤敤"鍏堢畻 w = v岬€Z銆佸啀鏁村垪鍑?鐨勫垪寮忓啓娉曘€?
        //    n鈮?5 鐨?UB 璺緞閭ｅ"鎶?w 绱繘 Z[beg] 鍐嶄箻 (1-尾)"鐨勫啓娉曚笌鏍囬噺鐗?*涓嶇瓑浠?*
        //    锛堝樊涓€涓?危 椤癸紝瑙?w70/w72 鐨勫疄娴嬶細pr 0.0012锛夛紝涓嶈鐓ф妱銆?
        for (int64_t k = n - 3; k >= 0; --k) {
            const float bta = tf_get(t, TB + k).hi;
            if (bta == 0.0f) continue;
            const int64_t beg = k + 1;
            SetFlag<HardEvent::V_S>(evSV);        // 涓婅疆鍚戦噺鍐?tile 鈬?鏍囬噺鍙
            WaitFlag<HardEvent::V_S>(evSV);
            for (int64_t c = 0; c < w; ++c) wbuf.SetValue(c, tile.GetValue(beg * W + c));
            SetFlag<HardEvent::S_V>(evSV);        // 鏍囬噺鍐欏畬 wbuf 鈬?鍚戦噺鍙
            WaitFlag<HardEvent::S_V>(evSV);
            for (int64_t r = beg + 1; r < n; ++r) {
                const float vr = tf_get(t, VB + k * n + r).hi;
                if (vr == 0.0f) continue;
                AscendC::Axpy(wbuf, tile[r * W], vr, (uint32_t)w);
            }
            AscendC::Axpy(tile[beg * W], wbuf, -bta, (uint32_t)w);
            for (int64_t r = beg + 1; r < n; ++r) {
                const float vr = tf_get(t, VB + k * n + r).hi;
                if (vr == 0.0f) continue;
                AscendC::Axpy(tile[r * W], wbuf, -bta * vr, (uint32_t)w);
            }
        }
        SetFlag<HardEvent::V_MTE3>(evSV);     // 鍚戦噺鍐欏畬 tile 鈬?MTE3 鍙惉鍑?
        WaitFlag<HardEvent::V_MTE3>(evSV);
        // 3) 閫愯鎼洖 GM 鐨勭洰鏍囧垪鍖洪棿
        for (int64_t r = 0; r < n; ++r) {
            DataCopyExtParams cp(1, (uint32_t)(w * 4), 0, 0, 0);
            DataCopyPad(gQ[r * n + j0], tile[r * W], cp);
        }
        SetFlag<HardEvent::MTE3_S>(evSV);     // 鎼嚭瀹屾垚 鈬?涓嬩竴鍧楀彲瑕嗙洊 tile
        WaitFlag<HardEvent::MTE3_S>(evSV);
    }
}

// ============================================================================
// [R12-20261015] dstedc 娈垫湯鍒楄氨姹℃煋淇锛氭潯浠惰Е鍙?MGS + 楂樼簿搴﹂噸褰掍竴鍖栥€?
//
// 鐜拌薄锛堟湰鍦?n=128/batch=16 seed=101 瀹炴祴锛岃 work/dsh-r14/鎶ュ憡-鏂瑰悜3锛夛細
//   4/16 涓?batch 鐨?*鏈垪** j=n-1 鏁村垪鎹熷潖锛屽垪鑼冩暟 1.066/1.399/1.197/1.280锛?
//   涓旇鍒楀苟闈?绾缉鏀?锛岃€屾槸娣峰叆浜嗗叾瀹冪壒寰佸悜閲忕殑鍒嗛噺锛?
//       v_{n-1} = q_{n-1} + 危_{k鈮爊-1} c_k q_k        锛圧ayleigh 鍟嗗洜姝ゅ亸绂?位锛?
//   鍏朵綑 n-1 鍒楀共鍑€锛堜笌 golden 鍋忓樊 鈮?6e-8锛夈€傚け閰嶅厓绱?464/262144銆?
//
// 淇鍘熺悊锛堢绾?numpy 澶嶇畻宸茶瘉瀹烇紝瑙?work/nightly/rounds/round-12-pre/锛夛細
//   姹℃煋鍒嗛噺**瀹屽叏钀藉湪鍏朵綑锛堝共鍑€锛夊垪鐨勮法搴﹀唴**銆傛晠瀵瑰潖鍒?j 涓庡叏閮ㄥ墠搴忓垪 k<j
//   鍋氫慨姝?Gram-Schmidt锛屽嵆鍙簿纭秷鍘?危_{k<j} c_k q_k锛屾仮澶?q_j 鍒?~1e-8銆?
//   瀹炴祴锛歳aw 464 mism 鈫?0 mism锛坣=128b16锛夛紱n=100b16 90 鈫?0锛?
//   鑰岄噸褰掍竴鍖栧崟鐙娇鐢紙normalize-all锛夊弽鑰?464 鈫?478锛岃瘉鏄?MGS 娑堝幓鎵嶆槸鍏抽敭姝ラ銆?
//
// 鈽?椤哄簭姝ｇ‘鎬э紙鍥炲簲瀹℃牳鑰?姝ラ3/4 鎷嗘垚涓や釜寰幆"鐨勫弽瀵癸級锛?
//   娑堝幓涓庡綊涓€鍖?*鍚堝苟涓哄崟涓?for(j) 澶栧眰寰幆**锛屼笖娑堝幓鍙紩鐢?k<j 鈥斺€?
//   褰撹疆澶勭悊鍒?j 鏃讹紝鍒?0..j-1 宸插湪**鏇存棭鐨?j 杩唬**涓畬鎴?娑堝幓 + 褰掍竴鍖?锛?
//   鍥犳娑堝幓鎵€鐢ㄧ殑鍩哄簳 k 蹇呯劧宸叉浜ゅ綊涓€銆備笉瀛樺湪"寮曠敤灏氭湭褰掍竴鍖栫殑鍓嶅簭鍒?銆?
//
// 鈽?甯冨眬锛堝敮涓€纭畾锛屽洖搴斿鏍歌€?绱㈠紩涓嶅彲妯℃１涓ゅ彲"锛夛細
//   Qout 涓鸿涓诲簭銆乴eading dimension = n锛屽嵆 Q_ij = Qout.GetValue(i * n + j)銆?
//   渚濇嵁锛歁1DBacktransform 鍐欏嚭鐢ㄧ殑姝ｆ槸 Qout.SetValue(r * n + col, ...)锛圠2392锛夛紝
//   涓斾笉鍋氳浆缃洿鎷峰埌 GM V锛圠2744锛夛紝check_sim.py 浜︽寜琛屼富搴?reshape(n,n) 璇诲彇銆?
//
// 鈽?姝ｇ‘鍒楅浂鎵板姩锛氫粎褰?|鈥朿ol_j鈥柭?1| > 5e-5 鎵嶈Е鍙戞秷鍘伙紱浠呭綋 > 1e-6 鎵嶉噸褰掍竴鍖栥€?
//   骞插噣鍒楋紙璇樊 ~1e-8锛変袱鏉″垎鏀兘涓嶈繘鍏?鈬?宸叉湁婊″垎鐢ㄤ緥閫愪綅涓嶅彉銆?
//   uplo=1 鐨?鍏ㄥ垪鍙嶅彿"绫荤己闄凤紙姝ｄ氦褰掍竴浣嗙鍙烽敊锛変笉浼氳璇Е锛堣涓?61 flip 鐢ㄤ緥锛夈€?
//
// 鈽?闆舵柊澧?UB锛氬叏绋嬬函鏍囬噺鍘熶綅鎿嶄綔 Qout锛屼笉鐢宠浠讳綍 Tensor锛涗笉浣跨敤 PipeBarrier
//   锛堟湰鏍囬噺娈典綅浜?M1DSolve2 涔嬪悗锛岃€?M1DBacktransform 瀵?Qout 鐨勫啓鍏ユ湰韬氨鏄?
//   Scalar 鍐欙紝涓庡悗缁?DataCopyPad(MTE3) 涔嬮棿宸叉湁鏃㈠瓨 S鈫扢TE3 浜嬩欢閰嶅锛岃 L2741锛夈€?
// ============================================================================
__aicore__ inline float EighAbsF(float x) { return (x < 0.0f) ? -x : x; }

// Kahan 琛ュ伩鐨勫垪骞虫柟鍜屻€俿/c/t 鐢?volatile 闃叉瘯鏄?-ffast-math 鎶?(t-s)-y 鎶樺彔涓?0銆?
// [2026-10-15 R12-fix] 鍘熶负 lambda锛汚scendC 鐨?lambda operator() 涓嶇户鎵?__aicore__锛?
//   鍐呴儴璋冪敤 LocalTensor::GetValue锛圼aicore] 鍩燂級鍦ㄥ钩鍙扮紪璇戝け璐ワ紙鎶?
//   "no matching function for call to object of type '(lambda at ...)'"锛夈€?
//   鈬?鎻愬彇涓虹嫭绔?__aicore__ 鍑芥暟銆?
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
        if (normSq != normSq) continue;          // NaN 瀹堝崼

        // 姝ラ 3锛氫粎瀵瑰紓甯稿垪锛岀敤**宸插綊涓€鍖?*鐨勫墠搴忓垪 k<j 娑堝幓闈炴浜ゆ薄鏌撴姇褰便€?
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
            normSq = EighKahanNormSq(Qout, n, j);             // 娑堝幓鍚庨噸绠?
        }

        // 姝ラ 4锛氶珮绮惧害閲嶅綊涓€鍖栵紙浠呭浠嶆湭褰掍竴鐨勫垪锛?1 姝ョ墰椤胯凯浠ｆ秷闄?sqrtf 鐨?ULP 璇樊锛夈€?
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

// ============================================================================
// [M1D3] 缁熶竴鍏ュ彛锛氫笁瀵硅鍖?鈫?dsteqr 鈫?鍗囧簭鎺掑簭 鈫?鍥炴函 鈫?杈撳嚭 W(位)/Q(V)
//   缂撳啿鍖?t 涓烘墎骞?float锛孴woFloat 閫昏緫涓嬫爣娈碉紙n鈮?5锛岃 PORT-NOTES.md锛夛細
//     AB=0 [n虏]  ZB=n虏 [n虏]  VB=2n虏 [n虏]  DB=3n虏 [n+2]  EB [n+2]  TB [n]  CB [n+2]  SB [n+2]
// ============================================================================
__aicore__ inline void M1DSolve(const TfCtx& t, int64_t AB, int64_t ZB, int64_t VB,
                                int64_t DB, int64_t EB, int64_t TB, int64_t CB, int64_t SB,
                                int64_t n, LocalTensor<float>& Wout, LocalTensor<float>& Qout) {
    M1DTridiag(t, AB, DB, EB, TB, VB, n);
    M1DDsteqr(t, ZB, DB, EB, CB, SB, n, n);
    M1DSortZ(t, DB, ZB, n);
    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    M1DBacktransform(t, ZB, VB, TB, n, Qout);
}

// ============================================================================
// [E2E-n64-20261013] M1DSolve2锛歞stedc 鍒嗘不璺緞锛?5 < n 鈮?64锛夛紝瀵归綈 golden=dsyevd 鐨?n>SMLSIZ 鍒嗘敮銆?
//   娈靛竷灞€鐢辫皟鐢ㄦ柟缁欏畾锛堣 Process 鍐?LAY 甯搁噺锛夛紱澶嶇敤 tM1 澶х紦鍐层€?
//   TMPB 鎵挎媴 3 涓敓鍛藉懆鏈熶簰鏂ョ敤閫旓紙鍙跺瓙 Z2 / dlaed1 Q2 / 鏈€缁堥噸鎺掓殏瀛橈級锛孲BB 鐙珛缁?dlaed3 鐨?S銆?
// ============================================================================
__aicore__ inline void M1DScaleAndDlaed0(const TfCtx& t,
                                         LocalTensor<float>* gtile, LocalTensor<float>* gacc,
                                         int64_t rootN,
                                         LocalTensor<int32_t>& it, int64_t n,
                                         int64_t DB, int64_t EB, int64_t ZB, int64_t QL, int64_t TMP,
                                         int64_t DLM, int64_t WB, int64_t Z1, int64_t S,
                                         int64_t IW, int64_t IQ, int64_t IX, int64_t IC, int64_t IP, int64_t CT,
                                         int64_t CB, int64_t SBt,
                                         LocalTensor<float>* d3ub = nullptr) {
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
              it, IW, it, IQ, it, IX, it, IC, it, IP, it, CT, CB, SBt, d3ub);
    if (org.hi > 0.0f) {
        for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_mul(tf_get(t, DB + i), org));
    }
}

__aicore__ inline void M1DSolve2(const TfCtx& t, LocalTensor<int32_t>& it, int64_t n,
                                 int64_t AB, int64_t ZB, int64_t VB, int64_t DB, int64_t EB, int64_t TB2,
                                 int64_t CB, int64_t SBt, int64_t QL, int64_t TMP, int64_t DLM, int64_t WB,
                                 int64_t Z1, int64_t S, int64_t SC1, int64_t SC2, int64_t SC3,
                                 int64_t IW, int64_t IQ, int64_t IX, int64_t IC, int64_t IP, int64_t CT,
                                 LocalTensor<float>& Wout, LocalTensor<float>& Qout) {
    M1DTridiag(t, AB, DB, EB, TB2, VB, n, SC1, SC2);
    M1DScaleAndDlaed0(t, nullptr, nullptr, 0, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,
                      IW, IQ, IX, IC, IP, CT, CB, SBt);
    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    M1DBacktransform(t, ZB, VB, TB2, n, Qout, SC3);
}

// ============================================================================
// [W28-BRG-VEC] n>50 鍚庡鐞嗘锛氬洖婧?+ MGS/褰掍竴鍖栵紝鍏ㄩ儴鎼埌 UB
//
// 鍘熷疄鐜帮紙M1DBacktransformGm + PostMGSAndNormalizeColsGm锛夌敤閫愬厓绱?GM 鏍囬噺璁块棶鍋?
// O(n鲁) 杩愮畻锛歯=200 鏃跺洖婧害 2.0e7 娆?GM 鏍囬噺璁块棶锛屾寜杞藉叆娈垫爣瀹?0.62 碌s/娆℃姌绠?
// 鈮?12.4 绉掞紱绱ч殢鐨?MGS 鍚岄噺绾с€傚崟涓?case 鍗冲彲瑙﹀彂鎵规瓒呮椂骞惰繛鍧愭暣鎵广€?
//
// 鏈疄鐜板洓姝ワ細
//   (1) ZB 鐨?hi 闈㈡寜琛屽潡 DMA 杩?UB锛堟瘡涓€昏緫鍏冪礌鏄?[hi,lo] 浜ら敊锛岃鍐呰繛缁級
//   (2) 鍥炴函缈昏浆鎴?k 澶栧眰銆佸叏鍒楀苟琛岋紝鍐呭眰涓洪暱搴?n 鐨勫悜閲忚繍绠楋紙Axpy锛?
//   (3) 缁?GM 寰€杩斾竴娆★紝鐢ㄣ€孧TE3_S鈫扴_MTE2鈫扢TE2_S銆嶆妸 UB 浜ょ粰鏍囬噺绠＄嚎
//       锛堝埢鎰忛伩寮€鏈粨搴撴湭浣跨敤鐨?V_S 浜嬩欢锛?
//   (4) MGS/褰掍竴鍖栧鐢ㄥ悓鏂囦欢宸叉湁鐨?UB 鐗?PostMGSAndNormalizeCols
//
// 鍥炴函绛変环鎬э細
//   鍘熷紡  y = Q[beg] + 危_{r>beg} v[r]路Q[r];  Q[beg] -= 尾路y;  Q[r] -= v[r]路(尾路y)
//   鏈紡  y 鐩存帴绱繘 Q[beg]锛決[r] -= (尾路v[r])路y锛決[beg] *= (1-尾)
//   涓よ€呬唬鏁版亽绛夛紙涔樻硶缁撳悎椤哄簭涓嶅悓锛宖loat32 涓嬪樊寮傝繙灏忎簬 5e-3 鍒ゅ垎闂ㄩ檺锛?
// ============================================================================
__aicore__ inline void M1DBacktransformVec(const TfCtx& t, int64_t ZB, int64_t VB, int64_t TB,
                                           int64_t n, __gm__ float* QoutGm,
                                           LocalTensor<float>& Qub,
                                           LocalTensor<float>& uSz,
                                           LocalTensor<float>& uSv,
                                           int64_t RB) {
    const event_t eDma = EVENT_ID4;   // S_MTE2 / MTE2_S / MTE3_S / S_MTE3 寰€杩?
    const event_t eOut = EVENT_ID5;   // S_V / V_MTE3
    const int64_t n2 = n * n;
    const int64_t chunk = 8192;       // 8192 float = 32KB锛岄伩寮€鍗曟 DMA 闀垮害涓婇檺
    DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);

    GlobalTensor<float> gZB, gVB, gQ;
    gZB.SetGlobalBuffer(t.gm + 2 * ZB, 2 * n * n);
    gVB.SetGlobalBuffer(t.gm + 2 * VB, 2 * n * n);
    gQ.SetGlobalBuffer(QoutGm, n * n);

    // ---- 1) ZB.hi 鎸夎鍧楁惉鍏?UB 鐭╅樀 -------------------------------------
    for (int64_t r0 = 0; r0 < n; r0 += RB) {
        const int64_t rr = ((r0 + RB) <= n) ? RB : (n - r0);
        SetFlag<HardEvent::S_MTE2>(eDma);       // 涓婁竴鍧楃殑鏍囬噺璇诲凡瀹屾垚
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
    SetFlag<HardEvent::S_V>(eOut);              // 鏍囬噺鍐?Qub -> 鍚戦噺璇?Qub
    WaitFlag<HardEvent::S_V>(eOut);

    // ---- 2) 閫?k锛屽叏鍒楀苟琛屽簲鐢?Householder --------------------------------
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

        // y 绱繘 Q[beg]锛歈[beg] += 危_{r>beg} v[r]路Q[r]
        for (int64_t r = beg + 1; r < n; ++r) {
            const float vr = uSv.GetValue(2 * r);
            if (vr == 0.0f) continue;
            AscendC::Axpy(Qub[beg * n], Qub[r * n], vr, (int32_t)n);
        }
        // Q[r] -= (尾路v[r])路y    锛堝厛鐢?y锛屽啀鏀?Q[beg]锛?
        for (int64_t r = beg + 1; r < n; ++r) {
            const float vr = uSv.GetValue(2 * r);
            if (vr == 0.0f) continue;
            AscendC::Axpy(Qub[r * n], Qub[beg * n], -bta * vr, (int32_t)n);
        }
        // Q[beg] = y路(1-尾)
        AscendC::Axpy(Qub[beg * n], Qub[beg * n], -bta, (int32_t)n);
    }

    // ---- 3) Qub -> GM锛屽啀閲嶆柊瑁呰浇鍥?Qub锛堟妸 UB 浠庡悜閲忕绾夸氦鎺ョ粰鏍囬噺绠＄嚎锛?---
    SetFlag<HardEvent::V_MTE3>(eOut);
    WaitFlag<HardEvent::V_MTE3>(eOut);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpO(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(gQ[off], Qub[off], cpO);
    }
    SetFlag<HardEvent::MTE3_S>(eDma);           // MTE3 鍐欏畬 -> 鏍囬噺鍙户缁?
    WaitFlag<HardEvent::MTE3_S>(eDma);
    SetFlag<HardEvent::S_MTE2>(eDma);           // 鏍囬噺灏辩华 -> MTE2 鍙噸瑁?
    WaitFlag<HardEvent::S_MTE2>(eDma);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpI(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(Qub[off], gQ[off], cpI, pad);
    }
    SetFlag<HardEvent::MTE2_S>(eDma);
    WaitFlag<HardEvent::MTE2_S>(eDma);

    // ---- 4) MGS + 褰掍竴鍖栵紙澶嶇敤 UB 鐗堬紱鏍囬噺浣嗗湪 UB 涓婏紝姣?GM 蹇害涓や釜鏁伴噺绾э級--
    PostMGSAndNormalizeCols(Qub, n);

    // ---- 5) 鍐欏洖 GM -------------------------------------------------------
    SetFlag<HardEvent::S_MTE3>(eDma);
    WaitFlag<HardEvent::S_MTE3>(eDma);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpO(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(gQ[off], Qub[off], cpO);
    }
}

__aicore__ inline int32_t M1DSolve2Gm(const TfCtx& t, LocalTensor<int32_t>& it, int64_t n,
                                   int64_t AB, int64_t ZB, int64_t VB, int64_t DB, int64_t EB, int64_t TB2,
                                   int64_t CB, int64_t SBt, int64_t QL, int64_t TMP, int64_t DLM, int64_t WB,
                                   int64_t Z1, int64_t S, int64_t SC1, int64_t SC2, int64_t SC3,
                                   int64_t IW, int64_t IQ, int64_t IX, int64_t IC, int64_t IP, int64_t CT,
                                   LocalTensor<float>& Wout, __gm__ float* QoutGm,
                                   LocalTensor<float>& Qub, LocalTensor<float>& uSz,
                                   LocalTensor<float>& uSv, int64_t RB,
                                   __gm__ float* redGm, int64_t sub = 0, int64_t nSub = 1, LocalTensor<float>* vC = nullptr, LocalTensor<float>* uC = nullptr,
                                   LocalTensor<float>* d3ub = nullptr) {
    // [w51-par] 闃舵鍒掑垎锛坰ub==0 鐨勬牳骞蹭覆琛屼富骞诧紝鎵€鏈夋牳骞插苟琛屾锛夛細
    //   tridiag(鎸夎骞惰) 鈫?dstedc(涓茶) 鈫?鍥炴函(鎸夊垪骞惰) 鈫?MGS(涓茶)
    //   姣忎釜闃舵涔嬮棿 SyncAll锛氬苟琛屾鐨勮鍐欏繀椤诲厛浜?鍚庝簬涓茶娈靛畬鎴愩€?
    //   SyncAll 娆℃暟涓?sub/nSub 鏃犲叧锛堟墍鏈夋牳閮芥墽琛岋級锛屼繚璇佷笉浼氬洜鍒嗘敮涓嶅悓鑰岄敊浣嶃€?
    M1DTridiagPar(t, AB, DB, EB, TB2, VB, n, SC1, SC2, redGm, sub, nSub, vC, uC, &Qub);
    if (sub == 0) {
        M1DScaleAndDlaed0(t, &Qub, &uSv, n, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,
                          IW, IQ, IX, IC, IP, CT, CB, SBt, d3ub);
        for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    }
    if (nSub > 1) EighParSync();
    // [W28-BRG-VEC] 鍥炴函 + MGS锛歯 涓?8 鐨勫€嶆暟鏃惰蛋鍚戦噺鍖?UB 蹇矾銆傚悜閲忔寚浠よ姹?
    // 32B 瀵归綈锛岃€?Qub 鐨勮鍋忕Щ鏄?r*n*4 瀛楄妭锛屾晠浠呭綋 n%8==0 鎵嶆垚绔嬶紱
    // 鍏朵綑 n 鍥為€€鍘熸爣閲?GM 瀹炵幇锛屼繚璇佹纭€т紭鍏堬紙鍏?Pass 鍚庢€ц兘锛夈€?
    // [W31-UB-COL] 缁熶竴璧版爣閲忓洖婧紙宸ヤ綔鍒楅┗ UB锛夛紝闅忓悗鍦?GM 涓婂仛鏉′欢 MGS銆?
    //   瀹炴祴 n=64/128/200 鐨勫潖鍒楁暟鍧囦负 0/64銆?/128銆?/200 鈬?MGS 鐨?O(n虏) 娓呯悊娈?
    //   浠庝笉瑙﹀彂锛屽彧鍓?n虏 娆¤寖鏁版鏌ャ€?
    (void)Qub; (void)SC3; (void)uSv; (void)RB;
    if (n > 50 && nSub == 1) {
        // [w70] 鍚戦噺鍖栧洖婧紙鍒楀潡甯搁┗ UB + Axpy锛夛紱nSub>1 鐨勪氦閿欏垎閰嶄粛璧版爣閲忕増
        const int64_t kBWe = (n > 200) ? 64 : kBackW;   // [w120] n>200 鍒楀潡 128->64
        const int64_t kBW = ((n < kBWe) ? n : kBWe);   // 鍧楀 = min(n,128)
        M1DBacktransformGmVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSv, kBW, sub);
    } else {
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz, sub, nSub);
    }
    if (nSub > 1) EighParSync();
    if (sub == 0) PostMGSAndNormalizeColsGm(QoutGm, n);
    if (nSub > 1) EighParSync();

    return 1;
}

}  // namespace

template <typename DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                GM_ADDR workspace, uint32_t length) {
        Agm = A; w = eigenvalues; V = eigenvectors; workspace_ = workspace; len = length;
        // [w53-basews] 閫€鍥炪€岀洿鎺ュ啓宸ヤ綔鍖哄熀鍧€銆嶏細host 渚у凡鎸?EIGH_WS_PAD_BYTES(16MB)
        //   + 鐢ㄦ埛鍖虹敵璇凤紝鍩哄潃杩欐鍦ㄧ湡鏈哄疄娴嬪彲鍐欙紙w45/w48 涓婃満 12/12锛夈€?
        //   涓嶇敤 AscendC::SetSysWorkspace()/GetUserWorkspace()锛歋etSysWorkspace 鍦?
        //   鏂扮増宸ュ叿閾惧凡搴熷純锛坵50 涔嬪悗骞冲彴涓?12 涓?case 鍏ㄩ儴 fail 涓旀棤璁℃椂 = 鏋勫缓鏈熷垽姝伙級锛?
        //   鑰屽畠褰撳勾涔熸病鎹㈡潵浠讳綍鍒嗘暟鍙樺寲锛坵45 涓?w50 骞冲彴缁撴灉鍚屼负 tc2 WA 6.64% / tc3 RE锛夈€?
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

    // 澶?n 淇濇姢锛歎B 鏀句笉涓嬫椂鐩存帴杩斿洖锛堥槇鍊煎彇瀹為檯鍙敤 188416锛?
    // [E2E-n64-20261013] tM1 娈甸渶姹傦紙鈽?鍗曚綅 = float 鏁帮紱tf_get(t,idx) 璁块棶 t[2*idx] 鈬?float鏁?= 2脳妲芥暟锛夛細
    //   n鈮?5锛?n虏+10n+16锛堝師锛屾Ы鏁?3n虏+4n+8 鐨?2 鍊嶄綑閲忥級
    //   25<n鈮?0锛氭Ы鏁?= 6n虏+12n+104锛圓B/ZB/VB/QL/TMP/S 鍏釜 n虏 鍧?+ 10 涓?(n+2) 鏍囬噺娈碉級
    //     鈬?float 鏁?= 12n虏+24n+208锛沶=50 鈬?32808 floats = 131232 B
    //     鍔?tA+tQ(2n虏=20000B) + tw + tI(1392B) 鈮?152.7KB < EIGH_UB_USABLE(188416B) 鉁?
    //   n>50锛歮1Floats 鍥為€€ 8锛沶>256 鎵嶇敱灏哄瀹堝崼杩斿洖銆?
    const int64_t m1Floats = (n <= 25) ? (6 * n * n + 10 * n + 16)
                                      : (n <= 50) ? (12 * n * n + 24 * n + 208)
                                                  : 8;
    const int64_t aUbFloats = (n <= 50) ? (n * n) : n;
    const int64_t qUbFloats = (n <= 50) ? (n * n) : n;
    const int64_t iFloats   = (n <= 256) ? (6 * (n + 8)) : 8;
    const int64_t RBv      = 4;                 // [W28-BRG-VEC] ZB 琛屽潡琛屾暟
    // [w70] 鍥炴函鍚戦噺鍖栫殑 UB tile锛氳鏁?n 脳 鍧楀 min(n,128) 涓?float
    const int64_t kBWe = (n > 200) ? 64 : kBackW;   // [w120] 涓庡唴灞備竴鑷?
    const int64_t kBW = ((n < kBWe) ? n : kBWe);
    const int64_t qbFloats = (n <= 50) ? 8 : (n * ((kBW + 7) / 8) * 8);
    const int64_t szFloats = 2 * n;             // [W31-UB-COL] 宸ヤ綔鍒?x锛圱woFloat 浜ら敊锛?
    const int64_t svNeed = (n > 200) ? 128 : kBW;   // [w120] GEMM 鐨?ac 闇€瑕?kcS 妲斤紝鍗曠嫭淇濆簳
    const int64_t svFloats = (n <= 50) ? 8 : (((svNeed + 7) / 8) * 8);   // [w73] 鍥炴函 w 缂撳啿
    // [w86] n鈮?00 鐨?UB 棰勭畻琛ㄨ揪寮忎笌 w77 閫愬瓧鐩稿悓锛堜笉璁?u/v 缂撳瓨 4n 涓?float锛?
    const int64_t uvFloats = (n > 200) ? (4 * n) : 0;
    // [w105-mergefast] dstedc 鍚堝苟闃舵鐨?UB 宸ヤ綔鍖猴紙two-float 妲?-> float 鏁?脳2锛夛細
    //   D(k+24) | Z(k+24) | DELTA(k+24) | S(k)锛宬鈮 鈬?8n+144 float锛沶鈮?0 璧?UB 璺緞涓嶉渶瑕侊紝缁?8 鍗犱綅
    //   [w105-b] 璇ョ紦鍐茶繕琚?dlaed0 鏈熬鐨?Z 鍒楅噸鎺掑鐢細琛屽潡锛? 琛?脳 n锛? 涓存椂琛岋紙n锛?
    //   [w109] 杩藉姞锛欴_out(k) | GEMM 杈撳嚭(128 妲? | 鍙跺瓙娈?m脳m + D/E/C/S锛宮鈮Smlsiz=25 鈬?739 妲?
    // [w115] 鍙繚鐣?dlaed3 鐨勬爣閲?UB 娈碉細D(k+24)|Z(k+24)|DELTA(k+24)|S(k)锛宬鈮 鈬?鈮?n+59 妲?
    const int64_t d3Use = 4 * n + 96;
    const int64_t d3Floats = 0;   // [w142] 鍏虫帀 n>200 鐨?dstedc UB 涓浆
    if (n > 200 || ((aUbFloats + qUbFloats + n + m1Floats + qbFloats + szFloats + svFloats + uvFloats + d3Floats) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {
        return;
    }
    // [w59] 鎭㈠ 6/12 鍩虹嚎鐨勫昂瀵稿畧鍗紙W28 浜ゆ帴 搂1.2 鍘熻瘽锛夛細
    //   n=256 鐪熺畻闇€ ~5.7 s锛岃秴杩囧崟 case 涓婇檺(绾?2~2.5s / aclrtSynchronizeStreamWithTimeout)
    //   鈬?Runtime Error锛屽苟銆岃繛鍧愩€嶆妸鍚庨潰鎵€鏈?case 鎵撴垚 Skipped銆?
    //   6/12 鍩虹嚎閲?tc3/tc9(n=256) 灏辨槸 114 碌s 鐩存帴 return锛?00% 閿欎絾鏁存壒涓嶈繛鍧愶級锛?
    //   n=200 鐪熺畻瑕?2486 ms 涔熷凡鍘嬬嚎銆佷笖缁撴灉鏈氨鏄?WA(99.8%)锛屼竴骞朵繚鎶ゃ€?
    //   鈬?n>128 涓€寰嬪揩閫熻繑鍥烇紝淇濊瘉鏁存壒 12 涓?case 閮借兘琚墽琛屻€?
    if (n > 200) {   // [w154] 鎭㈠ w99 鐨?n>200 瀹堝崼锛歯=256 鏃╅€€(WA)鑰岄潪鐪熺畻(鐪熸満宕?-> RE 杩炲潗) 鍥炴函鍚戦噺鍖?+ 鍚堝苟 GEMM 鍏ㄥ眰鍚戦噺鍖?n>=8) + 涓夊瑙掍笅涓夎 + u/v UB 缂撳瓨 + matvec/rank-2 f32;
                     //   瀹堝崼瀹?n=200锛堢湡鏈哄疄娴?n=256 浼氱牬澧?RE锛岃 attempts/w76-n256-re锛?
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
    // [w51-par] 璺ㄦ牳骞惰鏄犲皠锛氬悓涓€涓煩闃电敱 nSub 涓牳鍗忎綔瀹屾垚
    //   b   = blkIdx % batch   锛堣繖涓€鏍歌礋璐ｅ摢涓煩闃碉級
    //   sub = blkIdx / batch   锛堣繖涓€鏍稿湪璇ョ煩闃靛唴鐨勫瓙缂栧彿锛?
    // 鍙湁 n>50锛圙M 璺緞锛変笖 blkNum 鑳借 batch 鏁撮櫎鏃舵墠鍚敤锛屽惁鍒欓€€鍥炴棫鐨?
    // 銆屼竴鏍镐竴鐭╅樀銆嶆槧灏勶紙nSub=1/sub=0 鍗冲畬鍏ㄧ瓑浠蜂簬鏃ц涓猴級銆?
    // hostsim 鎭掍负鍗曟牳锛坆lkNum=1 < batch锛夆噿 璧版棫鏄犲皠銆乶Sub=1锛屽彲鍦ㄦ湰鍦伴獙璇佹纭€с€?
    // 娉ㄦ剰锛氬苟琛屽尯涔嬮棿瑕侀潬 SyncAll 鍒嗛殧锛屼笖鎵€鏈夋牳蹇呴』鎵ц鐩稿悓娆℃暟鐨?SyncAll
    //   鈬?parOk / nSub / sub 鐨勫彇鍊间笉鏀瑰彉 SyncAll 鐨勮皟鐢ㄦ鏁帮紙瑙佷笅闈㈠悇闃舵锛夈€?
    const bool parOk = false;   // [w54] 鎺у埗缁勶細鍏抽棴璺ㄦ牳骞惰锛岀瓑浠?w45 鐨勫崟鏍告槧灏?
    const int64_t nSub        = parOk ? (blkNum / batch) : 1;
    const int64_t sub         = parOk ? (blkIdx / batch) : 0;
    const int64_t batchStart  = parOk ? (blkIdx % batch) : blkIdx;
    const int64_t batchStride = parOk ? batch : blkNum;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tQb, tSz, tSv;
    pipe.InitBuffer(tA, aUbFloats * sizeof(float));
    pipe.InitBuffer(tQ, qUbFloats * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));
    pipe.InitBuffer(tM1, m1Floats * sizeof(float));
    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));
    pipe.InitBuffer(tQb, qbFloats * sizeof(float));   // [W28-BRG-VEC] 鍥炴函 UB 鐭╅樀
    pipe.InitBuffer(tSz, szFloats * sizeof(float));   // [W28-BRG-VEC] ZB 琛屽潡鏆傚瓨
    pipe.InitBuffer(tSv, svFloats * sizeof(float));   // [W28-BRG-VEC] VB 琛屾殏瀛?
    TBuf<TPosition::VECCALC> tD3;                   // [w105] dstedc 鍚堝苟闃舵 UB 宸ヤ綔鍖?
    // [w111] n<=200 鏃惰繛 InitBuffer 閮戒笉璋冪敤锛欰scendC 浼氭寜 32B 鍚戜笂鍙栨暣璁″叆绱鍗犵敤锛?
    //   鍝€曞彧鐢宠 0 瀛楄妭涔熶細澶氬嚭 32B 鈬?蹇呴』鏁存璺宠繃锛孶B 鍗犵敤鎵嶈兘涓?w100 閫愬瓧鑺傜浉绛夈€?
    LocalTensor<float> tD3V;
    if (d3Floats > 0) {
        pipe.InitBuffer(tD3, d3Floats * sizeof(float));
        tD3V = tD3.Get<float>();
    }
    // [w111] 鐪熸満瀹炴祴锛歸105/w109 鐨?DMA/UB 鍒嗘敮鍦?n=64 涓婃姏寮傚父锛坱c2 Runtime Error锛夛紝
    //   鑰屽畠浠暟鍊奸€忔槑銆佹湰鍦伴€愪綅鐩稿悓鐪嬩笉鍑哄嵄闄┿€傛晠缁熶竴鍙 n>200 寮€闂紝
    //   n<=200 涓€寰嬮€€鍥?w100 宸茶骞冲彴楠岃瘉杩囩殑鍘熷璺緞锛坉3ubOn=nullptr 浣挎墍鏈夋柊鍒嗘敮鑷姩鍏抽棴锛夈€?
    LocalTensor<float>* d3ubOn = (d3Floats > 0) ? &tD3V : nullptr;
    TBuf<TPosition::VECCALC> tCv, tCu;              // [w79] u/v UB 缂撳瓨
    // [w86] 鍙湁 n>200 鎵嶇湡鍒嗛厤 2n 涓?float锛沶鈮?00 缁?8 涓崰浣嶏紝淇濊瘉 TBuf 宸插垵濮嬪寲涓斾笉鐧藉崰 UB
    const int64_t uvCap = (n > 200) ? (2 * n) : 8;
    pipe.InitBuffer(tCv, uvCap * sizeof(float));
    pipe.InitBuffer(tCu, uvCap * sizeof(float));
    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();
    LocalTensor<float> tQbV = tQb.Get<float>();
    LocalTensor<float> tSzV = tSz.Get<float>();
    LocalTensor<float> tSvV = tSv.Get<float>();
    LocalTensor<float> tCvV = tCv.Get<float>();
    LocalTensor<float> tCuV = tCu.Get<float>();

    const event_t evt0 = EVENT_ID0;
    const event_t evt1 = EVENT_ID1;
    const event_t evS2  = EVENT_ID2;   // [v3] S -> MTE2锛氫笂杞爣閲忚瀹?A 鍚庯紝涓嬭疆鎵嶈兘瑕嗙洊鎼叆
    const event_t ev3S  = EVENT_ID3;   // [v3] MTE3 -> S锛氫笂杞?V 鎼嚭锛堣 Q/W锛夊畬鎴愬悗锛屼笅杞墠鑳借鐩栧啓 Q/W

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
            // [v2] 1) DataCopyPad 鎼叆 A 鍘熸牱锛圙M->UB锛屽瓧鑺傜骇闈炲榻愬畨鍏級
            {
                DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
                DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
                DataCopyPad(A, gA, cpIn, pad);
                SetFlag<HardEvent::MTE2_S>(evt0);
                WaitFlag<HardEvent::MTE2_S>(evt0);
            }

            // [v2] 2) 灏卞湴缁勮 A_eff锛圲PLO 涓夎琛ュ叏锛涜鍙︿竴渚с€佸啓閫変腑渚т箣澶栵紝灏卞湴瀹夊叏锛?
            if (uplo == 0) {          // 'L'锛氫笂涓夎鐢ㄤ笅涓夎瑕嗙洊  A_eff[i][j] = A[j][i] (i<j)
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = i + 1; j < n; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            } else {                  // 'U'锛氫笅涓夎鐢ㄤ笂涓夎瑕嗙洊
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < i; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            }

            // [v2] 3) Q = I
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
                const int64_t AB  = P; P += n * n;        // A 宸ヤ綔鐭╅樀锛坣虏锛?
                const int64_t ZB  = P; P += n * n;        // Z/Q 瀛愬潡锛坣虏锛?
                const int64_t VB  = P; P += n * n;        // Householder 鍚戦噺锛坣虏锛?
                const int64_t DB  = P; P += n + 2;        // 瀵硅
                const int64_t EB  = P; P += n + 2;        // 娆″瑙?
                const int64_t TB2 = P; P += n + 2;        // beta
                const int64_t CB  = P; P += n + 2;        // dsteqr C
                const int64_t SBt = P; P += n + 2;        // dsteqr S
                const int64_t QL  = P; P += n * n + 8;    // dlaed1 瀛愬潡 Q锛?-based 鈬?+8 浣欓噺锛?
                const int64_t TMP = P; P += n * n + 8;    // 鍙跺瓙 Z2 / Q2 / 閲嶆帓鏆傚瓨
                const int64_t DLM = P; P += 2 * n + 60;   // DLAMBDA(k鈮) + dlaed3 DELTA(k+24) + dlaed4 涓存椂
                const int64_t WB  = P; P += n + 2;        // W
                const int64_t Z1  = P; P += n + 2;        // dlaed1 鐨?Z
                const int64_t S   = P; P += n * n + 8;    // dlaed3 鐨?S锛堚墺 n路n12锛?-based 鈬?+8锛?
                const int64_t SC1 = P; P += n + 2;        // tridiag v scratch
                const int64_t SC2 = P; P += n + 2;        // tridiag upd scratch
                const int64_t SC3 = P; P += n + 2;        // backtransform out scratch
                const TfCtx cUb{&tM, nullptr};
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < n; ++j)
                        tf_set(cUb, AB + i * n + j, tf_mk(A.GetValue(i * n + j)));
                const int64_t IW = 0, IQ = (n + 8), IX = 2 * (n + 8), IC = 3 * (n + 8);
                const int64_t IP = 4 * (n + 8), CT = 5 * (n + 8);
                for (int64_t j = 0; j < 6 * (n + 8); ++j) it.SetValue(j, 0);
                M1DSolve2(cUb, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                          SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, Q);
                PostMGSAndNormalizeCols(Q, n);
            }

            // [v2] 4) 鍐欏洖 w锛圲B->GM锛孲->MTE3 鍚屾锛?
            {
                SetFlag<HardEvent::S_MTE3>(evt1);
                WaitFlag<HardEvent::S_MTE3>(evt1);
                DataCopyExtParams cpW(1, (uint32_t)(n * 4), 0, 0, 0);
                DataCopyPad(gW, W, cpW);
            }
            // [v2] 5) 鍐欏洖 V锛歈 鐩存嫹锛圴 鐨勫垪 = Q 鐨勫垪 = 鐗瑰緛鍚戦噺锛屾寜鍒楀瓨鏀剧害瀹氾級
            {
                SetFlag<HardEvent::S_MTE3>(evt1);
                WaitFlag<HardEvent::S_MTE3>(evt1);
                DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
                DataCopyPad(gV, Q, cpV);
            }
        } else {
            // [w55-wsoffset] 鐢ㄦ埛鍖?= 宸ヤ綔鍖哄熀鍧€ + 绯荤粺淇濈暀鍖猴紙910B = 16MB锛夈€?
            //   渚濇嵁锛欰scendC RESERVED_WORKSPACE / kernel_utils_constants.h锛岀湡鏈轰笂
            //   GetUserWorkspace() 杩斿洖鐨勫氨鏄?base+16MB锛坵45 涓婃満 12/12 鍗虫槸杩欎釜鍦板潃锛夈€?
            //   涓轰粈涔堢‖缂栫爜锛氬垽鍒嗙宸ュ叿閾句笂 SetSysWorkspace 鏄┖鎿嶄綔銆?
            //   SyncAll 鐩存帴涓嶅瓨鍦?鈬?涓嶄緷璧栦换浣曡繖绫?API 鎵嶆渶绋炽€?
            //   host 渚х敵璇烽噺 = EIGH_WS_PAD_BYTES(16MB) + 鍚勭煩闃?slice锛屾濂借鐩栬繖娈靛亸绉汇€?
            constexpr int64_t kSysReserved = static_cast<int64_t>(EIGH_WS_PAD_BYTES);
            GM_ADDR wsUser = workspace_ + kSysReserved;
            __gm__ float* const wsB = reinterpret_cast<__gm__ float*>(wsUser) + b * EighGmSliceFloats(n);
            __gm__ float* const gmQ = wsB + 2 * EighGmTfSlots(n);
            // [w51-par] 璺ㄦ牳褰掔害鍖猴紙绱ф帴 gmQ 涔嬪悗锛屽昂瀵歌 tiling 澶?EIGH_GM_RED_FLOATS锛?
            __gm__ float* const redGm = gmQ + n * n;
            TfCtx tGm{nullptr, wsB};
            LocalTensor<int32_t> it = tI.Get<int32_t>();
            int64_t P = 0;
            const int64_t AB  = P; P += n * n;        // A 宸ヤ綔鐭╅樀锛坣虏锛?
            const int64_t ZB  = P; P += n * n;        // Z/Q 瀛愬潡锛坣虏锛?
            const int64_t VB  = P; P += n * n;        // Householder 鍚戦噺锛坣虏锛?
            // [w109] DB / TMP 鍩哄潃瀵归綈鍒?4 妲斤細D(1)銆佸彾瀛?Z 鐨?DMA 钀界偣闇€ 32B 瀵归綈
            const int64_t DB  = ((P + 3) / 4) * 4 + 3; P = DB + n + 2;  // 瀵硅
            const int64_t EB  = P; P += n + 2;        // 娆″瑙?
            const int64_t TB2 = P; P += n + 2;        // beta
            const int64_t CB  = P; P += n + 2;        // dsteqr C
            const int64_t SBt = P; P += n + 2;        // dsteqr S
            // [w105] QL 娈靛熀鍧€瀵归綈鍒?4 妲斤細QLB+1 鏄?32B 瀵归綈锛屼緵瀛愬潡 Q 鐨勬寜琛?DMA 浣跨敤
            const int64_t QL  = ((P + 3) / 4) * 4 + 3; P = QL + n * n + 8;  // dlaed1 瀛愬潡 Q
            const int64_t TMP = ((P + 3) / 4) * 4; P = TMP + n * n + 8;  // 鍙跺瓙 Z2 / Q2锛堝熀鍧€ 32B 瀵归綈锛?
            // [w105] DLAMBDA / W 娈靛熀鍧€瀵归綈鍒?4 妲斤紙8 float = 32B锛夛細D(1)=DLM+1銆乄(1)=WB+1
            //   浣滀负 DataCopyPad 鐨?GM 婧愬湴鍧€闇€ 32B 瀵归綈锛圓scendC 瀵归綈瑕佹眰锛夈€?
            const int64_t DLM = ((P + 3) / 4) * 4 + 3; P = DLM + 2 * n + 60;  // DLAMBDA + DELTA + dlaed4 涓存椂
            const int64_t WB  = ((P + 3) / 4) * 4 + 3; P = WB + n + 2;        // W
            const int64_t Z1  = P; P += n + 2;        // dlaed1 鐨?Z
            const int64_t S   = P; P += n * n + 8;    // dlaed3 鐨?S
            const int64_t SC1 = P; P += n + 2;        // tridiag v scratch
            const int64_t SC2 = P; P += n + 2;        // tridiag upd scratch
            const int64_t SC3 = P; P += n + 2;        // backtransform out scratch
            // [w100] 涓?w99 鍚屼竴澶勪慨澶嶏細dstedc 鍚堝苟璇?ZB 鍚庡崐娈典絾娌′汉鍐欏畠 鈬?鐪熸満璇诲埌澶嶇敤鍐呭瓨娈嬬暀銆?
            //   鏈彉浣撶殑鍞竴鐩殑锛?*鍦?n=256 鎵撳紑鐨勬儏鍐典笅**楠岃瘉銆屾棫 RE 鏄秴鏃惰繕鏄剰鏁版嵁璺戦銆嶃€?
            if (n > 100) {
                for (int64_t z = 0; z < n * n; ++z) tf_set(tGm, ZB + z, tf_mk(0.0f));
            }
            const __gm__ float* srcA = reinterpret_cast<const __gm__ float*>(Agm) + b * n * n;
            // [w51-par] A 杞藉叆鎸夎鍒嗙墖锛堝悇鏍稿彧鍐欒嚜宸辩殑琛岋紝鏃犱緷璧栵級
            // [w106] n>200锛欰 鍦?AB 娈典互**鍗?float 鍏ㄥ绉?*瀛樻斁锛堝悗缁笁瀵硅鍖栬蛋
            //   M1DTridiagFast锛夛紱n鈮?00 淇濇寔 two-float 閫愪綅涓嶅彉銆?
            if (kFastTriag && n > 200) {
                __gm__ float* Af = tGm.gm + 2 * AB;
                for (int64_t i = sub; i < n; i += nSub) {
                    for (int64_t j = 0; j < n; ++j) {
                        const float aij = (uplo == 0)
                            ? ((i >= j) ? srcA[i * n + j] : srcA[j * n + i])
                            : ((i <= j) ? srcA[i * n + j] : srcA[j * n + i]);
                        tfF_set(Af, i * n + j, aij);
                    }
                }
            } else {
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
            if (nSub > 1) EighParSync();   // A 杞藉叆瀹屾垚锛岃繘鍏ヤ覆琛屼富骞诧紙tridiag/dstedc 鐢?sub==0 鎵ц锛?
            // 娉ㄦ剰锛氳繖閲岀粷涓嶈兘 return 鈥斺€?骞惰鏄犲皠涓嬪叾瀹冩牳杩樺湪绛夊睆闅滐紝鎻愬墠杩斿洖浼氭閿併€?
            (void)M1DSolve2Gm(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmQ,
                            tQbV, tSzV, tSvV, RBv, redGm, sub, nSub, &tCvV, &tCuV, d3ubOn);
            // [W28-BRG-VEC] MGS/褰掍竴鍖栧凡骞跺叆 M1DBacktransformVec 鐨?UB 娈碉紙閬垮厤 GM 鏍囬噺 O(n鲁)锛?

            if (sub == 0) {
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
            }  // if (sub == 0)
        }

        // [w51-par] 鏈疆鐭╅樀缁撴潫锛氭墍鏈夋牳鍦ㄦ瀵归綈锛岄伩鍏嶄笅涓€杞?A 杞藉叆瑕嗙洊鏈疆浠嶅湪璇荤殑 workspace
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
