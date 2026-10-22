// patch-n64-degeneracy.cpp —— VP-607 J2 最小切换草案（≤80 行，仅草案，未接入提交件）
// 目标：检测近简并对（|λ_{j+1}-λ_j| < 1e-4·max|λ|）后，对子块做「与 dstedc 合并阶段一致的符号/列排序」。
// 接入点：linalg_eigh.cpp::Process() 的 n<=200 分支，M1DSolve2 之后、PostMGSAndNormalizeCols[Gm] 之前。
// 实测结论：两种策略都使 er 变差（docs/W24-VP607-n64.md §3）——P1 er 0.0753→0.5252 (+598%)，flip 4→374；
//   P2 簇内 pivoted-QR er 0.0753→0.0940 (+24.8%)，flip 4→21。保留原因：J2 要求给出算法与草案，
//   且本文件是证伪本假设的实验件。
// 前提：n=64 线上**已经**走 dstedc（M1DSolve2 → dlaed0/1/2/3），缺口不在路径选择，而在 float32
//   输入把 gap=1e-7（< ulp(10)=9.5e-7）抹平 —— 任何符号/列排序都改不了这一点。

namespace v607 {

// 检测近简并簇：lam 需升序（dstedc 输出已升序）；lo/hi 为闭区间端点
__aicore__ inline int64_t DetectNearDegenerate(const float* lam, int64_t n, float gapfac,
                                               int64_t* lo, int64_t* hi, int64_t maxCl) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float a = lam[i] < 0 ? -lam[i] : lam[i];
        if (a > amax) amax = a;
    }
    const float thr = gapfac * amax;
    int64_t k = 0, j = 0;
    while (j + 1 < n) {
        if (lam[j + 1] - lam[j] < thr) {
            int64_t e = j;
            while (e + 1 < n && lam[e + 1] - lam[e] < thr) ++e;
            if (k < maxCl) { lo[k] = j; hi[k] = e; ++k; }
            j = e + 1;
        } else {
            ++j;
        }
    }
    return k;
}

// P1：canonical sign —— 每列令 |Q| 最大分量为正（“翻号捷径”）
__aicore__ inline void CanonicalSignCols(LocalTensor<float>& Q, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        int64_t ip = 0; float am = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float a = Q.GetValue(i * n + j);
            const float aa = a < 0 ? -a : a;
            if (aa > am) { am = aa; ip = i; }
        }
        if (Q.GetValue(ip * n + j) < 0.0f)
            for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + j, -Q.GetValue(i * n + j));
    }
}

// P2：簇内确定性正交规范化 —— 列范数降序选主元后 MGS，令 R 对角为正（子空间不变，只用 A）
__aicore__ inline void CanonicalizeCluster(LocalTensor<float>& Q, int64_t n, int64_t lo, int64_t hi) {
    const int64_t m = hi - lo + 1;
    int64_t ord[16]; float nrm[16];
    for (int64_t c = 0; c < m; ++c) {
        float s = 0.0f;
        for (int64_t i = 0; i < n; ++i) { const float v = Q.GetValue(i * n + lo + c); s += v * v; }
        ord[c] = c; nrm[c] = s;
    }
    for (int64_t a = 0; a < m; ++a)
        for (int64_t b = a + 1; b < m; ++b)
            if (nrm[ord[b]] > nrm[ord[a]]) { const int64_t t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
    for (int64_t a = 0; a < m; ++a) {
        const int64_t src = lo + ord[a];
        float s = 0.0f;
        for (int64_t i = 0; i < n; ++i) { const float v = Q.GetValue(i * n + src); s += v * v; }
        const float inv = (s > 0.0f) ? 1.0f / SqrtScalar(s) : 1.0f;
        for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + lo + a, Q.GetValue(i * n + src) * inv);
        for (int64_t b = a + 1; b < m; ++b) {
            float d = 0.0f;
            for (int64_t i = 0; i < n; ++i)
                d += Q.GetValue(i * n + lo + a) * Q.GetValue(i * n + lo + b);
            for (int64_t i = 0; i < n; ++i)
                Q.SetValue(i * n + lo + b, Q.GetValue(i * n + lo + b) - d * Q.GetValue(i * n + lo + a));
        }
    }
}

// 接入：float lam[200]; for(j) lam[j]=W.GetValue(j); int64_t lo[8],hi[8];
//   int64_t k=DetectNearDegenerate(lam,n,1e-4f,lo,hi,8); for(t<k) CanonicalizeCluster(Q,n,lo[t],hi[t]);

}  // namespace v607
