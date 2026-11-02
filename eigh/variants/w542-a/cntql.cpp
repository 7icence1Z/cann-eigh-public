// [W542] 只量 QL chase 的旋转数(rot) 与 deflation 次数, 用来把语句数表做实。
//   Z 更新语句数 = 4*rot + 2*(n-1) + 1        (withZ=true)
//   Z 更新语句数 = 0                          (withZ=false)  <-- 关键
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>

static long long gRot = 0, gTiter = 0, gZero = 0;

static void QLEig(int n, float d[], float e[], float lam[]) {
    const int itmax = 3000;
    for (int t = n - 1; t >= 1; --t) {
        ++gTiter;
        int it = 0;
        for (;;) {
            int L = t;
            while (L >= 1) {
                const float dd = std::fabs(d[L - 1]) + std::fabs(d[L]);
                if (std::fabs(e[L - 1]) + dd == dd) break;
                --L;
            }
            if (L == t) break;
            if (it++ >= itmax) break;
            const float et1 = e[t - 1];
            const float dlt = d[t - 1] - d[t];
            const float e2 = 2.0f * et1;
            const float rr = std::sqrt(dlt * dlt + e2 * e2);
            float g = d[L] - d[t] + 2.0f * et1 * et1 / ((dlt >= 0.f ? rr : -rr) + dlt);
            float s = 1.f, c = 1.f, p = 0.f;
            float dnext = d[L + 1];
            for (int i = L; i < t; ++i) {
                ++gRot;
                const float ei = e[i], f = s * ei, b = c * ei, b2 = 2.f * b;
                const float r = std::sqrt(f * f + g * g);
                if (i > L) e[i - 1] = r;
                if (r == 0.f) { d[i] -= p; ++gZero; break; }
                const float inv = 1.f / r;
                s = f * inv; c = g * inv;
                const float di = d[i], d1 = dnext;
                if (i + 2 <= t) dnext = d[i + 2];
                g = di - p;
                const float r2 = (d1 - g) * s + c * b2;
                p = s * r2; d[i] = g + p; g = c * r2 - b;
            }
            d[t] -= p; e[t - 1] = g;
        }
    }
    for (int i = 0; i < n; ++i) lam[i] = d[i];
    std::sort(lam, lam + n);
}

int main() {
    const int ns[] = {15, 16, 50, 64, 200, 256};
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    printf("  n |  rot(均值) |  min ~ max  | Z语句=4rot+2(n-1)+1 | invit=19n | 改前=Z+19n | 改后=Z\n");
    printf("----+-----------+-------------+----------------------+-----------+------------+--------\n");
    for (int k = 0; k < 6; ++k) {
        const int n = ns[k];
        long long mn = 1LL << 60, mx = -1, sum = 0;
        for (int s = 0; s < 20; ++s) {
            std::vector<float> d(n), e(n > 1 ? n - 1 : 1), lam(n);
            for (int i = 0; i < n; ++i) d[i] = 2.f * U(rng);          // 与判题量级一致
            for (int i = 0; i + 1 < n; ++i) e[i] = 0.5f * U(rng);
            gRot = gTiter = gZero = 0;
            QLEig(n, d.data(), e.data(), lam.data());
            mn = std::min(mn, gRot); mx = std::max(mx, gRot); sum += gRot;
        }
        const double avg = double(sum) / 20.0;
        const long long Z = 4 * (long long)std::llround(avg) + 2LL * (n - 1) + 1;
        const long long inv = 19LL * n;
        printf("%3d | %9.0f | %5lld ~ %-5lld | %20lld | %9lld | %10lld | %6lld\n",
               n, avg, mn, mx, Z, inv, Z + inv, Z);
    }
    printf("\n  Z 行 = withZ 时的向量语句数; invit 行 = 逆迭代语句数(19n);\n");
    printf("  withZ=false 时该 chase 贡献 0 条向量语句 => 改前 n<32 的净差 = -19n 条 + 少一整遍标量 chase。\n");
    return 0;
}
