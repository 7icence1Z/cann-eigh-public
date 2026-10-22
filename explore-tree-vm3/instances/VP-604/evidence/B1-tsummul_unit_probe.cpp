// 单元级探针：确认 tsum_mul 在 -O0 f32 下确实产生非零低字（与 kernel 同实现）
#include <cstdio>
__attribute__((always_inline)) static inline void tsum_add(float &sum, float &comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}
__attribute__((always_inline)) static inline void tsum_mul(float &sum, float &comp, float a, float b) {
    const float p = a * b;
    constexpr float SPLIT = 4097.0f;
    const float ca = SPLIT * a;
    const float ah = ca - (ca - a);
    const float al = a - ah;
    const float cb = SPLIT * b;
    const float bh = cb - (cb - b);
    const float bl = b - bh;
    const float e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    tsum_add(sum, comp, p);
    comp += e;
}
int main() {
    // 场景1：单次乘减（R[i][jj]*xj 典型量级）
    {
        float hi = 100.0f, lo = 0.0f;
        tsum_mul(hi, lo, -123.4567f, 0.012345678f);
        std::printf("[1] single  hi=%a lo=%a  |lo|=%g rel=%g\n", hi, lo, (double)lo, (double)(lo / hi));
    }
    // 场景2：64 项累加（回代一列的长度）
    {
        float hi = 1.0f, lo = 0.0f;
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float r = 0.5f + 0.01f * (float)i;
            const float x = 0.037f;
            tsum_mul(hi, lo, -r, x);
            acc += -r * x;                 // 无补偿对照
        }
        std::printf("[2] 64-term hi=%a lo=%a  hi+lo=%.9g  plain=%.9g  lo/hi=%g\n",
                    hi, lo, (double)(hi + lo), (double)acc, (double)(lo / hi));
    }
    return 0;
}
