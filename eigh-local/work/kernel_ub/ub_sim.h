// ub_sim.h —— 仅用于本机自证：Ascend C Vector API 子集的**逐元素模拟层**（非交付件）
//
// 目的：在**没有 cmake / 没有 ASC 代码生成**的本机，让 `linalg_eigh_ub.h` **这一份源文件本身**
//       能在 g++ 下编译并真实执行，从而验证算法与"向量技巧编码"（sign-safe 等）是否写对。
//       它不是性能模型，也不声称与 NPU 位对齐；真机语义仍需 910B / ASC 环境复核。
//
// 覆盖的 API（语义按 CANN 9.0.0 头文件对齐，出处见 README §4）：
//   Duplicate / Adds / Muls / Add / Sub / Mul / Div / Max / Min / Abs / Sqrt
//   Cast(float->int32) / DataCopy / Gather(Level-2) / WholeReduceSum(Level-0 mask-count 形式)
//   LocalTensor::{GetValue,SetValue,operator[],ReinterpretCast}
//
// 关键语义选择（与 EIGH_UB_GATHER_OFFSET_BYTES 联动）：
//   Gather 的 srcOffset[] 按**字节**解释（与 CANN impl 中 `offsetAddr = (uint64_t)src + srcBaseAddr`
//   的字节基址一致）；置 EIGH_UB_SIM_GATHER_OFFSET_ELEMS=1 可切到"元素"语义做敏感性对照。
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <cstdio>

#ifndef __aicore__
#define __aicore__
#endif

namespace AscendC {

enum class RoundMode { CAST_NONE = 0, CAST_RINT, CAST_FLOOR, CAST_CEIL, CAST_ROUND, CAST_TRUNC, CAST_ODD };

// ---------------------------------------------------------------- UB 缓冲
// 以字节为单位的连续内存：ReinterpretCast 依赖它（float 区可以按 uint32/int32 再看一遍）
struct SimBuf {
    std::vector<uint8_t> data;
    void ResizeBytes(size_t bytes) { data.assign(bytes, 0); }
};

template <typename T>
class LocalTensor {
public:
    LocalTensor() : buf_(nullptr), off_(0) {}
    LocalTensor(SimBuf* b, size_t byteOff) : buf_(b), off_(byteOff) {}

    __aicore__ inline T GetValue(int64_t i) const {
        T v;
        std::memcpy(&v, buf_->data.data() + off_ + static_cast<size_t>(i) * sizeof(T), sizeof(T));
        return v;
    }
    // 与真机一致：SetValue 是 **const 成员函数**（CANN kernel_tensor.h:149/163）
    __aicore__ inline void SetValue(int64_t i, const T& v) const {
        std::memcpy(buf_->data.data() + off_ + static_cast<size_t>(i) * sizeof(T), &v, sizeof(T));
    }
    __aicore__ inline LocalTensor<T> operator[](int64_t i) const {
        return LocalTensor<T>(buf_, off_ + static_cast<size_t>(i) * sizeof(T));
    }
    template <typename U>
    __aicore__ inline LocalTensor<U> ReinterpretCast() const {
        return LocalTensor<U>(buf_, off_);
    }
    __aicore__ inline size_t ByteOffset() const { return off_; }
    inline T* Raw() const { return reinterpret_cast<T*>(buf_->data.data() + off_); }

private:
    SimBuf* buf_;
    size_t off_;
};

// ---------------------------------------------------------------- elementwise
template <typename T>
__aicore__ inline void Duplicate(const LocalTensor<T>& dst, const T& v, const int32_t count) {
    T* d = dst.Raw();
    for (int32_t i = 0; i < count; ++i) d[i] = v;
}

template <typename T>
__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& k, const int32_t count) {
    T* d = dst.Raw(); const T* s = src.Raw();
    for (int32_t i = 0; i < count; ++i) d[i] = s[i] + k;
}

template <typename T>
__aicore__ inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& k, const int32_t count) {
    T* d = dst.Raw(); const T* s = src.Raw();
    for (int32_t i = 0; i < count; ++i) d[i] = s[i] * k;
}

#define EIGH_SIM_BINOP(NAME, EXPR)                                                                       \
    template <typename T>                                                                                \
    __aicore__ inline void NAME(const LocalTensor<T>& dst, const LocalTensor<T>& a,                      \
                                const LocalTensor<T>& b, const int32_t count) {                          \
        T* d = dst.Raw(); const T* x = a.Raw(); const T* y = b.Raw();                                    \
        for (int32_t i = 0; i < count; ++i) { const T s0 = x[i]; const T s1 = y[i]; d[i] = (EXPR); }     \
    }
EIGH_SIM_BINOP(Add, s0 + s1)
EIGH_SIM_BINOP(Sub, s0 - s1)
EIGH_SIM_BINOP(Mul, s0 * s1)
EIGH_SIM_BINOP(Div, s0 / s1)
EIGH_SIM_BINOP(Max, s0 > s1 ? s0 : s1)
EIGH_SIM_BINOP(Min, s0 < s1 ? s0 : s1)
#undef EIGH_SIM_BINOP

template <typename T>
__aicore__ inline void Abs(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t count) {
    T* d = dst.Raw(); const T* s = src.Raw();
    for (int32_t i = 0; i < count; ++i) d[i] = s[i] < T(0) ? -s[i] : s[i];
}

template <typename T>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t count) {
    T* d = dst.Raw(); const T* s = src.Raw();
    for (int32_t i = 0; i < count; ++i) d[i] = static_cast<T>(std::sqrt(static_cast<double>(s[i])));
}

// ---------------------------------------------------------------- Cast / DataCopy
template <typename T, typename U>
__aicore__ inline void Cast(const LocalTensor<T>& dst, const LocalTensor<U>& src,
                            const RoundMode mode, const int32_t count) {
    T* d = dst.Raw(); const U* s = src.Raw();
    for (int32_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(s[i]);
        double r;
        switch (mode) {
            case RoundMode::CAST_FLOOR: r = std::floor(v); break;
            case RoundMode::CAST_CEIL:  r = std::ceil(v);  break;
            case RoundMode::CAST_TRUNC: r = std::trunc(v); break;
            default:                    r = std::nearbyint(v); break;
        }
        d[i] = static_cast<T>(r);
    }
}

template <typename T>
__aicore__ inline void DataCopy(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t count) {
    std::memmove(dst.Raw(), src.Raw(), static_cast<size_t>(count) * sizeof(T));
}

// ---------------------------------------------------------------- Gather (Level 2)
// 语义：dst[i] = src[( srcBaseAddr + srcOffset[i] ) / sizeof(T)]    —— 字节基址 + 字节偏移
// 若 EIGH_UB_SIM_GATHER_OFFSET_ELEMS=1：dst[i] = src[srcBaseAddr/sizeof(T) + srcOffset[i]]
template <typename T>
__aicore__ inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                              const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr,
                              const uint32_t count) {
    T* d = dst.Raw(); const T* s = src.Raw();
    const uint32_t* off = srcOffset.Raw();
    for (uint32_t i = 0; i < count; ++i) {
#if defined(EIGH_UB_SIM_GATHER_OFFSET_ELEMS) && (EIGH_UB_SIM_GATHER_OFFSET_ELEMS == 1)
        const uint64_t byteAddr = static_cast<uint64_t>(srcBaseAddr) + static_cast<uint64_t>(off[i]) * sizeof(T);
#else
        const uint64_t byteAddr = static_cast<uint64_t>(srcBaseAddr) + static_cast<uint64_t>(off[i]);
#endif
        d[i] = *reinterpret_cast<const T*>(reinterpret_cast<const uint8_t*>(s) + byteAddr);
    }
}

// ---------------------------------------------------------------- WholeReduceSum (Level 0, mask=count 形式)
// 每个 repeat 求 mask 个元素之和，写入 dst[rep*dstRepStride]；
// srcRepStride/srcBlkStride 以 32B block 为单位（此处只用到 srcRepStride=8、srcBlkStride=1）
template <typename T>
__aicore__ inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                      const int32_t mask, const int32_t repeatTime,
                                      const int32_t dstRepStride, const int32_t srcBlkStride,
                                      const int32_t srcRepStride) {
    (void)srcBlkStride;
    T* d = dst.Raw(); const T* s = src.Raw();
    constexpr int32_t kPerBlock = 32 / static_cast<int32_t>(sizeof(T));
    for (int32_t r = 0; r < repeatTime; ++r) {
        const int32_t base = r * srcRepStride * kPerBlock;
        T acc = T(0);
        for (int32_t i = 0; i < mask; ++i) acc += s[base + i];
        d[r * dstRepStride] = acc;
    }
}

}  // namespace AscendC
