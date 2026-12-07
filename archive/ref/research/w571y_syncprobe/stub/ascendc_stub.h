/**
 * ascendc_stub.h —— 本地语法自检用的 AscendC 假头（不是 CANN，也不能替代 CANN）
 *
 * 目的：在没有 NPU、没有 CANN、没有 WSL/Docker 的机器上，用 g++ 把 probe_sync.cpp
 *       过一遍语法/类型/命名检查，把「拼错 API 名、参数顺序反了、event id 用了变量」
 *       这类低级错误在本地消掉，省一次租机往返。
 *
 * 它**不**校验：真机 API 语义、模板重载是否与目标 CANN 版本一致、编译期约束。
 * 因此通过本文件只说明「可编译性 = 桩编译通过（非 CANN 语义）」，不说明「能编过 aarch64-cce」。
 *
 * 用法：
 *   g++ -std=c++17 -Istub -fsyntax-only probe_sync.cpp
 *   g++ -std=c++17 -Istub -fsyntax-only main.cpp
 */

#ifndef ASCENDC_STUB_H
#define ASCENDC_STUB_H

#include <cstdint>

#define __aicore__
#define __global__
#define __gm__

typedef uint8_t *GM_ADDR;

namespace AscendC {

enum class TPosition { VECCALC = 0, VECIN = 1, VECOUT = 2, A1 = 3, A2 = 4 };

enum pipe_t { PIPE_S = 0, PIPE_V = 1, PIPE_M = 2, PIPE_MTE1 = 3, PIPE_MTE2 = 4, PIPE_MTE3 = 5, PIPE_ALL = 6 };

enum class HardEvent { V_S = 0, S_V = 1, MTE2_V = 2, V_MTE3 = 3 };

typedef int32_t event_t;
static const event_t EVENT_ID0 = 0;
static const event_t EVENT_ID1 = 1;
static const event_t EVENT_ID2 = 2;
static const event_t EVENT_ID3 = 3;

class BinaryRepeatParams {
public:
    BinaryRepeatParams(uint8_t dBlk, uint8_t s0Blk, uint8_t s1Blk,
                       uint8_t dRep, uint8_t s0Rep, uint8_t s1Rep)
        : dstBlkStride(dBlk), src0BlkStride(s0Blk), src1BlkStride(s1Blk),
          dstRepStride(dRep), src0RepStride(s0Rep), src1RepStride(s1Rep) {}
    uint8_t dstBlkStride;
    uint8_t src0BlkStride;
    uint8_t src1BlkStride;
    uint8_t dstRepStride;
    uint8_t src0RepStride;
    uint8_t src1RepStride;
};

template <typename T>
class LocalTensor {
public:
    LocalTensor() : off_(0) {}
    explicit LocalTensor(int32_t off) : off_(off) {}
    LocalTensor operator[](int32_t off) const { return LocalTensor(off_ + off); }
    T GetValue(int32_t idx) const { return static_cast<T>(off_ + idx); }
    void SetValue(int32_t idx, T v) const { (void)idx; (void)v; }
    int32_t off_;
};

template <typename T>
class GlobalTensor {
public:
    void SetGlobalBuffer(__gm__ T *buf, uint32_t len) { (void)buf; (void)len; }
    T GetValue(int32_t idx) const { return static_cast<T>(idx); }
    void SetValue(int32_t idx, T v) const { (void)idx; (void)v; }
};

template <TPosition pos>
class TBuf {
public:
    template <typename T>
    LocalTensor<T> Get() const { return LocalTensor<T>(); }
};

class TPipe {
public:
    template <TPosition pos>
    void InitBuffer(TBuf<pos> &buf, int32_t bytes) { (void)buf; (void)bytes; }
};

template <HardEvent E>
__aicore__ inline void SetFlag(event_t ev) { (void)ev; }

template <HardEvent E>
__aicore__ inline void WaitFlag(event_t ev) { (void)ev; }

template <pipe_t P>
__aicore__ inline void PipeBarrier() {}

template <typename T>
__aicore__ inline void Duplicate(const LocalTensor<T> &dst, T scalar, int32_t count)
{
    (void)dst; (void)scalar; (void)count;
}

template <typename T>
__aicore__ inline void Add(const LocalTensor<T> &dst, const LocalTensor<T> &s0, const LocalTensor<T> &s1,
                           uint64_t mask, uint8_t repeatTimes, const BinaryRepeatParams &rp)
{
    (void)dst; (void)s0; (void)s1; (void)mask; (void)repeatTimes; (void)rp;
}

template <typename T>
__aicore__ inline void DataCopy(const GlobalTensor<T> &dst, const LocalTensor<T> &src, int32_t count)
{
    (void)dst; (void)src; (void)count;
}

__aicore__ inline int32_t GetBlockIdx() { return 0; }

}  // namespace AscendC

#endif  // ASCENDC_STUB_H
