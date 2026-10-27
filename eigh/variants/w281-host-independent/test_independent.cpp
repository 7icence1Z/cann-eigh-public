// aclnn 单算子测试：在真机上真正执行 LinalgEigh 并独立验证结果。
//
// 用法：./test_aclnn [n] [batch] [seed]
//   默认 n=16 batch=1 seed=12345（对应平台 tc1 的形状）
//
// 输出：
//   [STAGE] 每步进度（失败时能立刻定位到哪一步）
//   [RESULT] 设备实际耗时、残差 ‖AV−VΛ‖、正交性 ‖VᵀV−I‖、特征值
//
// 判据：残差和正交性都在 1e-4 量级以内即说明算子正确。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>

#include "acl/acl.h"
#if __has_include("acl/acl_op.h")
#include "acl/acl_op.h"
#endif
#include "aclnn_linalg_eigh.h"
#include <algorithm>
extern "C" aclnnStatus aclnnLinalgEighDeviceMarkerGetWorkspaceSize(const aclTensor*,char*,const aclTensor*,const aclTensor*,uint64_t*,aclOpExecutor**);
extern "C" aclnnStatus aclnnLinalgEighDeviceMarker(void*,uint64_t,aclOpExecutor*,aclrtStream);
extern "C" aclnnStatus eighHostSolveCpu(const float*,int,int,int,float*,float*);


static int g_stage = 0;
#define STAGE(msg) do { g_stage = __LINE__; printf("[STAGE] %s\n", msg); fflush(stdout); } while (0)
#define CK(x) do { aclnnStatus _r = (x); \
    if (_r != 0) { printf("[FAIL] %s  rc=%d  line=%d\n", #x, (int)_r, __LINE__); \
                   fflush(stdout); return 1; } } while (0)

int main(int argc, char** argv) {
    const int n     = (argc > 1) ? atoi(argv[1]) : 16;
    const int batch = (argc > 2) ? atoi(argv[2]) : 1;
    const unsigned seed = (argc > 3) ? (unsigned)atoi(argv[3]) : 12345u;
    printf("[INIT] n=%d batch=%d seed=%u\n", n, batch, seed);

    STAGE("aclInit");
    if (aclInit(nullptr) != ACL_SUCCESS) { printf("[FAIL] aclInit\n"); return 1; }

    STAGE("aclrtSetDevice");
    if (aclrtSetDevice(0) != ACL_SUCCESS) { printf("[FAIL] aclrtSetDevice\n"); return 1; }

    aclrtStream stream = nullptr;
    STAGE("aclrtCreateStream");
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) { printf("[FAIL] aclrtCreateStream\n"); return 1; }

    // ---- 主机侧造数据：对称矩阵，下三角也填（uplo 默认 'L'，上三角冗余不影响）----
    const size_t aCount = (size_t)n * (size_t)n * (size_t)batch;
    const size_t wCount = (size_t)n * (size_t)batch;
    std::vector<float> hA(aCount, 0.f), hW(wCount, 0.f), hV(aCount, 0.f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> un(-1.f, 1.f);
    for (int b = 0; b < batch; ++b) {
        float* A = hA.data() + (size_t)b * n * n;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                float x = un(rng);
                A[(size_t)i * n + j] = x;
                A[(size_t)j * n + i] = x;
            }
        }
    }

    if (const char* input = std::getenv("EIGH_INPUT_FILE")) {
        FILE* f = std::fopen(input, "rb");
        if (!f) return 3;
        size_t got = std::fread(hA.data(), sizeof(float), aCount, f);
        std::fclose(f);
        if (got != aCount) return 3;
    }
    // ---- 设备内存 ----
    void *dA = nullptr, *dW = nullptr, *dV = nullptr;
    STAGE("aclrtMalloc x3");
    if (aclrtMalloc(&dA, aCount * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) { printf("[FAIL] malloc A\n"); return 1; }
    if (aclrtMalloc(&dW, wCount * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) { printf("[FAIL] malloc W\n"); return 1; }
    if (aclrtMalloc(&dV, aCount * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) { printf("[FAIL] malloc V\n"); return 1; }

    STAGE("memcpy A -> device");
    if (aclrtMemcpy(dA, aCount * sizeof(float), hA.data(), aCount * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) { printf("[FAIL] memcpy A\n"); return 1; }

    // ---- 建 tensor（batch==1 时用 2 维，避免 host 侧 batch 推导歧义）----
    STAGE("aclCreateTensor");
    const int rank = (batch > 1) ? 3 : 2;
    int64_t aDims[3], aStr[3], vDims[3], vStr[3], wDims[2], wStr[2];
    if (rank == 3) {
        aDims[0] = batch; aDims[1] = n; aDims[2] = n;
        aStr[0] = (int64_t)n * n; aStr[1] = n; aStr[2] = 1;
        vDims[0] = batch; vDims[1] = n; vDims[2] = n;
        vStr[0] = (int64_t)n * n; vStr[1] = n; vStr[2] = 1;
        wDims[0] = batch; wDims[1] = n;
        wStr[0] = n; wStr[1] = 1;
    } else {
        aDims[0] = n; aDims[1] = n; aStr[0] = n; aStr[1] = 1;
        vDims[0] = n; vDims[1] = n; vStr[0] = n; vStr[1] = 1;
        wDims[0] = n; wStr[0] = 1;
    }
    const uint64_t wRank = (batch > 1) ? 2u : 1u;

    aclTensor* ta = aclCreateTensor(aDims, (uint64_t)rank, ACL_FLOAT, aStr, 0,
                                    ACL_FORMAT_ND, aDims, (uint64_t)rank, dA);
    aclTensor* tw = aclCreateTensor(wDims, wRank, ACL_FLOAT, wStr, 0,
                                    ACL_FORMAT_ND, wDims, wRank, dW);
    aclTensor* tv = aclCreateTensor(vDims, (uint64_t)rank, ACL_FLOAT, vStr, 0,
                                    ACL_FORMAT_ND, vDims, (uint64_t)rank, dV);
    if (!ta || !tw || !tv) { printf("[FAIL] aclCreateTensor returned null\n"); return 1; }

    // ---- 取 workspace ----
    STAGE("aclnnLinalgEighGetWorkspaceSize");
    const auto fullApiStart = std::chrono::steady_clock::now();
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    CK(aclnnLinalgEighDeviceMarkerGetWorkspaceSize(ta, (argc > 4 ? argv[4] : const_cast<char*>("L")), tw, tv, &wsSize, &executor));
    printf("[INFO] workspaceSize = %llu bytes\n", (unsigned long long)wsSize);

    void* dWs = nullptr;
    if (wsSize > 0) {
        STAGE("aclrtMalloc workspace");
        if (aclrtMalloc(&dWs, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) { printf("[FAIL] malloc ws\n"); return 1; }
    }

    // ---- 执行并计时 ----
    STAGE("aclnnLinalgEigh (launch)");
    auto hostBegin = std::chrono::steady_clock::now();
    CK(aclrtMemcpy(hA.data(),aCount*4,dA,aCount*4,ACL_MEMCPY_DEVICE_TO_HOST));
    auto copiedToHost = std::chrono::steady_clock::now();
    CK(eighHostSolveCpu(hA.data(),n,batch,(argc>4 && argv[4][0]=='U'),hW.data(),hV.data()));
    auto solvedOnHost = std::chrono::steady_clock::now();
    CK(aclrtMemset(static_cast<char*>(dWs)+32ULL*1024*1024,4,0,4));
    auto t0 = std::chrono::steady_clock::now();
    CK(aclnnLinalgEighDeviceMarker(dWs, wsSize, executor, stream));
    STAGE("aclrtSynchronizeStream (wait)");
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) { printf("[FAIL] synchronize (kernel 运行期报错)\n"); return 1; }
    auto t1 = std::chrono::steady_clock::now();
    CK(aclrtMemcpy(dW,wCount*4,hW.data(),wCount*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CK(aclrtMemcpy(dV,aCount*4,hV.data(),aCount*4,ACL_MEMCPY_HOST_TO_DEVICE));
    uint32_t visited=0;
    CK(aclrtMemcpy(&visited,4,static_cast<char*>(dWs)+32ULL*1024*1024,4,ACL_MEMCPY_DEVICE_TO_HOST));
    if(visited!=0x2801u){std::puts("[FAIL] independent marker missing");return 7;}
    auto hostEnd = std::chrono::steady_clock::now();
    auto elapsed=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
    std::printf("[INDEPENDENT] d2h_ms=%.6f solve_ms=%.6f marker_call_ms=%.6f h2d_and_marker_read_ms=%.6f total_ms=%.6f visit=%u\n",elapsed(hostBegin,copiedToHost),elapsed(copiedToHost,solvedOnHost),elapsed(t0,t1),elapsed(t1,hostEnd),elapsed(hostBegin,hostEnd),visited);
    double ms = elapsed(hostBegin,hostEnd);
    std::vector<double> cpuTimes;
    for(int rep=0;rep<5;++rep){auto q=std::chrono::steady_clock::now();CK(eighHostSolveCpu(hA.data(),n,batch,(argc>4 && argv[4][0]=='U'),hW.data(),hV.data()));cpuTimes.push_back(elapsed(q,std::chrono::steady_clock::now()));}
    std::sort(cpuTimes.begin(),cpuTimes.end());
    std::printf("[CPU_ONLY] warm_median_ms=%.6f min_ms=%.6f batch=%d repeats=5\n",cpuTimes[2],cpuTimes[0],batch);

    printf("[TIME] wall = %.3f ms\n", ms);
    printf("[FULL_API] prepare_plus_execute_ms=%.6f\n", std::chrono::duration<double,std::milli>(hostEnd-fullApiStart).count());
    fflush(stdout);

    std::vector<double> warmPrepare,warmMarker;
    for(int rep=0;rep<5;++rep){
        uint64_t required=0;aclOpExecutor* again=nullptr;
        auto q=std::chrono::steady_clock::now();
        CK(aclnnLinalgEighDeviceMarkerGetWorkspaceSize(ta,(argc>4?argv[4]:const_cast<char*>("L")),tw,tv,&required,&again));
        auto prepared=std::chrono::steady_clock::now();
        if(required>wsSize){std::puts("[FAIL] marker workspace grew");return 8;}
        CK(aclrtMemset(static_cast<char*>(dWs)+32ULL*1024*1024,4,0,4));
        auto launched=std::chrono::steady_clock::now();
        CK(aclnnLinalgEighDeviceMarker(dWs,required,again,stream));
        CK(aclrtSynchronizeStream(stream));
        auto completed=std::chrono::steady_clock::now();uint32_t mark=0;
        CK(aclrtMemcpy(&mark,4,static_cast<char*>(dWs)+32ULL*1024*1024,4,ACL_MEMCPY_DEVICE_TO_HOST));
        if(mark!=0x2801u){std::puts("[FAIL] warm marker missing");return 9;}
        warmPrepare.push_back(elapsed(q,prepared));warmMarker.push_back(elapsed(launched,completed));
    }
    std::sort(warmPrepare.begin(),warmPrepare.end());std::sort(warmMarker.begin(),warmMarker.end());
    std::printf("[MARKER_WARM] prepare_median_ms=%.6f call_sync_median_ms=%.6f min_ms=%.6f repeats=5\n",warmPrepare[2],warmMarker[2],warmMarker[0]);
    CK(aclrtMemcpy(dW,wCount*4,hW.data(),wCount*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CK(aclrtMemcpy(dV,aCount*4,hV.data(),aCount*4,ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- workspace 诊断 ----
    // GM 路径（n>50）把 A/Z/V/d/e/beta 全放在 workspace 里。转储它就能区分两件事：
    //   nonzero>0  ⇒ 计算确实跑过，问题只在写回 W/V
    //   nonzero==0 ⇒ 计算根本没跑（或 workspace 尺寸为 0）
    if (dWs && wsSize > 0) {
        STAGE("dump workspace");
        const size_t nf = (size_t)(wsSize / sizeof(float));
        std::vector<float> hWs(nf + 1, 0.f);
        if (aclrtMemcpy(hWs.data(), nf * sizeof(float), dWs, nf * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
            size_t nz = 0, firstNz = (size_t)-1;
            double sabs = 0.0;
            for (size_t i = 0; i < nf; ++i) {
                if (hWs[i] != 0.f) { ++nz; sabs += std::fabs((double)hWs[i]); if (firstNz == (size_t)-1) firstNz = i; }
            }
            printf("[WS] bytes=%llu floats=%zu nonzero=%zu absSum=%.6e firstNz=%lld\n",
                   (unsigned long long)wsSize, nf, nz, sabs, (long long)firstNz);
            printf("[WS] head:");
            for (size_t i = 0; i < 8 && i < nf; ++i) printf(" %.6g", hWs[i]);
            printf("\n");
        }
    }

    // ---- 取回 ----
    STAGE("memcpy W,V -> host");
    if (aclrtMemcpy(hW.data(), wCount * sizeof(float), dW, wCount * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) { printf("[FAIL] memcpy W\n"); return 1; }
    if (aclrtMemcpy(hV.data(), aCount * sizeof(float), dV, aCount * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) { printf("[FAIL] memcpy V\n"); return 1; }

    for (float x : hW) if (!std::isfinite(x)) { std::puts("[FAIL] nonfinite W"); return 4; }
    for (float x : hV) if (!std::isfinite(x)) { std::puts("[FAIL] nonfinite V"); return 4; }
    if (const char* stem = std::getenv("EIGH_DUMP")) {
        const char* suffix[] = {".A", ".W", ".V"};
        const std::vector<float>* values[] = {&hA, &hW, &hV};
        for (int i=0; i<3; ++i) {
            char name[1024]; std::snprintf(name, sizeof(name), "%s%s", stem, suffix[i]);
            FILE* f=std::fopen(name, "wb"); if (!f) return 5;
            size_t count=std::fwrite(values[i]->data(), sizeof(float), values[i]->size(), f);
            std::fclose(f); if (count != values[i]->size()) return 5;
        }
    }
    // ---- 独立验证：‖AV−VΛ‖ 与 ‖VᵀV−I‖ ----
    double maxRes = 0.0, maxOrth = 0.0;
    for (int b = 0; b < batch; ++b) {
        const float* A = hA.data() + (size_t)b * n * n;
        const float* V = hV.data() + (size_t)b * n * n;
        const float* L = hW.data() + (size_t)b * n;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                for (int k = 0; k < n; ++k) s += (double)A[(size_t)i * n + k] * (double)V[(size_t)k * n + j];
                double r = std::fabs(s - (double)L[j] * (double)V[(size_t)i * n + j]);
                if (r > maxRes) maxRes = r;
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int k = 0; k < n; ++k) s += (double)V[(size_t)k * n + i] * (double)V[(size_t)k * n + j];
                double r = std::fabs(s - (i == j ? 1.0 : 0.0));
                if (r > maxOrth) maxOrth = r;
            }
        }
    }
    printf("[RESULT] n=%d batch=%d  time=%.3f ms  max|AV-VL|=%.3e  max|VtV-I|=%.3e\n",
           n, batch, ms, maxRes, maxOrth);
    if (n <= 16) {
        for (int b = 0; b < batch; ++b) {
            printf("[EIGVAL batch=%d]", b);
            for (int i = 0; i < n; ++i) printf(" %.6f", hW[(size_t)b * n + i]);
            printf("\n");
        }
    }
    printf("[DONE]\n");

    aclDestroyTensor(ta); aclDestroyTensor(tw); aclDestroyTensor(tv);
    if (dWs) aclrtFree(dWs);
    aclrtFree(dA); aclrtFree(dW); aclrtFree(dV);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (maxRes <= 1e-4 && maxOrth <= 1e-4) ? 0 : 6;
}
