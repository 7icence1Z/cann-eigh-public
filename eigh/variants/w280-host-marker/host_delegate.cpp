#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_linalg_eigh.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

extern "C" aclnnStatus aclnnLinalgEighDeviceMarkerGetWorkspaceSize(const aclTensor*, char*, const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);
extern "C" aclnnStatus aclnnLinalgEighDeviceMarker(void*, uint64_t, aclOpExecutor*, aclrtStream);
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double,std::milli>(b-a).count(); }
using Syevd = void (*)(const char*,const char*,const int*,double*,const int*,double*,double*,const int*,int*,const int*,int*);
Syevd solver() {
    static Syevd fn = []() {
        const char* path = std::getenv("EIGH_HOST_LAPACK");
        if (!path) throw std::runtime_error("EIGH_HOST_LAPACK is required");
        void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(dlerror());
        auto result = reinterpret_cast<Syevd>(dlsym(handle,"dsyevd_"));
        if (!result) throw std::runtime_error("LP64 dsyevd_ was not found");
        return result;
    }();
    return fn;
}
struct Tensor {
    std::vector<int64_t> shape;
    void* address = nullptr;
};
Tensor describe(const aclTensor* t) {
    if (!t) throw std::runtime_error("null tensor");
    int64_t *dims = nullptr, *strides = nullptr, offset = 0;
    uint64_t rank = 0, strideRank = 0;
    aclDataType type;
    if (aclGetDataType(t,&type) || type != ACL_FLOAT || aclGetViewOffset(t,&offset) || offset != 0)
        throw std::runtime_error("diagnostic supports contiguous float32 tensors with offset zero");
    if (aclGetViewShape(t,&dims,&rank)) throw std::runtime_error("view shape query failed");
    std::unique_ptr<int64_t[]> dimsOwner(dims);
    if (aclGetViewStrides(t,&strides,&strideRank)) throw std::runtime_error("stride query failed");
    std::unique_ptr<int64_t[]> stridesOwner(strides);
    if (rank != strideRank || rank < 1 || rank > 8) throw std::runtime_error("invalid rank");
    int64_t expected = 1;
    for (int64_t i = static_cast<int64_t>(rank)-1; i >= 0; --i) {
        if (dims[i] <= 0 || strides[i] != expected || dims[i] > 512)
            throw std::runtime_error("unsupported shape or stride");
        expected *= dims[i];
        if (expected > 64LL*512*512) throw std::runtime_error("tensor is too large");
    }
    Tensor result;
    result.shape.assign(dims,dims+rank);
    if (aclGetRawTensorAddr(t,&result.address) || !result.address) throw std::runtime_error("raw address query failed");
    return result;
}
struct Context {
    Tensor a,w,v;
    int n, batch;
    bool upper;
    std::mutex lock;
    std::vector<float> input, values, vectors;
};
std::mutex contextsLock;
// shortcut: descriptors live until benchmark process exit; add executor destruction hooks before service use.
std::unordered_map<aclOpExecutor*,std::shared_ptr<Context>> contexts;
void check(aclError status) { if (status != ACL_SUCCESS) throw std::runtime_error("ACL copy or synchronization failed"); }
void solve(Context& c) {
    auto lapack = solver();
    const int n=c.n, nn=n*n;
    const char job='V', lower='L';
    std::vector<double> a(nn), w(n);
    double query=0;
    int iquery=0, negative=-1, info=0;
    lapack(&job,&lower,&n,a.data(),&n,w.data(),&query,&negative,&iquery,&negative,&info);
    if (info) throw std::runtime_error("dsyevd workspace query failed");
    int lwork=static_cast<int>(query), liwork=iquery;
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);
    for (int b=0; b<c.batch; ++b) {
        const float* src=c.input.data()+b*nn;
        for (int j=0;j<n;++j) for(int i=0;i<n;++i)
            a[j*n+i]=c.upper ? (i<=j?src[i*n+j]:src[j*n+i]) : (i>=j?src[i*n+j]:src[j*n+i]);
        lapack(&job,&lower,&n,a.data(),&n,w.data(),work.data(),&lwork,iwork.data(),&liwork,&info);
        if(info) throw std::runtime_error("dsyevd did not converge");
        for(int j=0;j<n;++j) {
            c.values[b*n+j]=static_cast<float>(w[j]);
            for(int i=0;i<n;++i) c.vectors[b*nn+i*n+j]=static_cast<float>(a[j*n+i]);
        }
    }
}
}
extern "C" __attribute__((visibility("default"))) aclnnStatus eighHostSolveCpu(
    const float* input, int n, int batch, int upper, float* values, float* vectors) {
    try {
        if(!input || !values || !vectors || n<1 || n>512 || batch<1 || batch>64)
            throw std::runtime_error("invalid CPU benchmark arguments");
        Context c;c.n=n;c.batch=batch;c.upper=upper!=0;
        c.input.assign(input,input+static_cast<size_t>(batch)*n*n);
        c.values.resize(batch*n);c.vectors.resize(c.input.size());solve(c);
        std::copy(c.values.begin(),c.values.end(),values);
        std::copy(c.vectors.begin(),c.vectors.end(),vectors);
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"[HOST_FAIL] CPU benchmark: %s\n",e.what());return ACL_ERROR_INVALID_PARAM;}
}
extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnLinalgEighGetWorkspaceSize(
    const aclTensor* a, char* uplo, const aclTensor* w, const aclTensor* v,
    uint64_t* workspaceSize, aclOpExecutor** executor) {
    auto start=Clock::now();
    try {
        if(!workspaceSize || !executor || (uplo && uplo[0]!='L' && uplo[0]!='U'))
            throw std::runtime_error("invalid arguments");
        auto c=std::make_shared<Context>();c->a=describe(a);c->w=describe(w);c->v=describe(v);
        auto shape=c->a.shape;
        if(shape.size()<2 || shape[shape.size()-2]!=shape.back() || c->v.shape!=shape)
            throw std::runtime_error("matrix/output shape mismatch");
        c->n=static_cast<int>(shape.back());c->batch=1;
        for(size_t i=0;i+2<shape.size();++i)c->batch*=static_cast<int>(shape[i]);
        if(c->batch>64)throw std::runtime_error("batch exceeds diagnostic bound");
        shape.pop_back();if(c->w.shape!=shape)throw std::runtime_error("eigenvalue shape mismatch");
        c->upper=uplo && uplo[0]=='U';c->input.resize(c->batch*c->n*c->n);
        c->values.resize(c->batch*c->n);c->vectors.resize(c->input.size());solver();
        auto status=aclnnLinalgEighDeviceMarkerGetWorkspaceSize(a,uplo,w,v,workspaceSize,executor);
        if(status)return status;
        {std::lock_guard<std::mutex> guard(contextsLock);contexts[*executor]=c;}
        std::printf("[HOST_PREPARE] ms=%.6f solve_in_execute=1\n",ms(start,Clock::now()));
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"[HOST_FAIL] prepare: %s\n",e.what());return ACL_ERROR_INVALID_PARAM;}
}
extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnLinalgEigh(
    void* workspace,uint64_t workspaceSize,aclOpExecutor* executor,aclrtStream stream) {
    try {
        std::shared_ptr<Context> c;
        {std::lock_guard<std::mutex> guard(contextsLock);auto it=contexts.find(executor);if(it==contexts.end())throw std::runtime_error("unknown executor");c=it->second;}
        std::lock_guard<std::mutex> guard(c->lock);
        const uint64_t offset=32ULL*1024*1024;
        if(!workspace || workspaceSize<offset+sizeof(uint32_t))throw std::runtime_error("marker workspace is too small");
        auto start=Clock::now();
        check(aclrtSynchronizeStream(stream));
        check(aclrtMemcpy(c->input.data(),c->input.size()*4,c->a.address,c->input.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
        auto copied=Clock::now();solve(*c);auto solved=Clock::now();
        check(aclrtMemset(static_cast<char*>(workspace)+offset,4,0,4));
        auto status=aclnnLinalgEighDeviceMarker(workspace,workspaceSize,executor,stream);
        if(status)return status;
        check(aclrtSynchronizeStream(stream));auto marked=Clock::now();
        check(aclrtMemcpy(c->w.address,c->values.size()*4,c->values.data(),c->values.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
        check(aclrtMemcpy(c->v.address,c->vectors.size()*4,c->vectors.data(),c->vectors.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
        auto written=Clock::now();uint32_t visit=0;
        check(aclrtMemcpy(&visit,4,static_cast<char*>(workspace)+offset,4,ACL_MEMCPY_DEVICE_TO_HOST));
        if(visit!=0x2801u)throw std::runtime_error("kernel visit marker was not written");
        std::printf("[HOST_TIMING] d2h_ms=%.6f solve_ms=%.6f marker_call_ms=%.6f h2d_ms=%.6f marker_read_ms=%.6f total_ms=%.6f visit=%u\n",
                    ms(start,copied),ms(copied,solved),ms(solved,marked),ms(marked,written),ms(written,Clock::now()),ms(start,Clock::now()),visit);
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"[HOST_FAIL] execute: %s\n",e.what());return ACL_ERROR_INVALID_PARAM;}
}
