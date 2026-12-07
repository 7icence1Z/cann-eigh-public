// acl/acl.h —— 桩：只提供 main.cpp 用到的 ACL 运行时符号，仅供 -fsyntax-only 自检
#ifndef STUB_ACL_ACL_H
#define STUB_ACL_ACL_H

#include <cstddef>
#include <cstdint>

typedef int aclError;
typedef void *aclrtStream;

#define ACL_SUCCESS 0
#define ACL_MEM_MALLOC_HUGE_FIRST 0
#define ACL_MEMCPY_HOST_TO_DEVICE 1
#define ACL_MEMCPY_DEVICE_TO_HOST 2
#define ACL_MEMCPY_HOST_TO_HOST 3

inline aclError aclInit(const char *) { return ACL_SUCCESS; }
inline aclError aclFinalize() { return ACL_SUCCESS; }
inline aclError aclrtSetDevice(int32_t) { return ACL_SUCCESS; }
inline aclError aclrtResetDevice(int32_t) { return ACL_SUCCESS; }
inline aclError aclrtCreateStream(aclrtStream *s) { *s = nullptr; return ACL_SUCCESS; }
inline aclError aclrtDestroyStream(aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtMalloc(void **p, size_t sz, int) { *p = nullptr; (void)sz; return ACL_SUCCESS; }
inline aclError aclrtFree(void *) { return ACL_SUCCESS; }
inline aclError aclrtMemcpy(void *, size_t, const void *, size_t, int) { return ACL_SUCCESS; }

#endif  // STUB_ACL_ACL_H
