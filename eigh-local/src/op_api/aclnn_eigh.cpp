// aclnn_eigh.cpp —— aclnn 两段式接口封装骨架
#include "aclnn_eigh.h"
// 以下两个头来自 op-api devkit（不在 CPU 域调试布局中）；仅在具备该 devkit 时编译。
#if defined(EIGH_HAVE_OP_API_DEVKIT)
#include "aclnn_kernels/contiguous.h"
#include "opdev/op_log.h"
#endif

aclnnStatus aclnnEighGetWorkspaceSize(const aclTensor* self, int64_t uplo,
                                      const aclTensor* eigenvalues,
                                      const aclTensor* eigenvectors,
                                      uint64_t* workspaceSize,
                                      aclOpExecutor** executor) {
    // TODO: 参数校验（uplo ∈ {0,1}；shape [*, n, n] → eigenvalues [*, n]；
    //       输出与输入 dtype float32；n ∈ [1,512]；batch ∈ [1,64]）
    // TODO: self = l0op::Contiguous(self, executor);
    // TODO: executor = l0op::Eigh(self, uplo, eigenvalues, eigenvectors, executor);
    (void)self; (void)uplo; (void)eigenvalues; (void)eigenvectors;
    *workspaceSize = 0;
    *executor = nullptr;
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnEigh(void* workspace, uint64_t workspaceSize,
                      aclOpExecutor* executor, aclrtStream stream) {
    (void)workspace; (void)workspaceSize;
    // TODO: return l0op::RunOpApi(executor, stream);
    return ACLNN_SUCCESS;
}
