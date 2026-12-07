#ifndef OP_API_INC_ACLNN_EIGH_H_
#define OP_API_INC_ACLNN_EIGH_H_
#include "aclnn/aclnn_base.h"
// 兜底：真实 op-api devkit 会提供 ACLNN_API / aclnnStatus；纯语法检查环境可能缺。
#ifndef ACLNN_API
#define ACLNN_API
#endif
#ifndef ACLNN_SUCCESS
#define ACLNN_SUCCESS 0
#endif
#ifdef __cplusplus
extern "C" {
#endif
// 两段式接口：先取 workspace 大小与 executor，再执行。
// uplo: 0='L'(下三角补全), 1='U'(上三角补全)
ACLNN_API aclnnStatus aclnnEighGetWorkspaceSize(
    const aclTensor* self, int64_t uplo,
    const aclTensor* eigenvalues, const aclTensor* eigenvectors,
    uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnEigh(void* workspace, uint64_t workspaceSize,
                                aclOpExecutor* executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif
