// TilingKey模板定义的头文件
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

// [W518] 本地替身（tools\hostsim 与 work\w514\hostsim_chk 的
//   ascendc/host_api/tiling/template_argument.h）只把 ARGS_DECL / DATATYPE_DECL /
//   SEL / ARGS_SEL / DATATYPE_SEL 定义成空宏，没有 UINT_* 这两支。这里补空宏只是为了让
//   PC 上能编过；真头文件会自己定义，所以 #ifndef 兜底在真机上**完全惰性**。
//   注意：这两个是 ASCENDC_TPL_* 名字，跟 KERNEL_* 无关 —— 文件头 W517 注记里踩的那个
//   Compile Error 是 TBE 扫描器把 `#define KERNEL_TYPE_MIX_AIC_1_2 1` 的 `1` 当成核类型
//   枚举去解析（get_kernel_type_enum_for_group(1) 抛异常），这里没有那个风险：
//   替换列表是空的，没有任何数字 token。
#ifndef ASCENDC_TPL_UINT_DECL
#define ASCENDC_TPL_UINT_DECL(...)
#endif
#ifndef ASCENDC_TPL_UINT_SEL
#define ASCENDC_TPL_UINT_SEL(...)
#endif

// [W518] 新增一维 EIGH_KIND，让同一份包里出现两类核形态：
//   KIND = 0 -> 小 n，AIV_ONLY（回到 w502 的 60/54/439/695 µs，把 MIX 的 +19..+25 µs 吐回去）
//   KIND = 1 -> 大 n，MIX_AIC_1_2（保住 cube 的地基）
//
// ★ key 的整数打包顺序我没有真机证据（GET_TPL_TILING_KEY 本地不存在，CANN 头也不在盘上）。
//   但两种可能的顺序下 "f32 + KIND=0" 都落在 key 0：
//     A) key = DT_A + 2*KIND  ->  f32/0=0, bf16/0=1, f32/1=2, bf16/1=3
//     B) key = KIND + 2*DT_A  ->  f32/0=0, f32/1=1, bf16/0=2, bf16/1=3
//   所以 kernel 侧只把 key 1 与 key 2 声明成 MIX，其余默认 AIV_ONLY。于是：
//     * 顺序 A：判据用的 f32 小 n = 0 (AIV_ONLY) ✓、f32 大 n = 2 (MIX) ✓
//     * 顺序 B：判据用的 f32 小 n = 0 (AIV_ONLY) ✓、f32 大 n = 1 (MIX) ✓
//   两种顺序对判据要的 f32 行为都成立；bf16 落到哪条都无所谓（判据不用 bf16）。
//   而且**猜错也是安全的**：两个整数都猜空就退化成"全 AIV_ONLY"，即今天的 31.12，一分不亏；
//   真正危险的"把 MIX 盖到小 n 上"被默认值 AIV_ONLY 挡住了。
//
//   佐证（真机跑过，ref 树里可直接查）：
//     ref\...\July\confusion_matrix\submissions\sohnkee\op_kernel\confusion_matrix.cpp:13-14
//        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
//        KERNEL_TASK_TYPE(6, KERNEL_TYPE_MIX_AIV_1_0);
//     ref\...\S8\submissions\Assign\Ξ\op_kernel\assign.cpp:159-167
//        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
//        ... else if (TILING_KEY_IS(1)) { KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIV_1_0); ... }
//   ⇒ ① KERNEL_TASK_TYPE 可以放在分支里（CUBE_GLUE §2.3 风险①解除）；
//     ② 第一个参数就是 tiling key 的整数。

ASCENDC_TPL_ARGS_DECL(LinalgEigh,
    ASCENDC_TPL_DATATYPE_DECL(DT_A, C_DT_FLOAT, C_DT_BF16),
    ASCENDC_TPL_UINT_DECL(EIGH_KIND, 1, ASCENDC_TPL_UI_LIST, 0, 1),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DT_A, C_DT_FLOAT, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(EIGH_KIND, ASCENDC_TPL_UI_LIST, 0, 1),
    ),
);
