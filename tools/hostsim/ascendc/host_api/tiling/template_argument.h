// 主机侧桩：替代 CANN 的 ascendc/host_api/tiling/template_argument.h
// 真头文件只用来生成 TilingKey 模板声明，主机侧跑算法完全不需要，
// 全部宏定义成空即可，这样 tiling_key_linalg_eigh.h 能原样编译。
#pragma once

#define C_DT_FLOAT 0
#define C_DT_BF16  1

#define ASCENDC_TPL_ARGS_DECL(...)
#define ASCENDC_TPL_DATATYPE_DECL(...)
#define ASCENDC_TPL_SEL(...)
#define ASCENDC_TPL_ARGS_SEL(...)
#define ASCENDC_TPL_DATATYPE_SEL(...)
