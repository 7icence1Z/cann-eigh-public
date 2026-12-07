// CPU 仿真 shim —— GET_TILING_DATA_WITH_STRUCT 的 g++ 兜底实现
//
// 【为什么需要】
//   `GET_TILING_DATA_WITH_STRUCT` 由 **ASC 构建期代码生成**写进一个自动生成的头文件里
//   （见 CANN 内置脚本 python/site-packages/tbe/tikcpp/get_op_tiling.py：
//    宏体是 `tiling_struct tiling_data = convert_from_bytes<tiling_struct>(__ascendc_arr_##tiling_data);`
//    其中字节数组的内容由 host 侧 tiling 在编译期烧进去）。
//   在 CPU 仿真（g++ 直编）下既没有该生成头，也没有编译期烧录的 tiling 字节
//   → 官方 kernel 里的 `GET_TILING_DATA_WITH_STRUCT(...)` 是**未定义宏**（本机实测 UNDEFINED）。
//
// 【本 shim 的语义】
//   直接把 `tiling` 这个 GM 指针 reinterpret 成结构体读出来 —— 与
//   src/op_kernel/eigh_kernel.cpp 里 `GET_TILING_DATA` 兜底宏**完全同语义**，
//   并且与 docs/架构契约-官方原型.md §3.3 的约定一致（tiling 由 host 通过第 5 个入参传入）。
//   host 侧把结构体 memcpy 进一块 GmAlloc 出来的 GM，再把地址传进来即可。
//
// 【本 shim 的边界】
//   仅通过 harness 的 `-include` 注入到**被测 kernel 翻译单元**；不进入真机构建路径。
//   真机路径由 ASC 生成同义宏，本 shim 用 `#ifndef` 让位。

#pragma once

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)   \
    tiling_struct tiling_data;                                                \
    do {                                                                      \
        const tiling_struct* __cpu_sim_tiling_ptr =                           \
            reinterpret_cast<const tiling_struct*>(tiling_arg);               \
        tiling_data = *__cpu_sim_tiling_ptr;                                  \
    } while (0)
#endif
