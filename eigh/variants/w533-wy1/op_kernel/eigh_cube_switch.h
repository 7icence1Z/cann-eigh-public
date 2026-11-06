// ===== [w533-S0] cube 接线的**唯一开关** =====
// 这个头的存在理由：kCubeProbe 一旦在 host 与 kernel 两侧不一致，`LinalgEighTilingData`
//   的 sizeof 就会不同（cubeTilingSmall 是结构体末尾的条件字段），host 写下去的字节数
//   与 kernel 读出来的字段偏移对不上 ⇒ 不是编译错，是**静默错**。所以两边都不许各自
//   写 #define kCubeProbe，只能 include 这一个文件。
//
//   kCubeProbe = 0  【本次交付默认】
//       全部 cube 代码整段编掉，产物应与 work\w525\lean4 底座逐位相同。
//       本地 hostsim 12/12 走的就是这一支（tools\hostsim 没有 cube 仿真，只有 GM 版
//       MatmulImpl 替身，不能验证 AIC/AIV 的 cross-core 语义）。
//
//   kCubeProbe = 1  【真机形态，需要真机验证】
//       * key 0（n <= 64）任务元数据 AIV_ONLY -> MIX_AIC_1_2，blockDim 20（= 40 AIV / 2）
//       * n <= 64 的 currentWorkspace[0] 由 0 -> 1 MB（框架会 clearWorkspace，0 会踩内存）
//       * AIC 每块跑一次 64x64x64 f32 GEMM，结果写进 workspace sink 区（不参与数值）
//       * AIV 每块等 cross-core flag 之后才进算法
//       * host 用 matmul_tiling::MatmulApiTiling 求解 TCubeTiling 填 cubeTilingSmall
//
//   验收口径：打开这一支之后，12/12 的 eigenvalues / eigenvectors 应与关掉时**逐位相同**
//   （w477\bitcmp.py 的比法）。任何差异都说明接线把数值改了，必须先查再谈性能。
#pragma once

#ifndef kCubeProbe
#define kCubeProbe 0
#endif
