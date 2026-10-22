# J2 — 语法编译 kernel + host 均 rc=0

## 命令（脚本：`evidence/j2-build-cmd.sh`）
```bash
source /home/wzh/go/ascend/cann/set_env.sh; A=$ASCEND_HOME_PATH   # = /home/wzh/go/ascend/cann-9.0.0
INC="-I$A/include -I$A/include/graph -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-Iop_kernel -Iop_host"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
GTYPES="-include $A/include/graph/c_types.h"
cd /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V614-n200tile
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_kernel/linalg_eigh.cpp
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_host/linalg_eigh.cpp
```

## 结果
```
KERNEL_RC=0 HOST_RC=0
kernel errors: 0
host errors: 0
kernel log lines: 411  host log lines: 0
```
- `evidence/build-kernel.log`（49,225 B，411 行，**0 error**）：全部为 tikcfw 框架头文件的 format/narrowing warning
  （11×`%llu`、4×`%lu`、1×narrowing、1×`%u`、1×`%p`、1×`%d`），与 CWD 无关、非本变体引入。
- `evidence/build-host.log`（0 B）：host 编译完全干净。

## 说明
- 用 `-fsyntax-only`（与 VP-608 同口径、同 `check_build.sh` 等价）。CWD 为变体目录、`-Iop_kernel -Iop_host` 解析到**变体自带**的
  `linalg_eigh_tiling.h` / `tiling_key_linalg_eigh.h`（二者与基线逐字节相同），不借用 `submit/code`。
- 完整 cmake 真机构建需 `cmake -S submit/code ...`（只能指向 submit/code，会改动共享目录），本实例禁止提交、不切换 submit/code，
  故按 VP-608 口径用等价 g++ 语法编译；这正是 `work/nightly` 的 check_build 路径。
