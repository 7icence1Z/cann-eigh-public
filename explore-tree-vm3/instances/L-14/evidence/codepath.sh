#!/bin/bash
# L-14 判据1：代码路径核对（只读，不改任何文件）
set -u
K=/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp
H=/home/wzh/go/cannjudge/lstsq/local/cpu_sim/cpu_sim_main.cpp
G=/home/wzh/go/ascend/cann-9.0.0/compiler/tikcpp/tikcfw/impl/kernel_tensor_impl.h
O=/home/wzh/go/cannjudge/lstsq/submit/code/op_host/linalg_lstsq.cpp

echo "== [1] mResGm 在 kernel 中的全部出现（仅 3 处：声明 / Init 指针绑定 / if 内写入）"
grep -n "mResGm" "$K"

echo
echo "== [2] Init：residuals 只做 SetGlobalBuffer（指针+size），无解引用"
sed -n '30,43p' "$K"

echo
echo "== [3] GlobalTensor::SetGlobalBuffer 实现：纯字段赋值，不解引用 buffer"
sed -n '1169,1191p' "$G"

echo
echo "== [4] residuals 写入块整体被 if (mA > mN) 包住（行 287-322）"
sed -n '287,292p' "$K"
echo "   .... (块内唯一写 mResGm 的语句，行 321) ...."
sed -n '319,324p' "$K"
echo "   => 块结束（行 323 的 } 之后不再有 mResGm 写）"
sed -n '323,330p' "$K"

echo
echo "== [5] host：residuals 声明为 OPTIONAL 输出，InferShape 为空实现（不推 shape）"
sed -n '78,90p' "$O"

echo
echo "== [6] harness：残差比较仅在 m>n 时执行（m==n 不比较，符合空张量契约）"
grep -n "if (a.m > a.n)" "$H"
grep -n "residuals" /home/wzh/go/cannjudge/lstsq/local/numpy_ref.py | head -6
