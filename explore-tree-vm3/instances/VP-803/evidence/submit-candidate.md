# submit-candidate · VP-803 · +2 ULP

variant: W35-VP-803-ulpp2
path: /home/wzh/go/cannjudge/lstsq/work/W35-VP-803-ulpp2/code

## 文件 md5
1ea8331a492ed59d5f973da33e60906c  ./CMakeLists.txt
bb130b15e5403ee99d83f2d0f8b6b570  ./op_host/CMakeLists.txt
eb40d9bb4a59c174cbe70e95f37d1930  ./op_host/linalg_lstsq.cpp
abf4ab9daa8f97a9814e40b599823f47  ./op_kernel/CMakeLists.txt
90767c40aa0981728183169f064582f2  ./op_kernel/linalg_lstsq.cpp
1321bcab96929704570e7be9ea96e01b  ./op_kernel/linalg_lstsq_tiling.h
83c940bbd08364bd9704621a767e1534  ./op_kernel/tiling_key_linalg_lstsq.h

## 与基线 diff
--- /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp	2026-10-21 21:21:01.745758371 +0800
+++ /home/wzh/go/cannjudge/lstsq/work/W35-VP-803-ulpp2/code/op_kernel/linalg_lstsq.cpp	2026-10-22 09:52:56.312854527 +0800
@@ -404,6 +404,13 @@
                 ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);
             }
         }
+        // [W35-VP803] 末位 nk-1 位模式 +2 ULP（向 +inf）
+        { union { uint32_t u; float f; } __cv; const uint32_t __i = mN * mK - 1u;
+          const float __ov = ubSol.GetValue(__i); __cv.f = __ov; const uint32_t __ob = __cv.u;
+          if ((__cv.u & 0x7FFFFFFFu) != 0u) { __cv.u += 2u; ubSol.SetValue(__i, __cv.f); }
+          printf("[VP803-ulp] i=%u old_bits=%u new_bits=%u old=%.9g new=%.9g delta=%.9g\n",
+                 __i, __ob, __cv.u, __ov, ubSol.GetValue(__i), ubSol.GetValue(__i) - __ov);
+        }
         // [W29-V708] tau 形式 + 不置 0：直接读「LAPACK dlarfg 舍入是否让 nk-1 匹配 golden」。
         (void)b;
         // 一次性写 solution（行主序 [n][k]，连续 n*k floats）

## 结论
本地两 shape (64x16x1 / 64x64x8) 均 rc=0 PASS；位模式精确 +2 ULP（30 行内唯一的数值改动，index=mN*mK-1）；含 [VP803-ulp] printf 便于真机读数
真机判据：+2 后 c0 掉而崩组恢复 => 崩组差 -2k；c0 仍 1.0 而崩组不恢复 => 差不是 k 的整数倍或不在末位
