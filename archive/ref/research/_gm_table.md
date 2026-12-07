# GM scalar access sites, n=256, per core/matrix (measured, gmbuild.py+gman.py)

Kernel: `D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp`
md5 58DCFC508C1DEF90DC5311B3D8998AEF, 7655 lines, 367396 B

Totals: GMread(TF) 1587366, GMwrite(TF) 972360 -> float R 3174732 / W 1944720 = **5119452**
UB float = 559412.  Sites with GM activity = 90.

| # | line | function | GMr | GMw | total | cum | cum% | src |
|---|---|---|---|---|---|---|---|---|
| 1 | :3148 | `M1DDlaed0` | 245760 | 245760 | 491520 | 491520 | 9.6% | `tf_set(t, QLB + (a - 1) * matsiz + b,` |
| 2 | :3157 | `M1DDlaed0` | 245760 | 245760 | 491520 | 983040 | 19.2% | `tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),` |
| 3 | :3180 | `M1DDlaed0` | 131072 | 131072 | 262144 | 1245184 | 24.3% | `tf_set(t, TMPB + (col - 1) * n + (r - 1), tf_get(t, ZB + (r - 1) * n + (j - 1)));` |
| 4 | :3184 | `M1DDlaed0` | 131072 | 131072 | 262144 | 1507328 | 29.4% | `tf_set(t, ZB + (r - 1) * n + (col - 1), tf_get(t, TMPB + (col - 1) * n + (r - 1)));` |
| 5 | :2335 | `M1DWnormVec` | 241186 | 0 | 241186 | 1748514 | 34.2% | `for (int64_t i = 0; i < k; ++i) qt.SetValue(i, tf_get(t, Qb + i * n + j).hi);` |
| 6 | :2357 | `M1DWnormVec` | 0 | 241186 | 241186 | 1989700 | 38.9% | `tf_set(t, Qb + i * n + j, tf_mk(st.GetValue(ii - 1)));` |
| 7 | :2448 | `M1DDlaed3` | 0 | 241186 | 241186 | 2230886 | 43.6% | `tf_set(t, Qb + (i - 1) * n + j, dv.get(i));` |
| 8 | :2476 | `M1DDlaed3` | 239148 | 0 | 239148 | 2470034 | 48.2% | `const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));` |
| 9 | :2478 | `M1DDlaed3` | 119574 | 119574 | 239148 | 2709182 | 52.9% | `tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));` |
| 10 | :2481 | `M1DDlaed3` | 239148 | 0 | 239148 | 2948330 | 57.6% | `const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));` |
| 11 | :2483 | `M1DDlaed3` | 119574 | 119574 | 239148 | 3187478 | 62.3% | `tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));` |
| 12 | :6340 | `M1DBacktransformGmVec` | 131072 | 0 | 131072 | 3318550 | 64.8% | `tile.SetValue(r * rowPitch + c, tf_get(t, zrow + c).hi);` |
| 13 | :6358 | `M1DBacktransformGmVec` | 129540 | 0 | 129540 | 3448090 | 67.4% | `const float vr = tf_get(t, VB + k * n + r).hi;` |
| 14 | :6364 | `M1DBacktransformGmVec` | 129540 | 0 | 129540 | 3577630 | 69.9% | `const float vr = tf_get(t, VB + k * n + r).hi;` |
| 15 | :2902 | `M1DDlaed2` | 61440 | 61440 | 122880 | 3700510 | 72.3% | `tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (n1 + r - 1) * n + js));` |
| 16 | :2536 | `M1DDlaed3` | 121728 | 0 | 121728 | 3822238 | 74.7% | `tf_get(t, Qb + (o1 + tt) * n + (c0 + cc + 1)).hi);` |
| 17 | :2886 | `M1DDlaed2` | 60288 | 60288 | 120576 | 3942814 | 77.0% | `tf_set(t, Q2B + iq1 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));` |
| 18 | :2562 | `M1DDlaed3` | 0 | 120194 | 120194 | 4063008 | 79.4% | `tf_set(t, Qb + (n1 + r - 1) * n + (c0 + cc + 1), tf_mk(ac.GetValue(cc)));` |
| 19 | :2632 | `M1DDlaed3` | 0 | 120194 | 120194 | 4183202 | 81.7% | `tf_set(t, Qb + (r - 1) * n + (c0 + cc + 1), tf_mk(ac.GetValue(cc)));` |
| 20 | :2477 | `M1DDlaed3` | 119574 | 0 | 119574 | 4302776 | 84.0% | `const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);` |
| 21 | :2482 | `M1DDlaed3` | 119574 | 0 | 119574 | 4422350 | 86.4% | `const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);` |
| 22 | :2606 | `M1DDlaed3` | 119458 | 0 | 119458 | 4541808 | 88.7% | `tf_get(t, Qb + tt * n + (c0 + cc + 1)).hi);` |
| 23 | :2556 | `M1DDlaed3` | 92188 | 0 | 92188 | 4633996 | 90.5% | `const float av = tf_get(t, Q2B + iq2 + (tt - 1) * n2 + (r - 1)).hi;` |
| 24 | :2626 | `M1DDlaed3` | 90014 | 0 | 90014 | 4724010 | 92.3% | `const float av = tf_get(t, Q2B + (tt - 1) * n1 + r).hi;` |
| 25 | :6771 | `M1DTridiagBulkF32` | 0 | 65278 | 65278 | 4789288 | 93.6% | `tf_set(t, VB + k * n + i, tf_mk(x));` |
| 26 | :2544 | `M1DDlaed3` | 57216 | 0 | 57216 | 4846504 | 94.7% | `sum=tf_add(sum,tf_mul(tf_get(t,Q2B + iq2 + (tt - 1) * n2 + (n2 - 1)),` |
| 27 | :2545 | `M1DDlaed3` | 57216 | 0 | 57216 | 4903720 | 95.8% | `tf_get(t,Qb + (o1 + tt - 1) * n + (c0 + cc + 1))));` |
| 28 | :2614 | `M1DDlaed3` | 56962 | 0 | 56962 | 4960682 | 96.9% | `sum=tf_add(sum,tf_mul(tf_get(t,Q2B + (tt - 1) * n1 + 1),` |
| 29 | :2615 | `M1DDlaed3` | 56962 | 0 | 56962 | 5017644 | 98.0% | `tf_get(t,Qb + (tt - 1) * n + (c0 + cc + 1))));` |
| 30 | :3115 | `M1DDlaed0` | 0 | 8192 | 8192 | 5025836 | 98.2% | `tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),` |
| 31 | :2910 | `M1DDlaed2` | 2304 | 2304 | 4608 | 5030444 | 98.3% | `tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));` |
| 32 | :2919 | `M1DDlaed2` | 2304 | 2304 | 4608 | 5035052 | 98.4% | `tf_set(t, Qb + (r - 1) * n + (k + c), tf_get(t, Q2B + iq1 + (c - 1) * n + (r - 1)));` |
| 33 | :2725 | `M1DDlaed2` | 2048 | 2048 | 4096 | 5039148 | 98.4% | `for (int64_t i = 1; i <= n; ++i) tf_set(t, ZB + i, tf_mul(tt, tf_get(t, ZB + i)));` |
| 34 | :2734 | `M1DDlaed2` | 2048 | 2048 | 4096 | 5043244 | 98.5% | `tf_set(t, DLAMBDAB + i, tf_get(t, DB + indxqT.GetValue(INDXQB + i)));` |
| 35 | :2467 | `M1DDlaed3` | 2038 | 2038 | 4076 | 5047320 | 98.6% | `tf_set(t, SB + i, tf_get(t, WB + i));` |
| 36 | :2471 | `M1DDlaed3` | 2038 | 2038 | 4076 | 5051396 | 98.7% | `tf_set(t, WB + i, tf_get(t, Qb + (i - 1) * n + i));` |
| 37 | :2489 | `M1DDlaed3` | 2038 | 2038 | 4076 | 5055472 | 98.8% | `tf_set(t, WB + i, tf_copysign(tf_sqrt(tf_neg(wI)), tf_get(t, SB + i)));` |
| 38 | :2688 | `M1DIdamax` | 4036 | 0 | 4036 | 5059508 | 98.8% | `const TwoFloat v = tf_abs2(tf_get(t, XB + i));` |
| 39 | :2806 | `M1DDlaed2` | 4016 | 0 | 4016 | 5063524 | 98.9% | `TwoFloat ttv = tf_sub(tf_get(t, DB + nj), tf_get(t, DB + pj));` |
| 40 | :2843 | `M1DDlaed2` | 2008 | 2008 | 4016 | 5067540 | 99.0% | `tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));` |
| 41 | :2844 | `M1DDlaed2` | 2008 | 2008 | 4016 | 5071556 | 99.1% | `tf_set(t, WB + k, tf_get(t, ZB + pj));` |
| 42 | :152 | `Dlamrg` | 2410 | 0 | 2410 | 5073966 | 99.1% | `const TwoFloat t1 = tf_get(a, aSlot + (ind1 - 1) * vs);` |
| 43 | :153 | `Dlamrg` | 2410 | 0 | 2410 | 5076376 | 99.2% | `const TwoFloat t2 = tf_get(a, aSlot + (ind2 - 1) * vs);` |
| 44 | :2903 | `M1DDlaed2` | 1024 | 1024 | 2048 | 5078424 | 99.2% | `tf_set(t, ZB + ii, tf_get(t, DB + js));` |
| 45 | :2962 | `M1DDlaed1` | 1024 | 1024 | 2048 | 5080472 | 99.2% | `tf_set(t, ZB + i, tf_get(t, Qb + (cutpnt - 1) * n + i));` |
| 46 | :2965 | `M1DDlaed1` | 1024 | 1024 | 2048 | 5082520 | 99.3% | `tf_set(t, ZB + i, tf_get(t, Qb + (zpp1 - 1) * n + i));` |
| 47 | :2332 | `M1DWnormVec` | 2038 | 0 | 2038 | 5084558 | 99.3% | `for (int64_t i = 0; i < k; ++i) wt.SetValue(i, tf_get(t, WB + i + 1).hi);` |
| 48 | :2396 | `M1DDlaed3` | 2038 | 0 | 2038 | 5086596 | 99.4% | `tf_set(secular, poleBase + i, tf_get(t, DLAMBDAB + i));` |
| 49 | :2397 | `M1DDlaed3` | 2038 | 0 | 2038 | 5088634 | 99.4% | `tf_set(secular, weightBase + i, tf_get(t, WB + i));` |
| 50 | :2446 | `M1DDlaed3` | 0 | 2038 | 2038 | 5090672 | 99.4% | `tf_set(t, DB + j, dlam);` |
| 51 | :2488 | `M1DDlaed3` | 2038 | 0 | 2038 | 5092710 | 99.5% | `const TwoFloat wI = tf_get(t, WB + i);` |
| 52 | :2887 | `M1DDlaed2` | 1014 | 1014 | 2028 | 5094738 | 99.5% | `tf_set(t, ZB + ii, tf_get(t, DB + js));` |
| 53 | :2798 | `M1DDlaed2` | 2012 | 0 | 2012 | 5096750 | 99.6% | `if (tf_le(tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))), tol)) {` |
| 54 | :2803 | `M1DDlaed2` | 2008 | 0 | 2008 | 5098758 | 99.6% | `TwoFloat ssv = tf_get(t, ZB + pj);` |
| 55 | :2804 | `M1DDlaed2` | 2008 | 0 | 2008 | 5100766 | 99.6% | `TwoFloat ccv = tf_get(t, ZB + nj);` |
| 56 | :2546 | `M1DDlaed3` | 0 | 1534 | 1534 | 5102300 | 99.7% | `tf_set(t,Qb + (n1 + n2 - 1) * n + (c0 + cc + 1),sum);` |
| 57 | :2616 | `M1DDlaed3` | 0 | 1534 | 1534 | 5103834 | 99.7% | `tf_set(t,Qb + (c0 + cc + 1),sum);` |
| 58 | :2721 | `M1DDlaed2` | 704 | 704 | 1408 | 5105242 | 99.7% | `for (int64_t i = n1p1; i <= n; ++i) tf_set(t, ZB + i, tf_neg(tf_get(t, ZB + i)));` |
| 59 | :2552 | `M1DDlaed3` | 1252 | 0 | 1252 | 5106494 | 99.7% | `const float a1 = tf_get(t, Q2B + iq2 + (r - 1)).hi;` |
| 60 | :2622 | `M1DDlaed3` | 1252 | 0 | 1252 | 5107746 | 99.8% | `const float a1 = tf_get(t, Q2B + r).hi;` |
| 61 | :3173 | `M1DDlaed0` | 512 | 512 | 1024 | 5108770 | 99.8% | `tf_set(t, TMPB + k2, tf_get(t, DB + j));` |
| 62 | :3176 | `M1DDlaed0` | 512 | 512 | 1024 | 5109794 | 99.8% | `tf_set(t, DB + k2, tf_get(t, TMPB + k2));` |
| 63 | :6566 | `M1DScaleAndDlaed0` | 512 | 512 | 1024 | 5110818 | 99.8% | `for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_div(tf_get(t, DB + i), org));` |
| 64 | :6572 | `M1DScaleAndDlaed0` | 512 | 512 | 1024 | 5111842 | 99.9% | `for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_mul(tf_get(t, DB + i), org));` |
| 65 | :6567 | `M1DScaleAndDlaed0` | 510 | 510 | 1020 | 5112862 | 99.9% | `for (int64_t i = 1; i < n; ++i)  tf_set(t, EB + i, tf_div(tf_get(t, EB + i), org));` |
| 66 | :6349 | `M1DBacktransformGmVec` | 1016 | 0 | 1016 | 5113878 | 99.9% | `const float bta = tf_get(t, TB + k).hi;` |
| 67 | :3082 | `M1DDlaed0` | 512 | 0 | 512 | 5114390 | 99.9% | `for (int64_t j = 1; j <= matsiz; ++j) tf_set(sl, lDB + j, tf_get(t, sD + j));` |
| 68 | :3119 | `M1DDlaed0` | 0 | 512 | 512 | 5114902 | 99.9% | `for (int64_t j = 1; j <= matsiz; ++j) tf_set(t, DB + submat - 1 + j, tf_get(sl, sD + j));` |
| 69 | :6558 | `M1DScaleAndDlaed0` | 512 | 0 | 512 | 5115414 | 99.9% | `const TwoFloat ad = tf_abs2(tf_get(t, DB + i));` |
| 70 | :6855 | `M1DTridiagBulkF32` | 0 | 512 | 512 | 5115926 | 99.9% | `tf_set(t, DB + r0 + r + 1, tf_mk(tile.GetValue(r * n + r0 + r) + tileLo.GetValue(r * n + r0 + r` |
| 71 | :6902 | `M1DSolve2Gm` | 512 | 0 | 512 | 5116438 | 99.9% | `for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);` |
| 72 | :6561 | `M1DScaleAndDlaed0` | 510 | 0 | 510 | 5116948 | 100.0% | `const TwoFloat ae = tf_abs2(tf_get(t, EB + i));` |
| 73 | :6778 | `M1DTridiagBulkF32` | 0 | 508 | 508 | 5117456 | 100.0% | `tf_set(t, TB + k, tf_mk(beta));` |
| 74 | :6779 | `M1DTridiagBulkF32` | 0 | 508 | 508 | 5117964 | 100.0% | `tf_set(t, EB + k + 1, tf_mk(alpha));` |
| 75 | :3083 | `M1DDlaed0` | 480 | 0 | 480 | 5118444 | 100.0% | `for (int64_t j = 1; j < matsiz; ++j) tf_set(sl, lEB + j, tf_get(t, sE + j));` |
| 76 | :3120 | `M1DDlaed0` | 0 | 480 | 480 | 5118924 | 100.0% | `for (int64_t j = 1; j < matsiz; ++j) tf_set(t, EB + submat - 1 + j, tf_get(sl, sE + j));` |
| 77 | :2686 | `M1DIdamax` | 60 | 0 | 60 | 5118984 | 100.0% | `TwoFloat bv = tf_abs2(tf_get(t, XB + 1));` |
| 78 | :2853 | `M1DDlaed2` | 30 | 30 | 60 | 5119044 | 100.0% | `tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));` |
| 79 | :2854 | `M1DDlaed2` | 30 | 30 | 60 | 5119104 | 100.0% | `tf_set(t, WB + k, tf_get(t, ZB + pj));` |
| 80 | :3053 | `M1DDlaed0` | 30 | 30 | 60 | 5119164 | 100.0% | `tf_set(t, DB + smm1, tf_sub(tf_get(t, DB + smm1), ae));` |
| 81 | :3054 | `M1DDlaed0` | 30 | 30 | 60 | 5119224 | 100.0% | `tf_set(t, DB + submat, tf_sub(tf_get(t, DB + submat), ae));` |
| 82 | :2782 | `M1DDlaed2` | 36 | 0 | 36 | 5119260 | 100.0% | `if (tf_le(tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))), tol)) {` |
| 83 | :2743 | `M1DDlaed2` | 30 | 0 | 30 | 5119290 | 100.0% | `const TwoFloat avz = tf_abs2(tf_get(t, ZB + imax));` |
| 84 | :2744 | `M1DDlaed2` | 30 | 0 | 30 | 5119320 | 100.0% | `const TwoFloat avd = tf_abs2(tf_get(t, DB + jmax));` |
| 85 | :2749 | `M1DDlaed2` | 30 | 0 | 30 | 5119350 | 100.0% | `if (tf_le(tf_mul(rho, tf_abs2(tf_get(t, ZB + imax))), tol)) {` |
| 86 | :3052 | `M1DDlaed0` | 30 | 0 | 30 | 5119380 | 100.0% | `const TwoFloat ae = tf_abs2(tf_get(t, EB + smm1));` |
| 87 | :3144 | `M1DDlaed0` | 30 | 0 | 30 | 5119410 | 100.0% | `TwoFloat rho = tf_get(t, EB + submat + msd2 - 1);` |
| 88 | :2912 | `M1DDlaed2` | 10 | 10 | 20 | 5119430 | 100.0% | `tf_set(t, ZB + ii, tf_get(t, DB + js));` |
| 89 | :2921 | `M1DDlaed2` | 10 | 10 | 20 | 5119450 | 100.0% | `tf_set(t, DB + tt2, tf_get(t, ZB + tt2));` |
| 90 | :6857 | `M1DTridiagBulkF32` | 0 | 2 | 2 | 5119452 | 100.0% | `tf_set(t, EB + n - 1, tf_mk(tile.GetValue((rows - 1) * n + n - 2)` |

## UB-only scalar sites (GM path: these are UB, not GM)

| line | function | UBr | UBw | src |
|---|---|---|---|---|
| :1498 | `M1DDsecZMirror` | 241186 | 0 | `const TwoFloat zj = tf_get(t, ZB + j);` |
| :1339 | `dvInit` | 28532 | 0 | `dv.set(j, tf_sub(tf_sub(tf_get(t, DB + j), d1), d2));` |
| :944 | `M1DDsteqr` | 0 | 17608 | `tf_set(t, CB + I, C_); tf_set(t, SB + I, S_);` |
| :717 | `M1DDlasrZv` | 12874 | 0 | `const float c0 = tf_get(t, CB + i1).hi;` |
| :718 | `M1DDlasrZv` | 12874 | 0 | `const float s0 = tf_get(t, SB + i1).hi;` |
| :897 | `M1DDsteqr` | 9134 | 0 | `TwoFloat em1 = tf_get(t, EB + m - 1);` |
| :899 | `M1DDsteqr` | 9134 | 0 | `float dm  = tf_abs(tf_get(t, DB + m));` |
| :900 | `M1DDsteqr` | 9134 | 0 | `float dm1 = tf_abs(tf_get(t, DB + m - 1));` |
| :934 | `M1DDsteqr` | 8804 | 0 | `TwoFloat F = tf_mul(S_, tf_get(t, EB + I));` |
| :935 | `M1DDsteqr` | 8804 | 0 | `TwoFloat B = tf_mul(C_, tf_get(t, EB + I));` |
| :938 | `M1DDsteqr` | 8804 | 0 | `G = tf_sub(tf_get(t, DB + I), P);` |
| :939 | `M1DDsteqr` | 8804 | 0 | `TwoFloat R2 = tf_add(tf_mul(tf_sub(tf_get(t, DB + I + 1), G), S_),` |
| :942 | `M1DDsteqr` | 0 | 8804 | `tf_set(t, DB + I, tf_add(G, P));` |
| :745 | `M1DSteqrVecExit` | 0 | 8192 | `tf_set(t, ZB + (r - 1) * ldZ + (c - 1), tf_mk(Zh.GetValue((c - 1) * pad + (r - 1))));` |
| :884 | `M1DDsteqr` | 0 | 8076 | `tf_set(t, CB + I, C_); tf_set(t, SB + I, tf_neg(S_));` |
| :937 | `M1DDsteqr` | 0 | 7836 | `if (I != M) tf_set(t, EB + I - 1, RR);` |
| :3093 | `M1DDlaed0` | 7680 | 0 | `const float d1 = tf_get(sl, sD + b).hi;` |
| :3094 | `M1DDlaed0` | 7680 | 0 | `const float d2 = tf_get(sl, sD + b + 1).hi;` |
| :1611 | `M1DDlaed4EvalILess` | 7382 | 0 | `const TwoFloat zii   = tf_get(t, zb + ii);` |
| :1956 | `M1DDlaed4` | 7200 | 0 | `psi = tf_add(psi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),` |
| :1964 | `M1DDlaed4` | 7200 | 0 | `phi = tf_add(phi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),` |
| :3098 | `M1DDlaed0` | 2462 | 2462 | `tf_set(sl, sD + b, tf_get(sl, sD + b + 1));` |
| :837 | `M1DDsteqr` | 4188 | 0 | `TwoFloat em = tf_get(t, EB + m);` |
| :839 | `M1DDsteqr` | 4188 | 0 | `float dm  = tf_abs(tf_get(t, DB + m));` |
| :840 | `M1DDsteqr` | 4188 | 0 | `float dm1 = tf_abs(tf_get(t, DB + m + 1));` |
| :874 | `M1DDsteqr` | 4038 | 0 | `TwoFloat F = tf_mul(S_, tf_get(t, EB + I));` |
| :875 | `M1DDsteqr` | 4038 | 0 | `TwoFloat B = tf_mul(C_, tf_get(t, EB + I));` |
| :878 | `M1DDsteqr` | 4038 | 0 | `G = tf_sub(tf_get(t, DB + I + 1), P);` |
| :879 | `M1DDsteqr` | 4038 | 0 | `TwoFloat R2 = tf_add(tf_mul(tf_sub(tf_get(t, DB + I), G), S_),` |
| :882 | `M1DDsteqr` | 0 | 4038 | `tf_set(t, DB + I + 1, tf_add(G, P));` |
| :1644 | `M1DDlaed4Call6` | 2010 | 2010 | `tf_set(t, unitTmp + 3 + k, tf_get(t, zb + k));` |
| :2010 | `M1DDlaed4` | 3620 | 0 | `const TwoFloat zj   = tf_get(t, ZB + j);` |
| :877 | `M1DDsteqr` | 0 | 3600 | `if (I != M - 1) tf_set(t, EB + I + 1, RR);` |
| :2025 | `M1DDlaed4` | 3504 | 0 | `const TwoFloat zj   = tf_get(t, ZB + j);` |
| :3097 | `M1DDlaed0` | 2462 | 0 | `const TwoFloat da = tf_get(sl, sD + b);` |
| :3099 | `M1DDlaed0` | 0 | 2462 | `tf_set(sl, sD + b + 1, da);` |
| :2435 | `M1DDlaed3` | 2038 | 0 | `const TwoFloat p = tf_get(secular, poleBase + j);` |
| :1073 | `M1DDlaed6` | 2010 | 0 | `dscale[i] = tf_get(t, DB + i);` |
| :1074 | `M1DDlaed6` | 2010 | 0 | `zscale[i] = tf_get(t, ZB + i);` |
| :1641 | `M1DDlaed4Call6` | 0 | 2010 | `tf_set(t, unitTmp + k, dv.get(iim1 + (k - 1)));` |
| :1943 | `M1DDlaed4` | 2008 | 0 | `const TwoFloat di   = tf_get(t, DB + i);` |
| :1944 | `M1DDlaed4` | 2008 | 0 | `const TwoFloat dip1 = tf_get(t, DB + ip1);` |
| :1945 | `M1DDlaed4` | 2008 | 0 | `const TwoFloat zi   = tf_get(t, ZB + i);` |
| :1946 | `M1DDlaed4` | 2008 | 0 | `const TwoFloat zip1 = tf_get(t, ZB + ip1);` |
| :2002 | `M1DDlaed4` | 2008 | 0 | `const TwoFloat zii = tf_get(t, ZB + ii);` |
| :947 | `M1DDsteqr` | 968 | 968 | `tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));` |
| :905 | `M1DDsteqr` | 1298 | 0 | `TwoFloat P = tf_get(t, DB + L);` |
| :926 | `M1DDsteqr` | 968 | 0 | `TwoFloat G = tf_div(tf_sub(tf_get(t, DB + L - 1), P),` |
| :927 | `M1DDsteqr` | 968 | 0 | `tf_mul_f(tf_get(t, EB + L - 1), 2.0f));` |
| :929 | `M1DDsteqr` | 968 | 0 | `G = tf_add(tf_sub(tf_get(t, DB + M), P),` |
| :930 | `M1DDsteqr` | 968 | 0 | `tf_div(tf_get(t, EB + L - 1), tf_add(G, tf_copysign(RR, G))));` |
| :948 | `M1DDsteqr` | 0 | 968 | `tf_set(t, EB + L - 1, G);` |
| :887 | `M1DDsteqr` | 438 | 438 | `tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));` |
| :969 | `M1DDlaed6` | 708 | 0 | `if (orgati) { lbd = tf_get(t, DB + 2); ubd = tf_get(t, DB + 3); }` |
| :1650 | `M1DDlaed4Call6` | 0 | 670 | `tf_set(t, unitTmp + 7, tau6);` |
| :970 | `M1DDlaed6` | 632 | 0 | `else        { lbd = tf_get(t, DB + 1); ubd = tf_get(t, DB + 2); }` |
| :845 | `M1DDsteqr` | 588 | 0 | `TwoFloat P = tf_get(t, DB + L);` |
| :2235 | `M1DDlaed4` | 0 | 504 | `tf_set(t, zzStg + 1, zz1);` |
| :2236 | `M1DDlaed4` | 0 | 504 | `tf_set(t, zzStg + 2, zz2);` |
| :2237 | `M1DDlaed4` | 0 | 504 | `tf_set(t, zzStg + 3, zz3);` |
| :815 | `M1DDsteqr` | 480 | 0 | `float tst = tf_abs(tf_get(t, EB + m));` |
| :817 | `M1DDsteqr` | 480 | 0 | `float dm  = tf_abs(tf_get(t, DB + m));` |
| :818 | `M1DDsteqr` | 480 | 0 | `float dm1 = tf_abs(tf_get(t, DB + m + 1));` |
| :866 | `M1DDsteqr` | 438 | 0 | `TwoFloat G = tf_div(tf_sub(tf_get(t, DB + L + 1), P),` |
| :867 | `M1DDsteqr` | 438 | 0 | `tf_mul_f(tf_get(t, EB + L), 2.0f));` |
| :869 | `M1DDsteqr` | 438 | 0 | `G = tf_add(tf_sub(tf_get(t, DB + M), P),` |
| :870 | `M1DDsteqr` | 438 | 0 | `tf_div(tf_get(t, EB + L), tf_add(G, tf_copysign(RR, G))));` |
| :888 | `M1DDsteqr` | 0 | 438 | `tf_set(t, EB + L, G);` |
| :2245 | `M1DDlaed4` | 424 | 0 | `eta = tf_get(t, unitTmp + 7);` |
| :1046 | `M1DDlaed6` | 354 | 0 | `const TwoFloat t2 = tf_abs2(tf_sub(tf_get(t, DB + 2), tau));` |
| :1047 | `M1DDlaed6` | 354 | 0 | `const TwoFloat t3 = tf_abs2(tf_sub(tf_get(t, DB + 3), tau));` |
| :2220 | `M1DDlaed4` | 332 | 0 | `tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));` |
| :2221 | `M1DDlaed4` | 332 | 0 | `zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));` |
| :2228 | `M1DDlaed4` | 332 | 0 | `tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));` |
| :2231 | `M1DDlaed4` | 332 | 0 | `zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));` |
| :1050 | `M1DDlaed6` | 316 | 0 | `const TwoFloat t1 = tf_abs2(tf_sub(tf_get(t, DB + 1), tau));` |
| :1051 | `M1DDlaed6` | 316 | 0 | `const TwoFloat t2 = tf_abs2(tf_sub(tf_get(t, DB + 2), tau));` |
| :904 | `M1DDsteqr` | 0 | 308 | `if (M > LEND) tf_set(t, EB + M - 1, tf_mk(0.0f));` |
| :907 | `M1DDsteqr` | 0 | 308 | `tf_set(t, DB + L, P);` |
| :2099 | `M1DDlaed4` | 172 | 0 | `tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));` |
| :2100 | `M1DDlaed4` | 172 | 0 | `zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));` |
| :979 | `M1DDlaed6` | 166 | 0 | `const TwoFloat d1 = tf_get(t, DB + 1);` |
| :980 | `M1DDlaed6` | 166 | 0 | `const TwoFloat d2 = tf_get(t, DB + 2);` |
| :981 | `M1DDlaed6` | 166 | 0 | `const TwoFloat d3 = tf_get(t, DB + 3);` |
| :982 | `M1DDlaed6` | 166 | 0 | `const TwoFloat z1 = tf_get(t, ZB + 1);` |
| :983 | `M1DDlaed6` | 166 | 0 | `const TwoFloat z2 = tf_get(t, ZB + 2);` |
| :984 | `M1DDlaed6` | 166 | 0 | `const TwoFloat z3 = tf_get(t, ZB + 3);` |
| :2113 | `M1DDlaed4` | 0 | 166 | `tf_set(t, zzStg + 1, zz1);` |
| :2114 | `M1DDlaed4` | 0 | 166 | `tf_set(t, zzStg + 2, zz2);` |
| :2115 | `M1DDlaed4` | 0 | 166 | `tf_set(t, zzStg + 3, zz3);` |
| :2217 | `M1DDlaed4` | 166 | 0 | `TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), dv.get(iim1));` |
| :2225 | `M1DDlaed4` | 166 | 0 | `TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), dv.get(iip1));` |
| :2107 | `M1DDlaed4` | 160 | 0 | `tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));` |
| :2110 | `M1DDlaed4` | 160 | 0 | `zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));` |
| :844 | `M1DDsteqr` | 0 | 140 | `if (M < LEND) tf_set(t, EB + M, tf_mk(0.0f));` |
| :847 | `M1DDsteqr` | 0 | 140 | `tf_set(t, DB + L, P);` |
| :2128 | `M1DDlaed4` | 130 | 0 | `eta = tf_get(t, unitTmp + 7);` |
| :2096 | `M1DDlaed4` | 86 | 0 | `TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), dv.get(iim1));` |
| :2104 | `M1DDlaed4` | 80 | 0 | `TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), dv.get(iip1));` |
| :828 | `M1DDsteqr` | 64 | 0 | `if (tf_abs(tf_get(t, DB + LEND)) < tf_abs(tf_get(t, DB + L))) {` |
| :1764 | `M1DDlaed4` | 60 | 0 | `const TwoFloat del  = tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1));` |
| :914 | `M1DDsteqr` | 44 | 0 | `M1DDlaev2(tf_get(t, DB + L - 1), tf_get(t, EB + L - 1),` |
| :916 | `M1DDsteqr` | 0 | 44 | `tf_set(t, CB + M, Cc); tf_set(t, SB + M, Ss_);` |
| :918 | `M1DDsteqr` | 0 | 44 | `tf_set(t, DB + L - 1, RT1); tf_set(t, DB + L, RT2);` |
| :1721 | `M1DDlaed4` | 30 | 0 | `const TwoFloat di    = tf_get(t, DB + i);` |
| :1735 | `M1DDlaed4` | 30 | 0 | `const TwoFloat zii  = tf_get(t, ZB + ii);` |
| :1736 | `M1DDlaed4` | 30 | 0 | `const TwoFloat zn   = tf_get(t, ZB + n);` |
| :1737 | `M1DDlaed4` | 30 | 0 | `const TwoFloat znm1 = tf_get(t, ZB + n - 1);` |
| :915 | `M1DDsteqr` | 22 | 0 | `tf_get(t, DB + L), RT1, RT2, Cc, Ss_);` |
| :919 | `M1DDsteqr` | 0 | 22 | `tf_set(t, EB + L - 1, tf_mk(0.0f));` |
| :854 | `M1DDsteqr` | 20 | 0 | `M1DDlaev2(tf_get(t, DB + L), tf_get(t, EB + L),` |
| :856 | `M1DDsteqr` | 0 | 20 | `tf_set(t, CB + L, Cc); tf_set(t, SB + L, Ss_);` |
| :858 | `M1DDsteqr` | 0 | 20 | `tf_set(t, DB + L, RT1); tf_set(t, DB + L + 1, RT2);` |
| :855 | `M1DDsteqr` | 10 | 0 | `tf_get(t, DB + L + 1), RT1, RT2, Cc, Ss_);` |
| :859 | `M1DDsteqr` | 0 | 10 | `tf_set(t, EB + L, tf_mk(0.0f));` |
