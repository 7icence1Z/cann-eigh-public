#include "kernel_operator.h"
#include "D:/cann2026/cann-eigh-w27/eigh/variants/w369-alignsafe/linalg_eigh.cpp"
void bench_entry(GM_ADDR A, GM_ADDR W, GM_ADDR V, GM_ADDR ws, GM_ADDR t) {
    linalg_eigh<float>(A, W, V, ws, t);
}
