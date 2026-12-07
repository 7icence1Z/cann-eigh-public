# -*- coding: utf-8 -*-
"""给 shim 补上 Gather / WholeReduceSum / DataCopy 的计数（字段 6..9）。"""
from pathlib import Path

P = Path(__file__).resolve().parent / "shim" / "kernel_operator.h"
s = P.read_text(encoding="utf-8", errors="replace")


def inject(sig_start, code):
    global s
    i = 0
    n = 0
    while True:
        j = s.find(sig_start, i)
        if j < 0:
            break
        k = s.find("{", j)
        if k < 0:
            break
        s = s[:k + 1] + " " + code + s[k + 1:]
        i = k + 1 + len(code) + 2
        n += 1
    return n


rs = []
rs.append(("WholeReduceSum", inject(
    "static inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,", "HsAdd(6, 1);")))
rs.append(("Gather", inject(
    "static inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,", "HsAdd(7, 1);")))
rs.append(("DataCopy_u2g", inject(
    "static inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count) {",
    "HsAdd(8, 1);")))
rs.append(("DataCopy_g2u", inject(
    "static inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {",
    "HsAdd(9, 1);")))
P.write_text(s, encoding="utf-8", newline="\n")
print(rs)
