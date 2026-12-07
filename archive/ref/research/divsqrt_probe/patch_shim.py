# -*- coding: utf-8 -*-
"""把 kmax2 的 kernel_operator.h 复制一份并**只**插入同步对计数器。

纪律：
  * 只做 *字节级* 的 ASCII 替换，绝不重编码 —— 原头文件是 GBK，用文本模式
    读写会破坏中文注释。
  * 原语语义（SetFlag/WaitFlag 仍是空操作）**一个字节都不改**，只是多记一个计数。
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(r"D:\cann2026\ref\tools\hostsim_kmax2\kernel_operator.h")
DST = HERE / "shim" / "kernel_operator.h"

OLD = (
    b"template <HardEvent e>\r\n"
    b"static inline void SetFlag(event_t) {}\r\n"
    b"template <HardEvent e>\r\n"
    b"static inline void WaitFlag(event_t) {}\r\n"
)

NEW = (
    b"// [DIVSQRT-PROBE] sync-pair counters (local probe only; primitive semantics unchanged)\r\n"
    b"static inline long long* HsSyncArr() { static long long a[16] = {0}; return a; }\r\n"
    b"struct HsSyncReporter { ~HsSyncReporter() {\r\n"
    b"    std::fprintf(stderr, \"[HS] SYNCCOUNT total=%lld S_V=%lld V_S=%lld\"\r\n"
    b"                         \" S_MTE3=%lld V_MTE3=%lld MTE3_S=%lld S_MTE2=%lld\\n\",\r\n"
    b"                 HsSyncArr()[15], HsSyncArr()[4], HsSyncArr()[5],\r\n"
    b"                 HsSyncArr()[3], HsSyncArr()[6], HsSyncArr()[1], HsSyncArr()[2]);\r\n"
    b"} };\r\n"
    b"static HsSyncReporter g_hsSyncReporter;\r\n"
    b"template <HardEvent e>\r\n"
    b"static inline void SetFlag(event_t) { HsSyncArr()[(int)e]++; HsSyncArr()[15]++; }\r\n"
    b"template <HardEvent e>\r\n"
    b"static inline void WaitFlag(event_t) { HsSyncArr()[(int)e]++; HsSyncArr()[15]++; }\r\n"
)


def md5b(b):
    return hashlib.md5(b).hexdigest()


def main():
    src = SRC.read_bytes()
    print("SRC %s  bytes=%d  md5=%s" % (SRC, len(src), md5b(src)))
    n = src.count(OLD)
    print("OCCURRENCES of the exact SetFlag/WaitFlag block: %d" % n)
    if n != 1:
        print("REFUSE: expected exactly 1 occurrence, got %d" % n)
        return 1
    out = src.replace(OLD, NEW)
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_bytes(out)
    print("DST %s  bytes=%d  md5=%s" % (DST, len(out), md5b(out)))
    print("DELTA bytes = %d" % (len(out) - len(src)))
    # 自证：非 ASCII 字节序列完全一致（说明没有重编码）
    a_non = bytes(b for b in src if b > 127)
    b_non = bytes(b for b in out if b > 127)
    print("NON-ASCII bytes src=%d dst=%d identical=%s"
          % (len(a_non), len(b_non), a_non == b_non))
    return 0


if __name__ == "__main__":
    sys.exit(main())
