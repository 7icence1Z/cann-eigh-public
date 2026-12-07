#!/usr/bin/env python3
"""W571y-BLOCKDIM 施工图 · 把 H1–H4 精确打到 op_host 副本上（**只写 ref\\research**）

源：D:\\cann2026\\work\\w646\\pkgB1\\op_host\\linalg_eigh.cpp   （md5 B0339982…，12500 B，221 行）
出：D:\\cann2026\\ref\\research\\blockdim_probe\\pkgBD_host\\op_host\\linalg_eigh.cpp

★ 本脚本对 work\\ 只读（open 'rb' → 内存里替换 → 写副本），并断言：
   - 源 md5 必须等于 B0339982596D39310D6FEAEC6C50904C（不是就拒绝打补丁）
   - 旧锚点**恰好出现 1 次**（不是就拒绝，防「同字节数不同文件」那一类事故）
"""
import hashlib
from pathlib import Path

SRC = Path(r"D:\cann2026\work\w646\pkgB1\op_host\linalg_eigh.cpp")
OUT = Path(__file__).resolve().parent / "pkgBD_host" / "op_host" / "linalg_eigh.cpp"
SRC_MD5 = "B0339982596D39310D6FEAEC6C50904C"

OLD = '''        context->SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv)
                                     : static_cast<uint32_t>(num_cores_aiv / 2));'''

NEW = '''        // [W571y-BD] ★blockDim = min(batch, num_cores_aiv / 2)，**只对 n = 1..64**★
        //   依据（kernel 侧逐行可查，md5 b86cd8eb…）：
        //     aLine = kSmallALine && n<=64（:6130）⇒ smUbFast 恒真（:6133）⇒ 每矩阵走纯 UB 路；
        //     nSub 恒 1（:6199 ← parOk 首项是 n2Ub，:6196/:6135 要求 n > kSmallUbMaxN = 64）；
        //     ⇒ batchStart = blkIdx、batchStride = blkNum（:6201-6202）：核 blkIdx 只碰
        //     {blkIdx, blkIdx+blkNum, …}，batch <= blkNum 时只有前 batch 个核有活。
        //   把 blkNum 从 20 收到 batch 只删空转核，**不改任何矩阵的归属** ⇒ 逐位恒等。
        //   🔴 门必须写死 n <= 64：n = 65..200 的 M1DN2Solve 内 :4740 是**裸 EighParSync()**
        //     （SyncAll，要全部 blockDim 个核到场）⇒ 改 blockDim 会永久挂死；n = 256/更大
        //     （:6175 早退）预期时间也不许动。两只一律走原值。
        uint32_t blkDim = static_cast<uint32_t>(num_cores_aiv / 2);
        if (tiling->n >= 1u && tiling->n <= 64u) {
            const uint32_t halfBlk = static_cast<uint32_t>(num_cores_aiv / 2);
            const uint32_t bWant   = (tiling->batch > 0u) ? tiling->batch : 1u;
            blkDim = (bWant < halfBlk) ? bWant : halfBlk;
        }
        context->SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv)
                                     : blkDim);'''


def main() -> int:
    raw = SRC.read_bytes()
    got = hashlib.md5(raw).hexdigest().upper()
    if got != SRC_MD5:
        print("拒绝：源 md5 = %s ≠ %s" % (got, SRC_MD5))
        return 2
    txt = raw.decode("utf-8")
    if txt.count(OLD) != 1:
        print("拒绝：旧锚点出现 %d 次（要求恰好 1 次）" % txt.count(OLD))
        return 3
    out = txt.replace(OLD, NEW)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(out.encode("utf-8"))
    nline = out.count("\n") + (0 if out.endswith("\n") else 1)
    print("源 %d 行 / %d B / md5 %s" % (txt.count("\n") + 1, len(raw), got))
    print("出 %d 行 / %d B / md5 %s" % (nline, len(out.encode("utf-8")),
                                        hashlib.md5(out.encode("utf-8")).hexdigest().upper()))
    print("行数变化：原 :141-142（2 行）-> 新 :141-158（18 行）= +16 / -2；"
          "原 :143 及以后整体下移 16 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
