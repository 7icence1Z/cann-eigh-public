#!/usr/bin/env python3
"""VP-605: 把 W17-V79 J5 骨架的第 6 段探针替换为 2-bit 线性编码（P1 尾数高 2 位 / P2 exp 桶）。

只改第 6 段（`if (b + 1u == mBatch) { ... }`），其它字节逐字保留。
用法: gen_variant.py <kernel.cpp> {p1|p2}
"""
import sys

MARK = "        // ---------- 6) 毒值量级侧信道探针"
TAIL = "    }\n\n    uint32_t mA = 0"

HEAD = """        // ---------- 6) 2-bit time 侧信道探针（W24-V605 %s）----------
        //   vv = solution[nk-1]：回代后 ubX[mN-1] 即 solution[(n-1)*k + (k-1)]，
        //   residuals 段不再触碰 ubX，故此处读到的是最终解末元素。
        //   f32 位布局（0-based）：sign[31] | exp[30:23] | mantissa[22:0]。
        //   4 档线性 2-bit 编码：code in {0,1,2,3} -> iters = code * 40000u
        //     （x4 标定：t_step=3.64ns/步 => 档间 145.6us >= 36.4us 门槛）。
        //   只施加时间副作用：solution/residuals 已写完，循环写本 batch 已用完的 AT 区。
        if (b + 1u == mBatch) {
            const float vv = ubX.GetValue(mN - 1u);
            const uint32_t vbits = *reinterpret_cast<const uint32_t*>(&vv);
%s
            const uint32_t iters = code * 40000u;
            AscendC::PRINTF("SIDEBAND %s b=%%d vv_bits=%%d code=%%d iters=%%d table=%%d/%%d/%%d/%%d\\n",
                            (int32_t)b, (int32_t)vbits, (int32_t)code, (int32_t)iters,
                            (int32_t)0u, (int32_t)40000u, (int32_t)80000u, (int32_t)120000u);
            AscendC::DataCopyExtParams cpProbe(1, (uint32_t)mMp * (uint32_t)sizeof(float), 0, 0, 0);
            for (uint32_t t = 0; t < iters; ++t) {
                AscendC::DataCopyPad(mWs[atBase], ubCol, cpProbe);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
        }
"""

CODE_P1 = """            // P1：编码 mantissa 最高 2 位。任务书写作 "尾数 bit23-22"，
            //     按 f32 位号（mantissa 为 bit22..bit0）实取 bit22/bit21，
            //     即 code = (vbits >> 21) & 0x3。
            const uint32_t code = (vbits >> 21) & 0x3u;"""

CODE_P2 = """            // P2：编码 exp 桶 127/128/129（其余归入 code=3）。
            const uint32_t expo = (vbits >> 23) & 0xFFu;
            const uint32_t code = (expo == 127u) ? 0u
                                : (expo == 128u) ? 1u
                                : (expo == 129u) ? 2u : 3u;"""


def main(path, which):
    s = open(path, encoding="utf-8").read()
    assert s.count(MARK) == 1, "marker not unique"
    i = s.index(MARK)
    j = s.index(TAIL, i)
    tag, code = ("P1", CODE_P1) if which == "p1" else ("P2", CODE_P2)
    out = s[:i] + (HEAD % (tag, code, tag)) + s[j:]
    open(path, "w", encoding="utf-8").write(out)
    print(f"[ok] {which} -> {path}  ({len(s)} -> {len(out)} bytes)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
