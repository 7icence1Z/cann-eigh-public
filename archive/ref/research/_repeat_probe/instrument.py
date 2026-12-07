# -*- coding: utf-8 -*-
"""把 hostsim 替身的 HsVec(count) 改写成 HsVecOp("<op>", count)，从而按 (op, count) 分桶。
只读 ref/tools/hostsim_kmax2/kernel_operator.h，只写本目录 kernel_operator.h。
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(r"D:\cann2026\ref\tools\hostsim_kmax2\kernel_operator.h")
DST = HERE / "kernel_operator.h"

FUNC_RE = re.compile(r"^\s*(?:static\s+)?inline\s+[^;{}()]*?\b(\w+)\s*\(")

# 辅助函数归并到它们服务的公开 API 名下
ALIAS = {
    "HsGatherMasked": "Gather",
    "HsWholeReduceSumImpl": "WholeReduceSum",
    "HsReduceSumL0Impl": "ReduceSum",
    "HsCompareCommon": "Compare",
    "HsTransDataTo5HDImpl": "TransDataTo5HD",
}

HDR = r'''
// ================= [w571y REPEAT-DIST] 分桶插桩（仅本探针副本） =================
// HsVec(count) 的每个调用点改写为 HsVecOp("<op>", count)，按 (op, count) 记直方图。
// repeat = ceil(count*4 / 256) = ceil(count/64)（fp32，1 repeat = 256 B = 64 fp32）。
#include <map>
#include <string>
struct HsRepDbg {
    std::map<std::string, std::map<long long, long long>> h;
    ~HsRepDbg();
};
inline HsRepDbg& HsRepRef() { static HsRepDbg d; return d; }
static inline void HsVec(long long count);          // 前向声明（真实定义在下方）
static inline void HsVecOp(const char* op, long long count);
inline HsRepDbg::~HsRepDbg() {
    const char* out = std::getenv("HS_REPDIST_FILE");
    if (!out) return;
    FILE* f = std::fopen(out, "w");
    if (!f) return;
    std::fprintf(f, "{\n");
    bool firstop = true;
    for (auto& kv : h) {
        if (!firstop) std::fprintf(f, ",\n");
        firstop = false;
        std::fprintf(f, " \"%s\": {", kv.first.c_str());
        bool firstc = true;
        for (auto& c : kv.second) {
            if (!firstc) std::fprintf(f, ",");
            firstc = false;
            std::fprintf(f, "\"%lld\":%lld", c.first, c.second);
        }
        std::fprintf(f, "}");
    }
    std::fprintf(f, "\n}\n");
    std::fclose(f);
}
// ==============================================================================
'''


def main():
    lines = SRC.read_text(encoding="utf-8").split("\n")
    # 1) 每个 HsVec 调用点的行号 -> 所属函数名（取"它之前最近的一个函数定义行"）
    funcs = []          # (lineno_0based, name)
    for i, ln in enumerate(lines):
        m = FUNC_RE.match(ln)
        if m and m.group(1) not in ("if", "for", "while", "switch", "return"):
            funcs.append((i, m.group(1)))

    def owner(i):
        name = "?"
        for (li, nm) in funcs:
            if li <= i:
                name = nm
            else:
                break
        return ALIAS.get(name, name)

    out = []
    hits = {}
    for i, ln in enumerate(lines):
        s = ln.strip()
        skip = (s.startswith("//") or re.match(r"^.*\bvoid\s+HsVec\s*\(", ln))
        if "HsVec(" in ln and not skip:
            name = owner(i)
            n = ln.count("HsVec(")
            hits[name] = hits.get(name, 0) + n
            ln = ln.replace("HsVec(", 'HsVecOp("%s", ' % name)
        out.append(ln)

    text = "\n".join(out)
    # 在 HsVec 定义之后插入 HsVecOp 的实现（需要 HsVec 已声明）
    anchor = "static inline void HsVec(long long count) {"
    assert anchor in text
    impl = HDR + r'''
static inline void HsVecOp(const char* op, long long count) {
    if (!HsStatsOn()) return;
    HsRepRef().h[op][count] += 1;
    HsVec(count);
}
'''
    text = text.replace(anchor, impl + "\n" + anchor, 1)
    DST.write_text(text, encoding="utf-8")
    for k in sorted(hits):
        print("%-24s %d" % (k, hits[k]))
    print("total call sites:", sum(hits.values()))
    print("wrote", DST, len(text))


if __name__ == "__main__":
    main()
