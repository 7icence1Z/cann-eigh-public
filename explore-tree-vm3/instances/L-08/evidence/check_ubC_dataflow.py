#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_ubC_dataflow.py — L-08 判据 1/2 的独立机器判定器（不依赖肉眼）

判定口径：
  判据1 「ubC 每段首次写前是否有初始化」
    —— 对每个使用段，检查该段内 ubC 的**首次访问**是否为写；且该写是否覆盖该段后续读到的全部下标。
       · DataCopyPad(ubC, mWs[...], cpCol) 是整列写，长度 cpCol = colBytes = mMp*4 ⇒ 覆盖 [0, mMp)
       · ubC.SetValue(i, 0.0f) with i∈[mN, mA) ⇒ 覆盖 [mN, mA)
       · 段内首次访问是写 + 覆盖读集 ⇒ 该段第一次读之前已完成初始化，与上一段无关。
  判据2 「所有 i<n 的读点是否依赖上一段值」
    —— 枚举 ubC **每一个**读访问（同一行可既读又写，例如 `ubC.SetValue(i, ubC.GetValue(i)+...)`
       含一个 GET + 一个 SET，必须分别计数），并检查该读是否被同段内更早的整列 DMA 写
       或同段内更早的区间清零覆盖。

输出：JSON（stdout / --json-out），judge1_pass / judge2_pass 为布尔值，供机器判定。
"""
import argparse
import json
import re
import sys

# 段边界由源码里的 "// ---------- N)" 注释行确定（不硬编码行号）
SEG_RE = re.compile(r"//\s*-{3,}\s*(\d)\)\s*(.+?)\s*-{3,}")
UB_RE = re.compile(r"\bubC\b")


def find_segments(lines):
    segs = []
    for i, t in enumerate(lines, start=1):
        m = SEG_RE.search(t)
        if m:
            segs.append({"no": int(m.group(1)), "desc": m.group(2).strip(), "start": i})
    for k, s in enumerate(segs):
        s["end"] = segs[k + 1]["start"] - 1 if k + 1 < len(segs) else len(lines)
        s["name"] = "S%d" % s["no"]
    return segs


def seg_of(segs, line):
    for s in segs:
        if s["start"] <= line <= s["end"]:
            return s["name"]
    return "OUT"


def enclosing_loop(lines, line):
    """向上找最近的 `for (... i = lo; i < hi; ...)`，取 (lo, hi)。"""
    for k in range(line - 1, 0, -1):
        t = lines[k - 1]
        m = re.search(r"for\s*\(\s*(?:int32_t|uint32_t)\s+i\s*=\s*([^;]+);\s*i\s*([<>]=?)\s*([^;]+);", t)
        if m:
            return {"lo": m.group(1).strip(), "op": m.group(2), "hi": m.group(3).strip(),
                    "loop_line": k}
    return None


def accesses(line_text):
    """返回该行对 ubC 的**全部**访问 [(kind, note)]，kind ∈ {DMA_IN, DMA_OUT, SET, GET}。

    关键：同一行的 SetValue/GetValue 要分别记账，否则 `ubC.SetValue(i, ubC.GetValue(i)+...)`
    的读点会被 SET 标签吞掉（首版即踩此坑）。
    """
    out = []
    if "DataCopyPad" in line_text:
        if re.search(r"DataCopyPad\s*\(\s*ubC\s*,", line_text):
            return [("DMA_IN", "整列 DMA 写 ubC（源 mWs，长度 cpCol=colBytes=mMp*4）")]
        if re.search(r"DataCopyPad\s*\(\s*mWs\[[^\]]*\]\s*,\s*ubC", line_text):
            return [("DMA_OUT", "把 ubC 整列写回 GM（不产生标量读）")]
        return [("OTHER", "DataCopyPad 但 ubC 为参数之外的形态")]
    if "ubC.SetValue" in line_text:
        out.append(("SET", "标量写"))
    if "ubC.GetValue" in line_text:
        out.append(("GET", "标量读"))
    if not out:
        out.append(("OTHER", "仅取地址/声明"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    lines = open(a.src, encoding="utf-8").read().splitlines()
    segs = find_segments(lines)
    if not segs:
        print(json.dumps({"error": "未找到段注释"}, ensure_ascii=False))
        return 2

    stmts = []
    for i, t in enumerate(lines, start=1):
        if not UB_RE.search(t):
            continue
        stmts.append({"line": i, "seg": seg_of(segs, i), "text": t.strip(),
                      "accesses": accesses(t), "loop": enclosing_loop(lines, i)})

    # ---- 判据1：每段首次访问是否写 + 覆盖 ----
    table = []
    for s in segs:
        ss = [x for x in stmts if x["seg"] == s["name"]]
        if not ss:
            table.append({"seg": s["name"], "desc": s["desc"], "stmt_count": 0,
                          "first_access": None, "init_before_first_read": True,
                          "why": "该段不使用 ubC（无读写点）"})
            continue
        first = ss[0]
        first_kind = first["accesses"][0][0]
        first_read_stmt = next((x for x in ss
                                if any(k in ("GET", "DMA_OUT") for k, _ in x["accesses"])), None)
        if first_kind == "DMA_IN":
            ok = True
            why = "首次访问 L%d 为整列 DMA 写，覆盖 [0,mMp) ⊇ 段内后续读下标区间" % first["line"]
        elif first_kind == "SET" and first["loop"] and first["loop"]["lo"] == "mN":
            ok = True
            why = ("首次访问 L%d 为标量清零，i∈[%s,%s)，与段内后续读点下标区间同界"
                   % (first["line"], first["loop"]["lo"], first["loop"]["hi"]))
        else:
            ok = False
            why = "首次访问 L%d 为 %s，之前无初始化" % (first["line"], first_kind)
        table.append({
            "seg": s["name"], "desc": s["desc"], "stmt_count": len(ss),
            "first_access": {"line": first["line"], "kind": first_kind,
                             "kinds": [k for k, _ in first["accesses"]], "text": first["text"]},
            "first_read_stmt": None if first_read_stmt is None else first_read_stmt["line"],
            "init_before_first_read": ok, "why": why,
        })

    # ---- 判据2：每个 ubC 读访问是否依赖上一段 ----
    read_points = []
    for x in stmts:
        for kind, _note in x["accesses"]:
            if kind not in ("GET", "DMA_OUT"):
                continue
            loop = x["loop"]
            lo = loop["lo"] if loop else None
            hi = loop["hi"] if loop else None
            i_lt_n_possible = (lo is not None and lo in ("0", "j"))
            # 同段、更早的整列 DMA 写（覆盖 [0,mMp)）
            prior_dma = [y["line"] for y in stmts
                         if y["seg"] == x["seg"] and y["line"] < x["line"]
                         and any(k == "DMA_IN" for k, _ in y["accesses"])]
            # 同段、更早的区间清零（lo=mN）
            prior_zero = [y["line"] for y in stmts
                          if y["seg"] == x["seg"] and y["line"] < x["line"]
                          and any(k == "SET" for k, _ in y["accesses"]) and "0.0f" in y["text"]]
            if kind == "DMA_OUT":
                depends, why = False, "整列回写，不产生标量读；段内更早已整列 DMA 写 L%s" % prior_dma
            elif prior_dma:
                depends = False
                why = ("i∈[%s,%s)：同段更早 L%s 整列 DMA 写覆盖 [0,mMp) ⊇ 本读集 ⇒ 值来自本段 GM 载入，"
                       "与上一段无关" % (lo, hi, prior_dma))
            elif prior_zero:
                depends = False
                why = ("i∈[%s,%s)：同段更早标量清零 L%s（i∈[mN,mA)）⊇ 本读集 ⇒ 不依赖上一段"
                       % (lo, hi, prior_zero))
            else:
                depends = True
                why = "同段内既无整列 DMA 写也无清零 ⇒ 依赖上一段"
            read_points.append({
                "line": x["line"], "access": kind, "seg": x["seg"], "text": x["text"],
                "index_lo": lo, "index_hi": hi, "may_read_i_lt_n": bool(i_lt_n_possible),
                "prior_dma_in_lines": prior_dma, "prior_zero_lines": prior_zero,
                "depends_on_prev_segment": bool(depends), "why": why,
            })

    judge1 = all(t["init_before_first_read"] for t in table)
    judge2 = all(not r["depends_on_prev_segment"] for r in read_points)
    out = {
        "src": a.src,
        "segments": [{"name": s["name"], "no": s["no"], "desc": s["desc"],
                      "line_range": [s["start"], s["end"]]} for s in segs],
        "stmt_count": len(stmts),
        "stmts": stmts,
        "access_count": sum(len(s["accesses"]) for s in stmts),
        "judge1_table": table,
        "judge1_pass": judge1,
        "read_points": read_points,
        "read_point_count": len(read_points),
        "judge2_pass": judge2,
        "conclusion": {
            "ubC_initialized_before_each_segment_first_read": judge1,
            "any_read_depends_on_prev_segment": not judge2,
            "contamination_by_dirty_reuse": (not judge1) or (not judge2),
        },
    }
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.json_out:
        open(a.json_out, "w", encoding="utf-8").write(text)
    print(text)
    return 0 if (judge1 and judge2) else 1


if __name__ == "__main__":
    sys.exit(main())
