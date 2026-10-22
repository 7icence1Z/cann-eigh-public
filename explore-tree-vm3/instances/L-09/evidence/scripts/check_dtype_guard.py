#!/usr/bin/env python3
"""L-09 判据扫描：dtype 与 tiling key 一致性 + 防御性断言是否存在。

用法:
  python3 instances/L-09/evidence/scripts/check_dtype_guard.py [--root /home/wzh/go/cannjudge/lstsq]

输出: JSON（stdout）。exit 0 = 三项判据全部有证据且 guard 已存在；
      exit 1 = 判据可取证但当前代码缺防御断言（本项目实际状态）；
      exit 2 = 取证失败（文件缺失）。
"""
import argparse
import json
import os
import re
import sys


def read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError as e:
        return None if not os.path.exists(path) else f"__ERR__{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/wzh/go/cannjudge/lstsq")
    args = ap.parse_args()
    root = args.root

    probe = os.path.join(root, "probe", "_probe_6ad33a6a193e507d8ea10577.json")
    host = os.path.join(root, "submit", "code", "op_host", "linalg_lstsq.cpp")
    kern = os.path.join(root, "submit", "code", "op_kernel", "linalg_lstsq.cpp")
    tkey = os.path.join(root, "submit", "code", "op_kernel", "tiling_key_linalg_lstsq.h")

    out = {"vp": "L-09", "checks": {}, "guard_present": {}}

    # 判据1: probe json 是否带 files/host_cpp
    txt = read(probe)
    if txt is None:
        out["checks"]["probe_json"] = {"ok": False, "error": "missing"}
    else:
        try:
            d = json.loads(txt)
            out["checks"]["probe_json"] = {
                "ok": True,
                "has_status_key": "status" in d,
                "has_files_key": "files" in d,
                "n_files": len(d.get("files", [])),
                "top_keys": sorted(d.keys()),
                "source": d.get("source"),
                "variant": d.get("variant"),
                "submission_id": d.get("submission_id"),
            }
        except json.JSONDecodeError as e:
            out["checks"]["probe_json"] = {"ok": False, "error": f"bad json: {e}"}

    # 判据1b/2a: op_host 的 DataType 声明
    h = read(host)
    if not h:
        out["checks"]["op_host"] = {"ok": False, "error": "missing"}
    else:
        decls = re.findall(r"\.DataType\(\{([^}]*)\}\)", h)
        flat = ",".join(decls)
        out["checks"]["op_host"] = {
            "ok": True,
            "n_datatype_decls": len(decls),
            "decls": decls,
            "has_DT_FLOAT": "ge::DT_FLOAT" in flat,
            "has_DT_BF16": "ge::DT_BF16" in flat,
            "sel_param_line": [i + 1 for i, l in enumerate(h.splitlines())
                               if "ASCENDC_TPL_SEL_PARAM" in l],
        }

    # 判据2b: tiling key 声明
    t = read(tkey)
    if not t:
        out["checks"]["tiling_key"] = {"ok": False, "error": "missing"}
    else:
        dt_decl = re.search(r"ASCENDC_TPL_DATATYPE_DECL\([^,]+,\s*([^)]*)\)", t)
        dt_sel = re.search(r"ASCENDC_TPL_DATATYPE_SEL\([^,]+,\s*([^)]*)\)", t)
        out["checks"]["tiling_key"] = {
            "ok": True,
            "decl_values": [v.strip() for v in dt_decl.group(1).split(",")] if dt_decl else None,
            "sel_values": [v.strip() for v in dt_sel.group(1).split(",")] if dt_sel else None,
            "only_float": bool(dt_sel) and "C_DT_BF16" not in dt_sel.group(1),
        }

    # 判据3: 防御性断言是否存在
    guard_host = bool(h) and bool(
        re.search(r"dtype_A\s*!=\s*ge::DT_FLOAT", h)
        or re.search(r"GetDataType\(\)\s*!=\s*ge::DT_FLOAT", h)
    )
    guard_host_status = bool(h) and "GRAPH_FAILED" in h and "dtype" in h
    guard_kernel = bool(read(kern)) and bool(
        re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*DT_A\s*\)", read(kern))
        or re.search(r"static_assert\s*\(std::is_same", read(kern))
    )
    out["guard_present"] = {
        "host_dtype_check": guard_host,
        "host_non_success_return": guard_host_status,
        "kernel_compile_time_sizeof_assert": guard_kernel,
        "verdict": "PRESENT" if (guard_host and guard_kernel) else "MISSING",
    }

    print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if out["guard_present"]["verdict"] == "PRESENT" else 1


if __name__ == "__main__":
    sys.exit(main())
