#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VP-210 J1 只读审计：ledger 指纹统计 + W17 候选先验风险 + 文件清单。
不写任何仓库文件；输出 JSON 到 stdout。"""
import json, pathlib, collections, hashlib, subprocess, sys
sys.path.insert(0, '/home/wzh/go/verimode3/tools')
import importlib.util
spec = importlib.util.spec_from_file_location('result_fp', '/home/wzh/go/verimode3/tools/result_fp.py')
rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)

LEDGER = pathlib.Path('/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl')
ROOT = pathlib.Path('/home/wzh/go/verimode3')
LSTSQ = pathlib.Path('/home/wzh/go/cannjudge/lstsq')

rows = []
for ln, line in enumerate(LEDGER.read_text(encoding='utf-8').splitlines(), 1):
    if not line.strip():
        continue
    row = json.loads(line)
    prs = [c.get('pr') for c in row.get('cases', []) if isinstance(c, dict)]
    rows.append((ln, row, prs))

n12 = [r for r in rows if len(r[2]) == 12]
fp2var = collections.OrderedDict()
fp2pr = {}
for ln, row, prs in n12:
    f = rf.fp_of(prs)
    v = row.get('variant') or row.get('submission_id') or '?'
    fp2var.setdefault(f, []).append(v)
    fp2pr[f] = rf._norm(prs)

# wave 前缀同源率
def wave_of(v):
    if v.startswith('W13-') or v in ('C-01','C-02','C-03','C-04','C-05','C-06','C-09','C-10','P-01','P-02','P-05'):
        return 'W13及以前'
    for w in ('W14','W15','W16'):
        if v.startswith(w):
            return w
    return 'W8-W12/base'

wave_stats = collections.OrderedDict()
for ln, row, prs in n12:
    v = row.get('variant') or '?'
    w = wave_of(v)
    wave_stats.setdefault(w, {"rows": 0, "unique_fp": set()})
    wave_stats[w]["rows"] += 1
    wave_stats[w]["unique_fp"].add(rf.fp_of(prs))
wave_out = {k: {"rows": v["rows"], "unique_fp": len(v["unique_fp"]),
                "dup_rows": v["rows"] - len(v["unique_fp"])} for k, v in wave_stats.items()}

# 每 wave 内逐行判断是否与"此前任意行"同源
seen = set(); dup_seq = []
for ln, row, prs in n12:
    v = row.get('variant') or '?'
    f = rf.fp_of(prs)
    dup_seq.append((v, f, f in seen))
    seen.add(f)

# W17 候选（VP-201..VP-209 实验 + VP-210 元）
CAND = [
    {"vp": "VP-201", "variant": "W17-V73-colpivot", "family": "pivot", "kind": "real-machine",
     "changes_numeric_path": True, "risk": 0.40,
     "rationale": "列主元改变 QR 的列处理顺序 ⇒ 数值必然变；但 pr 是阈值化逐 case 比例，若 c11 仍落在 0.999583 一档、c2 不变，pr 向量与 V70 逐位相同（7a04…）。历史 103 行中 82 行与旧指纹同源。"},
    {"vp": "VP-202", "variant": "W17-V74-iterrefine", "family": "iterrefine", "kind": "real-machine",
     "changes_numeric_path": True, "risk": 0.35,
     "rationale": "x+=δ 改变解的低位；若 δ 不跨 pr 阈值，输出仍等于 V70 指纹。目录存在，diff 命中 linalg_lstsq.cpp。"},
    {"vp": "VP-203", "variant": "W17-V76-colscale", "family": "colscale", "kind": "real-machine",
     "changes_numeric_path": True, "risk": 0.35,
     "rationale": "列缩放改变 R/C 数值；仅在 pr 阈值附近才改变 pr。目录不存在（NOT_CREATED），按 registry how 的机制评估。"},
    {"vp": "VP-204", "variant": "W17-V77-backsub", "family": "backsub", "kind": "real-machine",
     "changes_numeric_path": True, "risk": 0.55,
     "rationale": "two-float 回代只改最后 1~2 个元素的低位 ⇒ pr 需跨阈值才变；V70 的 c11=0.999583 距 1.0 仅 0.000417，是本候选唯一可能翻转的位点，其余 11 个 case 高度可能不变。目录存在。"},
    {"vp": "VP-205", "variant": "W17-V78-reorth", "family": "reorth", "kind": "real-machine",
     "changes_numeric_path": True, "risk": 0.35,
     "rationale": "两遍投影改变 C 的数值；若正交性改善不跨 pr 阈值，输出与 V70 同源。目录不存在（NOT_CREATED）。"},
    {"vp": "VP-206", "variant": "W17-V206-target", "family": "target-locate", "kind": "zero-quota",
     "changes_numeric_path": False, "risk": 0.0,
     "rationale": "纯本地 f32 复刻，零真机；不产生平台 pr，不参与指纹闸门。"},
    {"vp": "VP-207", "variant": "W17-V79-probe-sideband", "family": "sideband-probe", "kind": "real-machine",
     "changes_numeric_path": False, "risk": 1.0,
     "rationale": "J3 要求 sol 与 V70 逐位相同（探针只改 time）⇒ 预测 pr 必然等于 V70 的 7a042418c8154fbf（已在库）⇒ result_fp 先验闸门必拒。必须走 sideband 特例（见 budget.md）。"},
    {"vp": "VP-208", "variant": "W17-V208-calib", "family": "sideband-calib", "kind": "zero-quota",
     "changes_numeric_path": False, "risk": 0.0,
     "rationale": "零额度台账标定，不产生平台 pr；依赖 VP-207。"},
    {"vp": "VP-209", "variant": "W17-V209-mech-enum", "family": "poison-mechanism", "kind": "zero-quota",
     "changes_numeric_path": False, "risk": 0.0,
     "rationale": "零额度候选枚举，不产生平台 pr；依赖 VP-206。"},
    {"vp": "VP-210", "variant": "W17-V210-meta", "family": "meta", "kind": "zero-quota",
     "changes_numeric_path": False, "risk": 0.0,
     "rationale": "本元任务，零额度，不提交。"},
]

# 变体目录事实
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return {"cmd": cmd, "rc": r.returncode, "out": (r.stdout or '')[-4000:], "err": (r.stderr or '')[-2000:]}

dirs = {}
for c in CAND:
    d = LSTSQ / 'work' / c["variant"]
    if d.exists():
        cpp = d / 'code' / 'op_kernel' / 'linalg_lstsq.cpp'
        dirs[c["variant"]] = {
            "exists": True,
            "cpp_md5": md5(cpp) if cpp.exists() else None,
            "file_count": sum(1 for _ in d.rglob('*') if _.is_file()),
            "has_double": (sh(f"grep -rn '\\bdouble\\b' {d} || true")["out"].strip() != ""),
        }
    else:
        dirs[c["variant"]] = {"exists": False}

base = LSTSQ / 'submit' / 'code'
base_md5 = {str(p.relative_to(base)): md5(p) for p in sorted(base.rglob('*')) if p.is_file()}
v70 = LSTSQ / 'work' / 'W16-V70-normV' / 'code' / 'op_kernel' / 'linalg_lstsq.cpp'

out = {
    "generated_at": __import__('datetime').datetime.now().astimezone().isoformat(),
    "ledger": {
        "path": str(LEDGER),
        "lines": len(rows),
        "rows_with_12_pr": len(n12),
        "unique_fingerprints": len(fp2var),
        "duplicate_rows": len(n12) - len(fp2var),
        "duplicate_rate": round((len(n12) - len(fp2var)) / max(1, len(n12)), 4),
        "unique_variants": len({r[1].get('variant') for r in n12}),
        "wave_stats": wave_out,
        "note_34_baseline": "任务书称 34 个基线指纹；实测按 result_fp.fp_of(6 位定点) 去重为 %d 个唯一指纹（%d 行）。34 可能是基线变体数或旧口径，已在报告中如实标注差异。" % (len(fp2var), len(n12)),
    },
    "fingerprints": [{"fp": f, "variants": vs, "pr": fp2pr[f]} for f, vs in fp2var.items()],
    "v70": {"cpp_md5": md5(v70),
            "fp": rf.fp_of(next(r for r in rows if r[1].get('variant') == 'W16-V70-normV')[2]),
            "pr": rf._norm(next(r for r in rows if r[1].get('variant') == 'W16-V70-normV')[2])},
    "submit_code": {"md5": base_md5, "linalg_lstsq_cpp_md5": base_md5.get('op_kernel/linalg_lstsq.cpp')},
    "candidates": CAND,
    "variant_dirs": dirs,
}
print(json.dumps(out, ensure_ascii=False, indent=1))
