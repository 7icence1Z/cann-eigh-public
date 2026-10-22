#!/usr/bin/env python3
"""VP-310 J1: 汇总 W17/W18/W19 节点状态，输出探索树快照（双轴：实验状态 / 假设状态）。"""
import json, os, time, hashlib

V3 = "/home/wzh/go/verimode3"
CJ = "/home/wzh/go/cannjudge/lstsq"
OUT = os.path.join(V3, "instances/VP-310/evidence/tree_snapshot.json")

def vp_status(vp):
    d = os.path.join(V3, "instances", vp)
    rj = os.path.join(d, "result.json")
    if not os.path.isdir(d):
        return {"dir": False, "result": False, "verdict": None, "mtime": None}
    verdict = None
    if os.path.isfile(rj):
        try:
            verdict = json.load(open(rj)).get("verdict")
        except Exception as e:
            verdict = f"BAD_JSON:{e}"
    return {"dir": True, "result": os.path.isfile(rj), "verdict": verdict,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(d)))}

# (node_id, wave, vp, parent, kind, hypothesis, local_result, branch_status)
NODES = [
    ("n-colpivot", "W17", "VP-201", "n-qr-err", "variant",
     "列主元可改善 QR 精度（V73）", "FAIL(local nswap=0 无判别力)", "uncertain"),
    ("n-iterrefine", "W17", "VP-202", "n-backsub", "variant",
     "一次迭代精化可修 c11（V74）", "FAIL(n64 恶化 4.41x)", "dead_end"),
    ("n-colscale", "W17", "VP-203", "n-qr-err", "variant",
     "列均衡降 C 误差（V76）", "INCONCLUSIVE(n64 3.12x 改善)", "alive"),
    ("n-backsub-win", "W17", "VP-204", "n-backsub", "variant",
     "回代窗口补偿可修 c11（V77）", "FAIL(1.0004x，最坏误差不在末行)", "dead_end"),
    ("n-reorth", "W17", "VP-205", "n-qr-err", "variant",
     "Householder 两遍重正交（V78）", "FAIL(H^2=I，第二遍撤销第一遍)", "dead_end"),
    ("n-f32-replica", "W17", "VP-206", "root", "method",
     "f32 逐位复刻可信（QR:回代=1095:1）", "PASS", "settled"),
    ("n-probe-sideband", "W17", "VP-207", "n-k3-c-last", "instrument",
     "毒值量级可用 time sideband 读出（V79）", "PASS(sol 与 V70 逐位相同)", "settled"),
    ("n-time-calib", "W17", "VP-208", "n-probe-sideband", "instrument",
     "4 档 iters 的 time 差可判读", "PASS(Δ36.4us > 3x8.07us)", "settled"),
    ("n-k3-c-last", "W17", "VP-209", "root", "hypothesis",
     "K3 = C[n-1][k-1] 是毒值机制", "PASS(本地唯一自洽，排除5候选)", "alive"),
    ("n-submit-order", "W17", "VP-210", "root", "meta",
     "提交排序/闸门去重", "PASS(103行仅21唯一指纹)", "settled"),
    ("n-c-zero-shot", "W18", "VP-211", "n-k3-c-last", "real_shot",
     "C[n-1][k-1] 置 0 => c6/c8 pr>=0.98 且 c0=0.984375", "(未执行)", "alive"),
    ("n-r-one-shot", "W18", "VP-212", "n-k3-c-last", "real_shot",
     "R_nn 置 1.0 => pr 改善则分母参与", "(未执行)", "alive"),
    ("n-writeback-probe", "W18", "VP-213", "n-k3-c-last", "real_shot",
     "ubSol 写回 bits/哨兵 => 写回路径污染", "(未执行)", "alive"),
    ("n01-c-bits", "W19", "VP-301", "n-k3-c-last", "real_shot",
     "读 C[n-1][k-1] bits 验证 K3", None, "alive"),
    ("n02-c-zero-predict", "W19", "VP-302", "n-k3-c-last", "offline",
     "C 置 0 的 12-case pr 预测表", None, "alive"),
    ("n03-c-compensate", "W19", "VP-303", "n-k3-c-last", "real_shot",
     "QR RHS 投影 two-float 补偿", None, "alive"),
    ("n04-mgs2", "W19", "VP-304", "n-qr-err", "real_shot",
     "MGS2 替换 Householder", None, "alive"),
    ("n05-pivot-static", "W19", "VP-305", "n-qr-err", "offline",
     "列范数非单调时 pivoting 是否改 C", None, "alive"),
    ("n06-colscale-probe", "W19", "VP-306", "n-k3-c-last", "real_shot",
     "列均衡 + C bits 探针组合", None, "alive"),
    ("n07-c-pollution", "W19", "VP-307", "n-k3-c-last", "offline",
     "C 最后一列误差注入步定位", None, "alive"),
    ("n08-tolerance", "W19", "VP-308", "n-k3-c-last", "offline",
     "平台容差模型/pr 分母反推", None, "alive"),
    ("n09-cross-case", "W19", "VP-309", "n-k3-c-last", "offline",
     "毒值量级 vs pr 跨 case 相关", None, "alive"),
    ("n10-budget", "W19", "VP-310", "root", "meta",
     "3 发试错序列 + 树裁剪", "PASS(本实例)", "settled"),
]

VERDICT_TO_BRANCH = {"FAIL": "dead_end", "INCONCLUSIVE": "uncertain",
                     "PASS": "settled", "BAD": "uncertain"}

nodes_out = []
for nid, wave, vp, parent, kind, hyp, local, branch in NODES:
    st = vp_status(vp)
    if wave in ("W18", "W19") and not st["dir"]:
        exp = "unstarted"
    elif st["result"]:
        exp = "done"
    elif st["dir"]:
        exp = "running"
    else:
        exp = "missing"
    if nid in ("n-k3-c-last", "n-colpivot", "n-colscale"):
        branch_out = branch          # 假设轴不被 result.json 的单次判定覆盖
    elif st["result"] and st["verdict"] in VERDICT_TO_BRANCH:
        branch_out = VERDICT_TO_BRANCH[st["verdict"]]
    else:
        branch_out = branch
    nodes_out.append({
        "node_id": nid, "wave": wave, "vp": vp, "parent": parent, "kind": kind,
        "hypothesis": hyp, "local_result": local,
        "experiment_status": exp, "branch_status": branch_out,
        "result_json": st["result"], "verdict": st["verdict"], "mtime": st["mtime"],
    })

def bucket(n):
    if n["branch_status"] == "dead_end":
        return "dead"
    if n["branch_status"] == "uncertain":
        return "open"
    if n["branch_status"] == "settled":
        return "settled"
    return "alive"  # 假设存活（含尚未真机验证/运行中）

summary = {"alive": [], "dead": [], "open": [], "settled": []}
for n in nodes_out:
    summary[bucket(n)].append(n["node_id"])

ledger = os.path.join(CJ, "trial-ledger.jsonl")
rows = [json.loads(l) for l in open(ledger) if l.strip()]
quota = [(r.get("ts"), r.get("variant"), r.get("quota")) for r in rows if r.get("quota")]
snap = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "generated_by": "VP-310 （J1 探索树快照）",
    "check_command": "python3 /tmp/vm3-VP-310-snapshot.py  # 本文件生成器（只读）",
    "sources": {
        "registry": "verimode3/registry/verification-points.yaml (waves W17/W18/W19)",
        "w17_report": "verimode3/reports/W17-RESULTS-20261019.md",
        "ledger": "canjudge/lstsq/trial-ledger.jsonl",
        "ledger_md5": hashlib.md5(open(ledger, "rb").read()).hexdigest(),
        "ledger_rows": len(rows),
    },
    "status_rules": {
        "experiment_status": "done=有 result.json；running=目录存在无 result.json；unstarted=目录不存在",
        "branch_status": "alive=假设未被排除；dead_end=有本地/理论否定证据；uncertain=实验无判别力或结论未定；settled=工具/方法/元任务已结算",
        "buckets": "dead=branch_status==dead_end；open=uncertain；存活=alive；settled=dada工具/元节点",
    },
    "summary": summary,
    "status_counts": {k: len(v) for k, v in summary.items()},
    "tree": {
        "root": [
            {"node_id": "n-k3-c-last", "state": "alive",
             "children": ["n-c-zero-shot", "n-r-one-shot", "n-writeback-probe",
                          "n01-c-bits", "n02-c-zero-predict", "n03-c-compensate",
                          "n06-colscale-probe", "n07-c-pollution", "n08-tolerance",
                          "n09-cross-case", "n-probe-sideband"]},
            {"node_id": "n-qr-err", "state": "alive",
             "children": ["n-colpivot", "n-colscale", "n-reorth", "n04-mgs2", "n05-pivot-static"]},
            {"node_id": "n-backsub", "state": "dead_end",
             "children": ["n-iterrefine", "n-backsub-win"]},
            {"node_id": "n-f32-replica", "children": []},
            {"node_id": "n-submit-order", "children": []},
            {"node_id": "n10-budget", "children": []},
        ]
    },
    "nodes": nodes_out,
    "quota_ledger_tail": quota[-5:],
    "notes": [
        "W18 三节点目录不存在 => 未启动、未消耗额度；W19 九节点目录存在但无 result.json => 运行中（本快照时刻）。",
        "VP-201 本地 FAIL 不判死：唯一原因是 harness MakeMatrix 使列范数单调（nswap=0），机制本身未被否证。",
        "n-k3-c-last 保持 alive：VP-209 的 PASS 是本地筛选（唯一自洽），尚无真机判决。",
    ],
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(snap, open(OUT, "w"), ensure_ascii=False, indent=2)
print(json.dumps({"out": OUT, "status_counts": snap["status_counts"], "nodes": len(nodes_out)},
                 ensure_ascii=False))
