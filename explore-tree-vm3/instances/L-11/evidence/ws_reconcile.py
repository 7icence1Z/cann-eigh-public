#!/usr/bin/env python3
# L-11 workspace 公式对账：host TilingFunc vs kernel mOffEnd
#
# host  (submit/code/op_host/linalg_lstsq.cpp:52-54)
#   mp = alignUp8(m)
#   currentWorkspace[0] = (2*n*mp + 2*k*mp) * batch * sizeof(float) + 1024      [字节]
# kernel(submit/code/op_kernel/linalg_lstsq.cpp:43-48)
#   mMp = alignUp8(m)
#   mOffAT0 = n*mp*batch ; mOffBT = 2*n*mp*batch ; mOffBT0 = 2*n*mp*batch + k*mp*batch
#   mOffEnd = 2*n*mp*batch + 2*k*mp*batch                                        [float 元素]
#   mWs.SetGlobalBuffer(workspace, mOffEnd)
#
# 本脚本：(a) 代数展开两边；(b) 逐 case 数值比较（含 1024 垫与 alignUp8 影响）；
#         (c) 静态上界：kernel 中所有 mWs 写入的最大结束元素偏移 vs mOffEnd。
import json, sys, os

def align_up8(x):                       # kernel alignUp8 / host ((m+7)&~7)，uint 语义
    assert x >= 0
    return (x + 7) & ~7

def host_expr(m, n, k, batch):          # 源码字面语义：size_t 64bit，sizeof(float)=4
    mp = (m + 7) & ~7                   # host: ((size_t)m + 7u) & ~(size_t)7u
    return (2 * n * mp + 2 * k * mp) * batch * 4 + 1024, mp

def kernel_expr(m, n, k, batch):        # 源码字面语义：uint64_t 元素数
    mp = align_up8(m)
    off_at, off_at0 = 0, n * mp * batch
    off_bt = off_at0 + n * mp * batch
    off_bt0 = off_bt + k * mp * batch
    off_end = off_bt0 + k * mp * batch
    assert off_bt == 2 * n * mp * batch and off_end == 2 * n * mp * batch + 2 * k * mp * batch
    return off_end, mp

def max_write_end(m, n, k, batch):
    """kernel 内 mWs 写入的最大结束元素偏移（exclusive）。
    写入点共 4 个基址 × 列循环；每次 DataCopyPad 写 Re 个 float，列内起点 i0 是 8 的倍数，
    最后一块 end = i0+Re = m <= mp。列 c 的跨度 [c*mp, c*mp+mp)。"""
    end, mp = kernel_expr(m, n, k, batch)
    off_at, off_at0 = 0, n * mp * batch
    off_bt = off_at0 + n * mp * batch
    off_bt0 = off_bt + k * mp * batch
    ends = {
        "AT":   off_at + (batch - 1) * n * mp + (n - 1) * mp + m,
        "AT0":  off_at0 + (batch - 1) * n * mp + (n - 1) * mp + m,
        "BT":   off_bt + (batch - 1) * k * mp + (k - 1) * mp + m,
        "BT0":  off_bt0 + (batch - 1) * k * mp + (k - 1) * mp + m,
    }
    return ends, end, mp

cases = []
man = json.load(open("/tmp/vm3-L-11/lstsq/local/ref/manifest.json"))
for c in man["cases"]:
    cases.append((c["name"], c["m"], c["n"], c["k"], c["batch"], c["m"] > c["n"]))
# 边界补充（覆盖 alignUp8 的各种余数、m<n、n=1、k=1、batch>1）
cases += [
    ("X_m1n1k1", 1, 1, 1, 1, False),
    ("X_m7", 7, 7, 1, 1, False),
    ("X_m8", 8, 8, 1, 1, False),
    ("X_m9", 9, 8, 1, 1, True),
    ("X_m15", 15, 8, 1, 1, True),
    ("X_m16", 16, 16, 1, 1, False),
    ("X_m17", 17, 16, 1, 1, True),
    ("X_batch8", 32, 16, 4, 8, True),
    ("X_bigG3a_b3", 768, 384, 4, 3, True),
]

rows, all_eq, all_fit = [], True, True
for name, m, n, k, batch, mn in cases:
    hb, mp_h = host_expr(m, n, k, batch)
    ke, mp_k = kernel_expr(m, n, k, batch)
    kb = ke * 4
    diff = hb - kb
    ends, off_end, mp = max_write_end(m, n, k, batch)
    we = max(ends.values())
    fits = we <= off_end and off_end * 4 <= hb
    all_eq &= (kb == hb - 1024)          # == 无 1024 垫时两边逐字节相等
    all_fit &= fits
    rows.append(dict(name=name, m=m, n=n, k=k, batch=batch, m_gt_n=mn,
                     mp_host=mp_h, mp_kernel=mp_k, mp_equal=(mp_h == mp_k),
                     host_bytes=hb, kernel_mOffEnd=ke, kernel_bytes=kb,
                     diff_bytes=diff, diff_after_pad=hb - 1024 - kb,
                     max_write_end_elems=we, write_end_minus_mOffEnd=we - off_end,
                     fits_both=fits))

print("=== (1) 代数展开 ===")
print("host  (bytes) = (2*n*mp + 2*k*mp)*batch*4 + 1024 = 8*mp*batch*(n+k) + 1024")
print("kernel(bytes) = 4*(2*n*mp*batch + 2*k*mp*batch) = 8*mp*batch*(n+k)")
print("=> 差 = 1024 字节（host 恒多 1024B 垫，与 mp/n/k/batch 无关）")
print()
print("=== (2) 逐 case 数值比较 ===")
hdr = f"{'case':14s} {'m':>4} {'n':>4} {'k':>3} {'b':>2} {'mp':>5} {'host_B':>10} {'mOffEnd':>10} {'kWs_B':>10} {'diff_B':>7} {'pad0_B':>7} {'wrEnd-OffEnd':>12} {'fit':>4}"
print(hdr)
for r in rows:
    print(f"{r['name']:14s} {r['m']:>4} {r['n']:>4} {r['k']:>3} {r['batch']:>2} {r['mp_kernel']:>5} "
          f"{r['host_bytes']:>10} {r['kernel_mOffEnd']:>10} {r['kernel_bytes']:>10} {r['diff_bytes']:>7} "
          f"{r['diff_after_pad']:>7} {r['write_end_minus_mOffEnd']:>12} {str(r['fits_both']):>4}")
print()
print(f"mp_host == mp_kernel for all cases: {all(r['mp_equal'] for r in rows)}")
print(f"host_bytes - 1024 == kernel_bytes (all cases): {all_eq}")
print(f"max_write_end <= mOffEnd and kernel_bytes <= host_bytes (all cases): {all_fit}")
print(f"min(diff_bytes) = {min(r['diff_bytes'] for r in rows)}  (== 1024 => 恒有余量且非负)")

out = dict(conclusion=dict(
        hypothesis="host (2*n*mp+2*k*mp)*batch*4+1024 != kernel mOffEnd => OOB write",
        hypothesis_holds=False,
        identity="host_bytes - 1024 == 4*mOffEnd exactly, for every case",
        min_slack_bytes=min(r["diff_bytes"] for r in rows),
        max_write_end_le_mOffEnd=all(r["write_end_minus_mOffEnd"] <= 0 for r in rows)),
    cases=rows)
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ws_reconcile.json")
json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
print(f"\n[written] {path}")
sys.exit(0 if (all_eq and all_fit) else 1)
