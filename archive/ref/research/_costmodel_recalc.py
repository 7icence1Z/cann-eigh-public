# -*- coding: utf-8 -*-
"""
W571y_OFFICIAL_COSTMODEL_RECALC : 用华为官方两张成本模型表把 n=200 的指令序列跑一遍。

只读输入（不做任何修改）：
  A) D:\\cann2026\\ref\\research\\_ptoisatmpx\\include\\pto\\costmodel\\a2a3\\cce_costmodel\\cce_cycle_profiles.csv
  B) D:\\cann2026\\ref\\research\\_ptoisatmpx\\include\\pto\\costmodel\\a2a3\\formula_costmodel\\formula_params.csv
  C) D:\\cann2026\\work\\w646\\pkgB1\\op_kernel\\linalg_eigh.cpp   (md5 b86cd8ebb3b0f99c0c34ebd1340d87e1, 6519 行)

模型语义 = cce_costmodel_core.hpp 的逐字实现：
    cycles = slope(dtype) * effectiveRepeat + (streamStart ? startup(dtype) : 0.0)
    streamStart = IsPipeQueueEmpty(PIPE_V)   # 上次 sync 之后的第一条向量指令
    effectiveRepeat: count-mode (repeat==0 且 set_mask_count) => ceil(count*elemBytes / 256)
                     否则 => 字面 repeat
    RoundPositiveCycles: 四舍五入取整, <=0 归 0
    pipe_barrier(PIPE_V) 且向量队列非空 => +kVectorDrainCycles(16)
    set_flag / wait_flag => 各 1 拍（官方 Stub 口径，不是 353）

运行： python3 _costmodel_recalc.py
"""

import csv
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
CCE_CSV = os.path.join(HERE, "_ptoisatmpx", "include", "pto", "costmodel", "a2a3",
                       "cce_costmodel", "cce_cycle_profiles.csv")
FRM_CSV = os.path.join(HERE, "_ptoisatmpx", "include", "pto", "costmodel", "a2a3",
                       "formula_costmodel", "formula_params.csv")

# ---------------------------------------------------------------- 实测对照点
N = 200
PAD = 200                     # M1DSmPad(200) = ceil(200/8)*8 = 200
MEAS_CYCLES = 22_498_488      # [实测] 仿真计数 + 榜面反解
MEAS_INSTRS = 287_900         # [实测] 论文式静态计数
PER_INSTR_MEAS = MEAS_CYCLES / MEAS_INSTRS

LANES_F32 = 64                # 1 repeat = 256B = 64 个 fp32
REPEAT_BYTES = 256            # kVectorRepeatBytes
ELEM_BYTES = 4                # fp32

# 官方常量（cce_costmodel_core.hpp / cce_costmodel_sync.hpp）
K_VECTOR_DRAIN = 16           # cce_costmodel_sync.hpp:29
K_COUNTMODE_FLOOR = 16        # core.hpp:172  —— 注意：全仓库 0 个调用点
K_PARTIAL_BLOCK = 6.0         # core.hpp:306  —— 只存在于 EstimatePredicateCompletion

# ---------------------------------------------------------------- 读表
def load_cce():
    """cce_cycle_profiles.csv -> {symbol: dict}"""
    out = {}
    with open(CCE_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sym = row["symbol"]
            def g(k):
                v = (row.get(k) or "").strip()
                return float(v) if v else None
            out[sym] = dict(kind=row["profile_kind"],
                            fp16_startup=g("fp16_startup"), fp16_slope=g("fp16_slope"),
                            fp32_startup=g("fp32_startup"), fp32_slope=g("fp32_slope"),
                            int_startup=g("integer_startup"), int_slope=g("integer_slope"),
                            startup=g("startup"), slope=g("slope"),
                            fill=g("fill"), decay=g("decay"),
                            valid_repeat_max=int(row["valid_repeat_max"]) if (row.get("valid_repeat_max") or "").strip() else 0,
                            serialize=(row.get("serialize_every_call") or "").strip().lower() == "true")
    return out


def load_formula():
    """formula_params.csv -> {(op,dtype): {cols: (slope,bias)}}"""
    out = {}
    with open(FRM_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            op, dt, cols = row["op"], row["dtype"], row["cols"]
            key = (op, dt)
            d = out.setdefault(key, {})
            if cols.strip() == "*":
                d["*"] = (float(row["slope"]), float(row["bias"]))
            else:
                d[int(cols)] = (float(row["slope"]), float(row["bias"]))
    return out


CCE = load_cce()
FRM = load_formula()

# ---------------------------------------------------------------- 官方单指令成本
def round_pos(x):
    return 0 if x <= 0.0 else int(x + 0.5)


REPEAT_OVERRIDE = None


def eff_repeat(count_elems):
    """count-mode 语义（kernel 里 np=200 且 200%64!=0 => 进 count-mask，repeat 参数=0）"""
    if REPEAT_OVERRIDE is not None:
        return REPEAT_OVERRIDE(count_elems)
    return int(math.ceil(count_elems * ELEM_BYTES / float(REPEAT_BYTES)))


def instr_cycles(symbol, count_elems, stream_start, dtype="fp32"):
    """逐字实现 cce_costmodel_core.hpp:256-269 EstimateLinearCycles(repeat, dst, profile)"""
    p = CCE[symbol]
    if p["kind"] == "integer_linear":
        st, sl = p["fp32_startup"], p["fp32_slope"]
    elif p["kind"] == "linear":
        st, sl = p["fp32_startup"], p["fp32_slope"]
    else:                                   # exp_fill（我们没有用到）
        st, sl = p["startup"], p["slope"]
    rep = eff_repeat(count_elems)
    cyc = sl * rep + (st if stream_start else 0.0)
    return round_pos(cyc), rep


# ---------------------------------------------------------------- 指令序列
#  事件类型: ("vec", symbol, count_elems, src_line, phase) | ("sync",) | ("bar",)
#  n=200 走 non-par 分支：parOk=False -> nSub=1 -> parQ=False -> parNb=False
#  故 QL 走 qlVecRot=True 的向量分支(4790-4826)；back-transform 走 4945-4975。

def seq_tridiag():
    """§B Householder 三对角化 :4586-4633（k=0..n-3）"""
    ev = []
    for k in range(0, N - 2):
        m = N - k
        cnt_small = k + 1
        ev.append(("sync", 4607))
        ev.append(("vec", "kVmulsProfile", N, 4608, "B"))
        ev.append(("sync", 4609))
        ev.append(("sync", 4611))
        ev.append(("vec", "kVectorDupProfile", cnt_small, 4612, "B"))
        ev.append(("vec", "kVmulsProfile", N, 4613, "B"))
        for _ in range(m - 2):
            ev.append(("vec", "kVaxpyProfile", N, 4616, "B"))
        ev.append(("sync", 4618))
        ev.append(("sync", 4622))
        ev.append(("vec", "kVmulsProfile", N, 4623, "B"))
        ev.append(("vec", "kVaxpyProfile", N, 4624, "B"))
        ev.append(("vec", "kVectorDupProfile", cnt_small, 4625, "B"))
        ev.append(("sync", 4626))
        for _ in range(2 * (m - 1)):
            ev.append(("vec", "kVaxpyProfile", N, 4627, "B"))
    return ev


def seq_post_and_init():
    """§C 收尾 4641-4642 + §D-init 4750-4752"""
    ev = [("sync", 4640),
          ("vec", "kVmulsProfile", N, 4641, "C"),
          ("vec", "kVmulsProfile", N, 4642, "C"),
          ("sync", 4643),
          # 4645-4651 MTE3 spill（非向量，模型不计）
          ("sync", 4751),
          ("vec", "kVectorDupProfile", N * PAD, 4750, "D0"),   # Duplicate(A,0,n*pad)
          ("sync", 4753)]
    return ev


def seq_ql(n_rot):
    """§D 隐式 QL :4759-4862（qlVecRot=True 分支 4790-4826）
    每个 (t,iter): 1 x Muls(4793) + 每 rotation 4 x vec(4819-4822) + 尾部 1 x Muls(4826)
    整段无 sync => 一个长 stream。

    R (总 rotation 数) 与 I_T ((t,iter) 对数) 都是数据依赖量。二者由同一个隐式 QL 递推决定：
        每轮迭代旋转的步数 ≈ 当前未收缩块长 ≈ t  =>  R ≈ iters_per_t * sum(t) = iters_per_t * 19900
    => 给定 R，自洽的 I_T = R / 19900 * 199。  该式让「4R」项与「2*I_T」项不再互相矛盾。"""
    ev = []
    n_rot = int(round(n_rot))
    sum_t = sum(range(1, N))                       # 19900
    iters = max(1, int(round(n_rot / float(sum_t) * (N - 1))))
    per_iter_rot = [n_rot // iters] * iters
    for i in range(n_rot - sum(per_iter_rot)):
        per_iter_rot[i] += 1
    for r in per_iter_rot:
        ev.append(("vec", "kVmulsProfile", N, 4793, "D"))
        for _ in range(r):
            ev.append(("vec", "kVmulsProfile", N, 4819, "D"))
            ev.append(("vec", "kVaxpyProfile", N, 4820, "D"))
            ev.append(("vec", "kVmulsProfile", N, 4821, "D"))
            ev.append(("vec", "kVaxpyProfile", N, 4822, "D"))
        ev.append(("vec", "kVmulsProfile", N, 4826, "D"))
    return ev


def seq_seg5():
    """§E Seg5 归一化 + 转置 :4491-4504 + M1DSeg5Transpose :4437-4482
    n=200 => m = n/16 = 12, base = 192, w = 8 -> 走 w==8 分支"""
    ev = [("sync", 4490)]
    for _ in range(N):
        ev.append(("vec", "kVmulProfile", N, 4492, "E"))        # Mul
        ev.append(("vec", "kVreducev2Profile", N, 4493, "E"))   # ReduceSum
    ev.append(("sync", 4495))
    ev.append(("sync", 4500))
    for _ in range(N):
        ev.append(("vec", "kVmulsProfile", N, 4502, "E"))       # Muls
    # ---- M1DSeg5Transpose
    m, base, w = N // 16, 16 * (N // 16), N - 16 * (N // 16)
    def rows(n_rows, cols, line):
        # M1DSeg5Rows: rows x Adds(cols)
        for _ in range(n_rows):
            ev.append(("vec", "kVaddsProfile", cols, line, "E"))
    npairs = 0
    for bi in range(m):
        for bj in range(bi, m):
            npairs += 1
            if bi == bj:
                ev.append(("t5hd", 4448, "E")); ev.append(("bar", 4449, "E"))
                rows(16, 16, 4450)
            else:
                ev.append(("t5hd", 4452, "E")); ev.append(("bar", 4453, "E"))
                ev.append(("t5hd", 4454, "E")); ev.append(("bar", 4455, "E"))
                rows(16, 16, 4456)
            ev.append(("bar", 4458, "E"))
    if w == 8:
        for bi in range(m):
            rows(16, 8, 4466)
            ev.append(("t5hd", 4467, "E")); ev.append(("bar", 4468, "E"))
            rows(16, 16, 4469)
            rows(16, 16, 4470)
            ev.append(("bar", 4471, "E"))
            ev.append(("t5hd", 4472, "E")); ev.append(("bar", 4473, "E"))
            rows(16, 8, 4474)
            ev.append(("bar", 4475, "E"))
        rows(8, 8, 4478)
        ev.append(("t5hd", 4479, "E")); ev.append(("bar", 4480, "E"))
        rows(8, 8, 4481)
    return ev, npairs


def seq_backtransform():
    """§F 回代 :4945-4975（parNb=False；按 kN200UbRows=12 分块，但块只影响 MTE2 不影响矢向量）"""
    ev = []
    for k in range(0, N - 2):
        m = N - k
        ev.append(("sync", 4960))
        ev.append(("vec", "kVmulsProfile", N, 4961, "F"))
        for _ in range(m - 2):
            ev.append(("vec", "kVaxpyProfile", N, 4964, "F"))
        ev.append(("sync", 4966))
        for _ in range(m - 1):
            ev.append(("sync", 4969))                     # 每 rr 一次 S_V => 单条一段
            ev.append(("vec", "kVaxpyProfile", N, 4970, "F"))
    ev.append(("sync", 4976))
    return ev


def seq_sort(n_swaps):
    """§sort 选主元交换 :4884-4900（每 swap 3 x Muls，前后各一次 sync）"""
    ev = []
    for _ in range(n_swaps):
        ev.append(("sync", 4894))
        for ln in (4895, 4896, 4897):
            ev.append(("vec", "kVmulsProfile", N, ln, "S"))
        ev.append(("sync", 4898))
    return ev


# ---------------------------------------------------------------- 模拟器
def simulate(events):
    """官方 stream 语义：sync => 队列清空；bar => 若队列非空则 +16 并清空"""
    empty = True
    total = 0.0
    per_op = {}
    per_phase = {}
    n_vec = 0
    sync_cycles = 0
    n_seg = [0]        # 付 startup 的指令数（= 向量段数）
    n_bar_drain = [0]
    n_t5hd = [0]
    per_phase_n = {}
    for e in events:
        if e[0] == "sync":
            empty = True
            sync_cycles += 2          # set_flag(1) + wait_flag(1)
            total += 2
            continue
        if e[0] == "bar":
            if not empty:
                total += K_VECTOR_DRAIN
                per_phase[e[2]] = per_phase.get(e[2], 0) + K_VECTOR_DRAIN
                n_bar_drain[0] += 1
            empty = True
            continue
        if e[0] == "t5hd":
            per_phase[e[2]] = per_phase.get(e[2], 0) + 0   # TransDataTo5HD: 表里没有
            n_t5hd[0] += 1
            empty = False             # 它是 PIPE_V 指令：队列变非空（价 0 但占队列）
            continue
        _, sym, cnt, line, phase = e
        cyc, rep = instr_cycles(sym, cnt, empty)
        if empty:
            n_seg[0] += 1             # 段首 = 付 startup 的那条
        empty = False
        total += cyc
        n_vec += 1
        per_phase_n[phase] = per_phase_n.get(phase, 0) + 1
        per_op[sym] = per_op.get(sym, [0, 0])
        per_op[sym][0] += 1
        per_op[sym][1] += cyc
        per_phase[phase] = per_phase.get(phase, 0) + cyc
    per_phase["_segs"] = n_seg[0]
    per_phase["_bardrain_n"] = n_bar_drain[0]
    per_phase["_t5hd_n"] = n_t5hd[0]
    per_phase["_n"] = per_phase_n
    return total, n_vec, per_op, per_phase, sync_cycles


def count_only(events):
    n = 0
    for e in events:
        if e[0] in ("vec", "t5hd"):
            n += 1
    return n


# ---------------------------------------------------------------- 主计算
def build(n_rot, n_swaps=1174):
    ev = []
    ev += seq_tridiag()
    ev += seq_post_and_init()
    ev += seq_ql(n_rot)
    ev += seq_seg5()[0]
    ev += seq_backtransform()
    ev += seq_sort(n_swaps)
    return ev


def solve_rot_for_target(target_instr):
    """线性求解：I(R) = a + 4R  =>  R* = (target - a)/4"""
    a = count_only(build(0))
    return (target_instr - a) / 4.0, a


def main():
    print("=" * 78)
    print("W571y OFFICIAL COSTMODEL RECALC  (n=200, fp32, A2/A3 cce stub backend)")
    print("=" * 78)
    print(f"官方模型来源: {os.path.relpath(CCE_CSV, HERE)}")
    print(f"              {os.path.relpath(FRM_CSV, HERE)}")
    print(f"cce profiles 条目 = {len(CCE)} ; formula ops = {len(set(k[0] for k in FRM))}"
          f" ; formula 行 = {sum(len(v) for v in FRM.values())}")
    print()

    # ---- §1 表解读
    print("--- §1 表解读 ---")
    kinds = {}
    for s, p in CCE.items():
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    print(f"cce profile_kind 分布: {kinds}")
    for k in ("kVmulsProfile", "kVaxpyProfile", "kVmulProfile",
              "kVreducev2Profile", "kVaddsProfile", "kVectorDupProfile"):
        p = CCE[k]
        print(f"  {k:20s} fp32 startup={p['fp32_startup']:>7} slope={p['fp32_slope']:>7}"
              f"  => r=1:{p['fp32_startup']+p['fp32_slope']:.2f}  r=4:{p['fp32_startup']+4*p['fp32_slope']:.2f}")
    print(f"  vreducev2 r=4 逐字 = -2 + 14*4 = {-2+14*4}")
    print(f"  Gather    r=4 逐字 = 4.965026 + 12.000331*4 = {4.965026+12.000331*4:.2f}")
    fops = sorted(set(k[0] for k in FRM))
    print(f"formula 命名空间 ({len(fops)} 个 op): {fops}")
    print(f"  -> 全是 T* 瓦片级 op；本 kernel 一条都没调用（内核直接用 AscendC::/CCE 内建）")
    print()

    # ---- §2/§3 指令序列 + 逐条成本
    R_doc = 45177.0     # 使 I 命中 287900 的 rotation 数（下面求解验证）
    a0 = count_only(build(0))
    R_solve, a = solve_rot_for_target(MEAS_INSTRS)
    print("--- §2 静态指令数（不含 QL rotation 的数据依赖项）---")
    parts = [("B 三对角化 4586-4633", count_only(seq_tridiag())),
             ("C 收尾 4641-4642", count_only(seq_post_and_init())),
             ("E Seg5+转置 4491-4504/4437-4482", count_only(seq_seg5()[0])),
             ("F 回代 4945-4975", count_only(seq_backtransform())),
             ("S 排序交换 4884-4900", count_only(seq_sort(1174)))]
    for name, c in parts:
        print(f"  {name:38s} = {c:>8,}")
    # Seg5 内部拆解（可复算）
    seg5ev = seq_seg5()[0]
    n_adds = sum(1 for e in seg5ev if e[0] == "vec" and e[1] == "kVaddsProfile")
    n_t5hd = sum(1 for e in seg5ev if e[0] == "t5hd")
    n_bar = sum(1 for e in seg5ev if e[0] == "bar")
    print(f"  Seg5 拆解: Mul {N} + ReduceSum {N} + Muls {N} + Adds {n_adds}"
          f" + TransDataTo5HD {n_t5hd} + PipeBarrier {n_bar}")
    print(f"    (n=200 -> m=n/16={N//16}, base={16*(N//16)}, w={N-16*(N//16)}"
          f" => 走 w==8 分支; 对角 {N//16} 对 / 非对角 {N//16*(N//16-1)//2} 对)")

    # ---- 闭式分解（文档 §2.2/§3.3 引用的手算式，全部在此打印，保证可复算）
    print()
    print("  闭式分解（m = 200-k, k=0..197 => m=3..200）:")
    s_m = sum(range(3, N + 1))                      # 20097
    s_m2 = sum(m - 2 for m in range(3, N + 1))      # 19701
    s_m1 = sum(m - 1 for m in range(3, N + 1))      # 19899
    print(f"    Sigma m        = {s_m:,}")
    print(f"    Sigma (m-2)    = {s_m2:,}            <- :4616 / :4964 的 Axpy 条数")
    print(f"    Sigma (m-1)    = {s_m1:,}            <- :4970 的 Axpy 条数 = 单指令段数")
    print(f"    Sigma 2(m-1)   = {2*s_m1:,}")
    b_closed = 3 * s_m + 2 * 198
    f_closed = 2 * s_m - 2 * 198
    print(f"    B 闭式 3*Sigma m + 2*198 = 3*{s_m:,} + {2*198} = {b_closed:,}   (脚本实得 "
          f"{count_only(seq_tridiag()):,})")
    print(f"    F 闭式 2*Sigma m - 2*198 = 2*{s_m:,} - {2*198} = {f_closed:,}   (脚本实得 "
          f"{count_only(seq_backtransform()):,})")
    fixed = (count_only(seq_tridiag()) + count_only(seq_post_and_init())
             + count_only(seq_seg5()[0]) + count_only(seq_backtransform()))
    sort_n = count_only(seq_sort(1174))
    print(f"    固定项(不含 QL 与排序) = {fixed:,}   (B+C+D0+E+F)")
    print(f"    + 排序 {sort_n:,} => {fixed+sort_n:,}")
    print(f"    实测 {MEAS_INSTRS:,} - {fixed+sort_n:,} = {MEAS_INSTRS-fixed-sort_n:,}"
          f" 由 QL 承担 (4R + 2*I_T, I_T ~ R/100) => R ~ {MEAS_INSTRS-fixed-sort_n:,}/4.02 "
          f"= {(MEAS_INSTRS-fixed-sort_n)/4.02:,.0f}")
    print()
    print(f"  {'小计 (a0)':38s} = {a0:>8,}")
    print(f"  QL 结构: 每 rotation 4 条 + 每 iter 2 条 => I(R) = {a0:,} + 4R (+2*iters)")
    print(f"  命中实测 I=287 900 需要 R = {R_solve:,.0f} rotations")
    print()

    print("--- §3 逐相成本（官方模型，R 取命中值）---")
    tot, nv, per_op, per_phase, syncc = simulate(build(R_solve))
    ph_name = {"B": "B 三对角化", "C": "C 收尾", "D0": "D0 初始化",
               "D": "D QL 旋转", "E": "E Seg5+转置", "F": "F 回代", "S": "S 排序交换"}
    for ph in ("B", "C", "D0", "D", "E", "F", "S"):
        c = per_phase.get(ph, 0)
        n_ph = per_phase["_n"].get(ph, 0)
        print(f"  {ph_name[ph]:14s} {n_ph:>9,} 条  {c:>12,.0f} 拍  ({100*c/tot:5.1f}%)  均 {c/max(n_ph,1):6.2f}")
    print(f"  {'sync(官方 2 拍/对)':14s} {'-':>9}  {syncc:>12,.0f} 拍  ({100*syncc/tot:5.1f}%)")
    print(f"  {'合计':14s} {nv:>9,} 条  {tot:>12,.0f} 拍")
    print()
    print("  按算子:")
    for sym, (cnt, cyc) in sorted(per_op.items(), key=lambda x: -x[1][1]):
        print(f"    {sym:20s} 条数={cnt:>8,} ({100*cnt/nv:5.2f}%)  拍={cyc:>12,.0f}  均={cyc/cnt:6.2f}")
    print(f"  向量指令数(模型口径) = {nv:,}")
    print(f"  向量段数(付 startup 的条数) = {per_phase['_segs']:,}"
          f" ; 平均段长 = {nv/per_phase['_segs']:.2f} 条/段")
    print(f"  PipeBarrier(PIPE_V) 收费次数 = {per_phase['_bardrain_n']:,}"
          f" x 16 = {16*per_phase['_bardrain_n']:,} 拍")
    print(f"  TransDataTo5HD 条数 = {per_phase['_t5hd_n']:,} （两张表都没有该 op => [查不到]，计 0 拍）")
    print()

    # ---- §4 对撞
    print("--- §4 与实测对撞 ---")
    resid = MEAS_CYCLES - tot
    print(f"  实测 T          = {MEAS_CYCLES:>12,} 拍")
    print(f"  官方模型 T_model= {tot:>12,.0f} 拍")
    print(f"  残差 T_meas-T_model = {resid:>12,.0f} 拍  = {100*resid/MEAS_CYCLES:5.2f}% of 实测")
    print(f"  模型覆盖率      = {100*tot/MEAS_CYCLES:5.2f}%")
    print(f"  实测 拍/条      = {PER_INSTR_MEAS:7.2f}")
    print(f"  模型 拍/条      = {tot/nv:7.2f}")
    print(f"  比值            = {PER_INSTR_MEAS/(tot/nv):7.2f} x")
    print(f"  判决: 残差 {100*resid/MEAS_CYCLES:.1f}% >> 50%  => 模型外机制存在")
    print()

    # 分解：若把 V_S 对按 353 拍计
    n_sync_pairs = sum(1 for e in build(R_solve) if e[0] == "sync")
    sync353 = n_sync_pairs * 353
    print(f"  已知模型外项：sync 对数 = {n_sync_pairs:,} ; 若按 353 拍/对 = {sync353:,.0f} 拍"
          f" ({100*sync353/MEAS_CYCLES:.1f}% of 实测)")
    print(f"  模型内 sync 只算了 2 拍/对 = {2*n_sync_pairs:,} 拍 (相差 {353/2:.0f}x)")
    print(f"  扣掉 353 口径 sync 后仍未解释 = {MEAS_CYCLES-tot-sync353:,.0f} 拍"
          f" = {100*(MEAS_CYCLES-tot-sync353)/MEAS_CYCLES:.2f}%")
    # 只用内层单条段（S_V 在 rr 循环内）的 19,899 对，复刻前作口径
    inner = sum(1 for e in build(R_solve) if e[0] == "sync" and e[1] == 4969)
    print(f"  前作口径(只算 rr 循环内 S_V): {inner:,} 对 x 353 = {353*inner:,} 拍"
          f" ({100*353*inner/MEAS_CYCLES:.1f}% of 实测)")
    print(f"  用前作口径扣完仍未解释 = {MEAS_CYCLES-tot-353*inner:,.0f} 拍"
          f" = {100*(MEAS_CYCLES-tot-353*inner)/MEAS_CYCLES:.2f}%")
    print()

    # ---- §5 验证 54+16+6
    print("--- §5 验证 54+16+6 = 76 闭合 ---")
    r = eff_repeat(N)
    v = -2 + 14 * r
    print(f"  ① vreducev2(r={r}) 逐字 = -2+14*{r} = {v}                       [模型] 成立")
    print(f"  ② +count-mask floor 16 : EstimateCountModeFloor() 全仓库出现 1 次(仅定义),"
          f" 调用 0 次 => 不被任何算子收取            [模型] 不成立")
    print(f"     另: 注释明确限定对象为 'Vector ALU ops (vadd/vsub/vmul/vdiv/vmax/vmin/vand/vor)'")
    print(f"  ③ +partial-block 6     : 只存在于 EstimatePredicateCompletion(core.hpp:300-316),"
          f" 仅 vcmpv/vcmpvs 调用")
    print(f"     且触发条件 effectiveRepeat % 4 != 0 ; r={r} -> {r}%4={r%4} => 即便 vcmpv 也不收")
    print(f"     => [模型] 不成立")
    print(f"  ④ 即便三项全成立 = {v}+16+6 = {v+16+6:.1f}，也要除以'该算子占指令总数的比例'：")
    cnt_reduce = 200
    print(f"     n=200 序列里 vreducev2 只有 {cnt_reduce} 条 / {nv:,} 条 = {100*cnt_reduce/nv:.3f}%")
    print(f"     200 条 x 76 拍 = {200*76:,} 拍 = 实测的 {100*200*76/MEAS_CYCLES:.3f}%")
    print(f"  => 闭合不成立（量纲错配：'全体平均拍/条' 不能由一个占 0.07% 的算子的单价给出）")
    print()

    # ---- §6 cols 插值敏感性
    print("--- §6 cols=200 插值敏感性 ---")
    def interp(op, dt, want):
        d = FRM[(op, dt)]
        if want in d:
            return d[want]
        ks = sorted(k for k in d if isinstance(k, int))
        lo = max([k for k in ks if k <= want], default=ks[0])
        hi = min([k for k in ks if k >= want], default=ks[-1])
        if lo == hi:
            return d[lo]
        s0, b0 = d[lo]; s1, b1 = d[hi]
        t = (want - lo) / (hi - lo)
        return s0 + t * (s1 - s0), b0 + t * (b1 - b0)
    for op in ("TROWSUM", "TROWMAX", "TCOLSUM"):
        s, b = interp(op, "fp32", 200)
        c200 = s * 1 * 200 + b          # rows=1
        print(f"  {op} fp32 cols=200 线性插值: slope={s:.4f} bias={b:.2f}"
              f" => rows=1 时 {c200:.1f} 拍 (桶 176:{FRM[(op,'fp32')].get(176)} 208:{FRM[(op,'fp32')].get(208)})")
        print(f"      ±10% 带 = [{0.9*c200:.1f}, {1.1*c200:.1f}]")
    # 用 formula 表替换 200 条 ReduceSum 的影响
    s, b = interp("TROWSUM", "fp32", 200)
    alt = s * 200 + b
    print(f"  若把 200 条 ReduceSum 换成 TROWSUM(cols=200) 口径: 200 x {alt:.1f} = {200*alt:,.0f} 拍")
    alt10 = 200 * 1.1 * alt
    print(f"  最差(+10%): {alt10:,.0f} 拍 ; 相对模型总额影响 = "
          f"{100*(alt10-200*(-2+14*4)-200*6.868)/tot:.2f}%")
    print(f"  => cols 插值 ±10% 对总残差的绝对影响 < 0.2% of 实测 => 判决完全不敏感")
    print()

    # ---- §7 四机制在成本模型下的预测
    print("--- §7 C1/C2/C3/C4 在官方模型下各自预测什么 ---")
    rows = [
        ("C1 TROWSUM bias", 200, 110.1, "该算子单价"),
        ("C2 vreducev2=54", 200, 54.0, "该算子单价"),
        ("C3 count-mask 16/条", nv, 16.0, "全体常数项"),
        ("C4 微操作 3x18=54/条", nv, 54.0, "全体常数项"),
    ]
    for name, k, unit, kind in rows:
        add = k * unit
        print(f"  {name:22s} [{kind}] {k:>8,} 条 x {unit:6.1f} = {add:>12,.0f} 拍"
              f" = 实测 {100*add/MEAS_CYCLES:6.2f}% ; 叠加后模型 {tot+add:>12,.0f}"
              f" => 残差 {100*(MEAS_CYCLES-tot-add)/MEAS_CYCLES:6.2f}%")
    print()

    # ---- 敏感性：repeat 口径
    print("--- 附: repeat 口径敏感性 ---")
    global REPEAT_OVERRIDE
    scen = [
        ("count-mode  effective=ceil(count*4/256)  [200 -> 4]  主口径", None),
        ("normal-mask 字面 repeat=floor(count*4/256)  [200 -> 3]",
         lambda c: max(1, int(c * ELEM_BYTES // REPEAT_BYTES))),
        ("repeat 恒为 1（下界）", lambda c: 1),
    ]
    for name, fn in scen:
        REPEAT_OVERRIDE = fn
        t2, nv2, _, _, _ = simulate(build(R_solve))
        print(f"  {name:56s} 模型 {t2:>12,.0f} 拍 ; 残差 {100*(MEAS_CYCLES-t2)/MEAS_CYCLES:5.2f}%")
    REPEAT_OVERRIDE = None
    print()

    # ---- R 敏感性
    print("--- 附: QL rotation 数 R 的敏感性 ---")
    for R in (0, 20097, 26000, int(R_solve)):
        ev = build(R)
        t3, nv3, _, _, _ = simulate(ev)
        print(f"  R={R:>7,} => I={nv3:>8,} 条 ; 模型 {t3:>12,.0f} 拍 ; "
              f"模型 {t3/nv3:6.2f} 拍/条 ; 残差 {100*(MEAS_CYCLES-t3)/MEAS_CYCLES:5.2f}%")
    print()
    print("=" * 78)


if __name__ == "__main__":
    main()
