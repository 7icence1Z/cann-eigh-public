"""hostsim 新原语单测：Brcb / Gather / Transpose / TransDataTo5HD

方法：numpy **独立**算出真值（逐 bit，按 uint32 位型比较），C++ 侧只调用
tools/hostsim/kernel_operator.h 的替身实现。参考实现与替身实现没有任何共享代码。

覆盖：
  * 特殊值：±0、±inf、NaN（多种 payload）、denormal、3.4e38、随机位型
  * 非对齐长度 / 非 2 的幂 repeat 数 / repeat=0 / 尾部（count 不是 64 的倍数）
  * stride 参数：dstBlkStride=0（官方：按 1 处理）、dstBlkStride>1、dstRepStride 跳写
  * TransDataTo5HD：raw / uint64 张量 / LocalTensor 数组三种重载 + pad 16/56/64/72 + n=15/16/48/50/64
  * 必须 abort 的失败路径：fp32 Transpose、地址非 32B 对齐、UB 越界、Gather 越界

用法：
  py -3 test_prims.py            # 全量
  py -3 test_prims.py -v         # 打印每个 case
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SENTINEL = np.float32(1.2345e30)
SENTINEL_BITS = int(np.float32(1.2345e30).view(np.uint32))

VERBOSE = "-v" in sys.argv
RESULTS: list[tuple[str, bool, str]] = []


def _find_gxx() -> str:
    env = __import__("os").environ.get("CXX")
    if env:
        return env
    found = shutil.which("g++")
    return found if found else r"C:\mingw64\bin\g++.exe"


def build() -> Path:
    exe = HERE / ".cache" / "test_prims.exe"
    exe.parent.mkdir(exist_ok=True)
    src = HERE / "test_prims.cpp"
    if exe.exists() and exe.stat().st_mtime >= max(
        src.stat().st_mtime, (HERE / "kernel_operator.h").stat().st_mtime
    ):
        return exe
    cmd = [_find_gxx(), "-O2", "-std=c++17", "-w", "-pthread",
           "-I", str(HERE), str(src), "-o", str(exe), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit("编译失败:\n" + (r.stderr or r.stdout)[:4000])
    return exe


def bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a).view(np.uint32)


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    if ok:
        if VERBOSE:
            print("  PASS %-46s %s" % (name, detail))
    else:
        print("  FAIL %-46s %s" % (name, detail))


def run(exe: Path, args: list[str], tmp: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(exe)] + args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", cwd=str(tmp))


# --------------------------------------------------------------------------- Brcb
def spec_bits(n: int, seed: int) -> np.ndarray:
    """生成 n 个 float32 的位型：含 ±0 / ±inf / NaN(多 payload) / 极值 / denormal / 随机位型。"""
    rng = np.random.default_rng(seed)
    pool = np.array(
        [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000,
         0x7F800001, 0x7FBFFFFF, 0x00000001, 0x80000001, 0x007FFFFF, 0x7F7FFFFF,
         0xFF7FFFFF, 0x3F800000, 0xBF800000, 0x4B000000],
        dtype=np.uint32,
    )
    idx = rng.integers(0, pool.size, size=n)
    out = pool[idx].copy()
    rand_pos = rng.random(n) < 0.35
    out[rand_pos] = rng.integers(0, 2**32, size=int(rand_pos.sum()), dtype=np.uint32)
    return out.astype(np.uint32)


def test_brcb(exe: Path, tmp: Path) -> None:
    print("[Brcb]")
    combos = [(1, 8), (1, 1), (2, 16), (0, 8), (1, 0), (4, 32)]
    reps = [0, 1, 2, 3, 7, 8, 17, 255]
    for bi, (bs, rs) in enumerate(combos):
        for rep in reps:
            eff = bs if bs != 0 else 1
            nblk = (rep - 1) * rs + 7 * eff + 1 if rep > 0 else 0
            inF = max(8 * rep, 8)
            outF = max(nblk * 8, 8)
            if (inF + outF) * 4 > 160000:
                continue          # 超出仿真器 UB 上限（196608 B）的组合跳过
            src = spec_bits(inF, seed=1000 * bi + rep)
            src.tofile(tmp / "brcb_in.bin")
            r = run(exe, ["brcb", str(inF), str(outF), str(rep), str(bs), str(rs),
                          "brcb_in.bin", "brcb_out.bin"], tmp)
            name = "Brcb rep=%d blkStride=%d repStride=%d" % (rep, bs, rs)
            if r.returncode != 0:
                record(name, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-300:]))
                continue
            got = np.fromfile(tmp / "brcb_out.bin", dtype=np.uint32)
            # ---- numpy 独立参考 ----
            exp = np.full(outF, SENTINEL_BITS, dtype=np.uint32)
            for i in range(rep):
                for j in range(8):
                    blk = i * rs + j * eff
                    exp[blk * 8:(blk + 1) * 8] = src[i * 8 + j]
            ok = np.array_equal(got, exp)
            bad = int(np.count_nonzero(got != exp)) if not ok else 0
            record(name, ok, "" if ok else "%d 个元素位型不符" % bad)


# --------------------------------------------------------------------------- Gather
def test_gather(exe: Path, tmp: Path) -> None:
    print("[Gather / count 形态]")
    cases = [
        (64, 1, 0, 0),     # 1 个元素，base=0
        (64, 8, 0, 0),
        (64, 63, 0, 0),    # 不是 64 的倍数
        (64, 64, 0, 0),
        (64, 65, 0, 0),    # 跨 repeat
        (64, 130, 0, 0),
        (64, 64, 0, 32),   # base 非 0（字节）
        (64, 60, 0, 128),
        (8, 8, 0, 0),
    ]
    for srcF, count, _unused, base in cases:
        rng = np.random.default_rng(7000 + count + base)
        src = spec_bits(srcF, seed=4242)
        baseElem = base // 4
        idx_elems = rng.integers(0, srcF - baseElem, size=count)
        idx = (idx_elems * 4).astype(np.uint32)          # 单位：字节
        src.tofile(tmp / "g_src.bin")
        idx.tofile(tmp / "g_idx.bin")
        r = run(exe, ["gather", str(srcF), str(max(srcF, count)), str(count), str(base),
                      "g_src.bin", "g_idx.bin", "g_out.bin"], tmp)
        name = "Gather count=%d base=%d" % (count, base)
        if r.returncode != 0:
            record(name, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-300:]))
            continue
        got = np.fromfile(tmp / "g_out.bin", dtype=np.uint32)
        exp = np.full(max(srcF, count), SENTINEL_BITS, dtype=np.uint32)
        for i in range(count):
            e = (base + int(idx[i])) // 4
            exp[i] = src[e]
        ok = np.array_equal(got, exp)
        record(name, ok, "" if ok else "%d 个元素位型不符" % int(np.count_nonzero(got != exp)))


# --------------------------------------------------------------------------- Transpose
def test_transpose(exe: Path, tmp: Path) -> None:
    print("[Transpose 16×16（uint16_t）]")
    for seed in range(3):
        rng = np.random.default_rng(900 + seed)
        src = rng.integers(0, 65536, size=256, dtype=np.uint16)
        if seed == 0:
            src = np.arange(256, dtype=np.uint16)
        src.tofile(tmp / "t_in.bin")
        r = run(exe, ["transpose16", "t_in.bin", "t_out.bin"], tmp)
        if r.returncode != 0:
            record("Transpose seed=%d" % seed, False, (r.stderr or "")[-300:])
            continue
        got = np.fromfile(tmp / "t_out.bin", dtype=np.uint16)
        exp = src.reshape(16, 16).T.reshape(-1)          # numpy 独立参考
        ok = np.array_equal(got, exp)
        record("Transpose seed=%d" % seed, ok, "" if ok else "转置结果不符")


# --------------------------------------------------------------------------- TransDataTo5HD
def _td5hd_case(exe: Path, tmp: Path, nrows: int, pad: int, rep: int, rg: int,
                overload: str, label: str) -> None:
    """对 (rg*16 行 × rep*8 列) 的源区域做转置；参考 = numpy 的 .T。"""
    rng = np.random.default_rng(31337 + nrows * 7 + pad)
    src = spec_bits(nrows * pad, seed=555).reshape(nrows, pad)
    src.tofile(tmp / "x_in.bin")
    r = run(exe, ["td5hd", str(nrows), str(pad), str(0), str(0), str(rep), "1", str(pad),
                  "x_in.bin", "x_out.bin", overload, str(rg)], tmp)
    if r.returncode != 0:
        record(label, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-400:]))
        return
    got = np.fromfile(tmp / "x_out.bin", dtype=np.uint32).reshape(nrows, pad)
    sub = src[:rg * 16, :rep * 8]
    exp = np.full((nrows, pad), SENTINEL_BITS, dtype=np.uint32)
    exp[:rep * 8, :rg * 16] = sub.T                       # numpy 独立参考
    ok = np.array_equal(got, exp)
    record(label, ok, "" if ok else "%d 个元素位型不符" % int(np.count_nonzero(got != exp)))


def test_td5hd(exe: Path, tmp: Path) -> None:
    print("[TransDataTo5HD — 单 tile / 三种重载]")
    _td5hd_case(exe, tmp, 16, 16, 1, 1, "raw", "td5hd 单 tile 16x8  pad=16")
    _td5hd_case(exe, tmp, 64, 64, 1, 1, "raw", "td5hd 单 tile 16x8  pad=64")
    _td5hd_case(exe, tmp, 64, 72, 1, 1, "raw", "td5hd 单 tile 16x8  pad=72")
    _td5hd_case(exe, tmp, 64, 56, 1, 1, "raw", "td5hd 单 tile 16x8  pad=56")
    _td5hd_case(exe, tmp, 64, 64, 8, 4, "raw", "td5hd 全 64x64（4 行组 ×8 repeat）")
    _td5hd_case(exe, tmp, 64, 72, 8, 4, "raw", "td5hd 全 64x64 pad=72")
    _td5hd_case(exe, tmp, 64, 64, 8, 4, "tensor", "td5hd 同上（uint64 张量重载）")
    _td5hd_case(exe, tmp, 64, 64, 8, 4, "list", "td5hd 同上（LocalTensor 数组重载）")
    _td5hd_case(exe, tmp, 16, 16, 2, 1, "raw", "td5hd 16x16 pad=16")


def test_td5hd_matrix(exe: Path, tmp: Path) -> None:
    """整矩阵 n×n 转置（PRIMER 第 1 节的配方），n=15/16/48/50/64，方形缓冲 16/48/64/72/80。

    硬件寻址约束：一次「整矩阵转置」要求源缓冲与目的缓冲都是 S×S（S 同时是 16 与 8 的公倍数），
    因为 dst 行数 = repeat*8、dst 列数 = 行组数*16，两者都必须落在缓冲内。
    """
    print("[TransDataTo5HD — 整矩阵 n×n 转置（PRIMER 配方）]")
    plans = [(15, 16), (16, 16), (48, 48), (50, 64), (50, 72), (64, 64), (64, 72), (64, 80)]
    for n, S in plans:
        pad = nrows = S
        rep = pad // 8                       # 每次调用覆盖的列数（8 的倍数）
        rg = nrows // 16                     # 行组数：S 必须是 16 的倍数才能整块转置
        assert rg * 16 >= n, "S 必须 ≥ ceil(n/16)*16"
        # 源：逻辑 n×n 之外（右/下 padding）显式置 0，模拟真实"补零到 16/8 边界"
        src = spec_bits(nrows * pad, seed=n * 31 + pad).reshape(nrows, pad)
        src[n:, :] = 0
        src[:, n:] = 0
        src.tofile(tmp / "m_in.bin")
        r = run(exe, ["td5hd", str(nrows), str(pad), "0", "0", str(rep), "1", str(pad),
                      "m_in.bin", "m_out.bin", "raw", str(rg)], tmp)
        label = "整矩阵转置 n=%d S=%d (%d 行组×%d repeat)" % (n, S, rg, rep)
        if r.returncode != 0:
            record(label, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-400:]))
            continue
        got = np.fromfile(tmp / "m_out.bin", dtype=np.uint32).reshape(nrows, pad)
        # python 侧重复同样的多次调用（每次一个行组），累积出期望值
        exp = np.full((nrows, pad), SENTINEL_BITS, dtype=np.uint32)
        for g in range(rg):
            r0 = g * 16
            block = src[r0:r0 + 16, :rep * 8].T          # 16 行 × rep*8 列 → rep*8 行 × 16 列
            exp[:rep * 8, r0:r0 + 16] = block
        ok_valid = np.array_equal(got[:n, :n], exp[:n, :n])
        ok_all = np.array_equal(got, exp)
        record(label, ok_valid and ok_all,
               "" if (ok_valid and ok_all)
               else ("有效区不符" if not ok_valid else "padding 区不符"))


# --------------------------------------------------------------------------- 失败路径
def test_gather_mask(exe: Path, tmp: Path) -> None:
    """Gather 的 mask（Level 0）形态：前缀掩码，dst 位置 = lane 位置，不压缩。"""
    print("[Gather / mask 形态（前缀掩码）]")
    cases = [
        (64, 64, 1, 8, 64, 0),
        (64, 64, 2, 8, 64, 0),
        (64, 128, 4, 8, 64, 0),
        (64, 128, 4, 16, 64, 0),    # dstRepStride=16 => 每次跳 128 个 float
        (64, 64, 2, 8, 40, 32),     # 部分 lane + base 非 0
        (64, 64, 1, 8, 1, 0),
        (128, 128, 3, 8, 63, 0),
    ]
    for srcF, dstF, rep, dstRep, nLane, base in cases:
        dstF = max(dstF, (rep - 1) * dstRep * 8 + nLane)   # dst 实际摸到的上界
        rng = np.random.default_rng(5150 + rep * 31 + nLane + dstRep)
        src = spec_bits(srcF, seed=616)
        baseElem = base // 4
        idx = (rng.integers(0, srcF - baseElem, size=rep * 64) * 4).astype(np.uint32)
        src.tofile(tmp / "gm_src.bin")
        idx.tofile(tmp / "gm_idx.bin")
        r = run(exe, ["gather_mask", str(srcF), str(dstF), str(rep), str(dstRep), str(nLane),
                      str(base), "gm_src.bin", "gm_idx.bin"], tmp)
        name = "Gather(mask) rep=%d dstRep=%d lanes=%d base=%d" % (rep, dstRep, nLane, base)
        if r.returncode != 0:
            record(name, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-300:]))
            continue
        got = np.fromfile(tmp / "g_out.bin", dtype=np.uint32)
        exp = np.full(dstF, SENTINEL_BITS, dtype=np.uint32)
        for rr in range(rep):
            for j in range(nLane):
                e = (base + int(idx[rr * 64 + j])) // 4
                exp[rr * dstRep * 8 + j] = src[e]
        ok = np.array_equal(got, exp)
        record(name, ok, "" if ok else "%d 个元素位型不符" % int(np.count_nonzero(got != exp)))


def test_api_forms(exe: Path, tmp: Path) -> None:
    """编译期兼容性：真机上可能写的每一种调用写法都要能编过并跑通。"""
    print("[调用形态（与真机 API 写法一致）]")
    r = run(exe, ["api_forms"], tmp)
    ok = r.returncode == 0 and "API_FORMS_OK" in (r.stdout or "")
    record("api_forms: Brcb{1,8}/TransDataTo5HD 三重重载/Gather count+mask+mask[]/Transpose", ok,
           "" if ok else "rc=%d %s" % (r.returncode, (r.stderr or "")[-400:]))


def test_primer(exe: Path, tmp: Path) -> None:
    """PRIMER.md 里的三段代码（test_prims.cpp 里逐字放了一份）：必须可复制粘贴且结果逐 bit 正确。"""
    print("[PRIMER 片段（转置 / Brcb 铺行 / Gather 挑元素）]")

    # (1) fp32 n×n 转置：n=15/16/50/64 × srcStride=16/56/64/72
    #     源 rows×srcStride（多 8 float slack），目标 rows×rows（方形 R×R tile）
    for n, pad in [(15, 16), (16, 16), (16, 64), (50, 56), (50, 64), (50, 72), (64, 64), (64, 72)]:
        rows = ((n + 15) // 16) * 16
        assert pad % 8 == 0, (n, pad)
        rng = np.random.default_rng(900 + n * 7 + pad)
        src = spec_bits(rows * pad, seed=n * 131 + pad).reshape(rows, pad)
        src[n:, :] = 0                      # 逻辑 n×n 之外补零（真机上随便，只要不越界）
        src[:, n:] = 0
        src.tofile(tmp / "p_in.bin")
        r = run(exe, ["primer", "transpose", str(n), str(pad), str(rows),
                      "p_in.bin", "p_out.bin"], tmp)
        label = "primer 转置 n=%d srcStride=%d (rows=%d, %d 次调用)" % (n, pad, rows, rows // 16)
        if r.returncode != 0:
            record(label, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-300:]))
            continue
        got = np.fromfile(tmp / "p_out.bin", dtype=np.uint32).reshape(rows, rows)
        ok = np.array_equal(got[:n, :n], src[:n, :n].T)   # 左上 n×n = 转置结果
        record(label, ok, "" if ok else "有效区不符")

    # (2) Brcb：把长度 m 的 v 铺成 m×L 的每行常数矩阵
    for m, L in [(64, 64), (64, 56), (8, 72), (64, 8)]:
        assert m % 8 == 0 and L % 8 == 0
        rng = np.random.default_rng(1900 + m + L)
        v = spec_bits(m, seed=m * 17 + L)
        v.tofile(tmp / "pb_v.bin")
        r = run(exe, ["primer", "brcb", str(m), str(L), "pb_v.bin", "pb_M.bin"], tmp)
        label = "primer Brcb 铺行 m=%d L=%d" % (m, L)
        if r.returncode != 0:
            record(label, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-300:]))
            continue
        got = np.fromfile(tmp / "pb_M.bin", dtype=np.uint32).reshape(m, L)
        exp = np.repeat(v.view(np.float32).reshape(m, 1), L, axis=1).view(np.uint32)
        ok = np.array_equal(got, exp)
        record(label, ok, "" if ok else "%d 个元素不符" % int(np.count_nonzero(got != exp)))

    # (3) Gather：按字节偏移挑元素
    for n in [15, 50, 64]:
        rng = np.random.default_rng(2900 + n)
        src = spec_bits(64, seed=n * 23)
        pick = rng.integers(0, 64, size=n)
        (pick * 4).astype(np.uint32).tofile(tmp / "pg_idx.bin")
        src.tofile(tmp / "pg_src.bin")
        r = run(exe, ["primer", "gather", str(n), "pg_src.bin", "pg_idx.bin", "pg_out.bin"], tmp)
        label = "primer Gather 挑 %d 个元素" % n
        if r.returncode != 0:
            record(label, False, "rc=%d %s" % (r.returncode, (r.stderr or "")[-300:]))
            continue
        got = np.fromfile(tmp / "pg_out.bin", dtype=np.uint32)
        exp = src[pick]
        ok = np.array_equal(got, exp)
        record(label, ok, "" if ok else "位型不符")


def test_failures(exe: Path, tmp: Path) -> None:
    print("[必须 abort 的失败路径]")
    for op, label in [
        ("fail_transpose_f32", "Transpose<float> 必须报错（真机只支持 16bit）"),
        ("fail_td5hd_misalign", "TransDataTo5HD 地址非 32B 对齐必须报错"),
        ("fail_td5hd_oob", "TransDataTo5HD 地址越界必须报错"),
        ("fail_td5hd_dup_dst", "TransDataTo5HD 同一指令内目的地址重复必须报错（真机 n=50 RE）"),
        ("fail_gather_oob", "Gather 偏移越界必须报错"),
        ("fail_gather_mask_nonprefix", "Gather 非前缀掩码必须报错（语义未定义）"),
    ]:
        r = run(exe, [op], tmp)
        hit = r.returncode != 0 and "[HOSTSIM]" in (r.stderr or "") and "NO_ABORT" not in (r.stdout or "")
        record(label, hit, "" if hit else "没有 abort（rc=%d）" % r.returncode)


# --------------------------------------------------------------------------- 成本模型
def cost_model() -> None:
    print("\n=== 代价模型（真机，按 8.7 ns/条向量指令 与 19.2 ns/次标量访问 标定）===")
    ns_vec, ns_scalar, epr = 8.7, 19.2, 64      # 8.7 ns/向量指令；19.2 ns/标量；fp32 每 repeat 64 lane
    rows = []

    def add(name, instrs, note):
        rows.append((name, instrs, instrs * ns_vec, note))

    # Brcb：一个 repeat 写 8 个 DataBlock = 256B，恰等于一条 256B 向量指令
    add("Brcb 填满 m 行 × L 列常行矩阵（L=pad=64, m=64）",
        (64 // 8) * (64 // 8), "(L/8) 次调用 × (m/8) repeat")
    add("Brcb（cartesian 全填 64×64 fp32）", (64 * 64) // 64, "总字节 / 256B")
    # Transpose 16×16 half：一次 = 512B → 约 2 条 256B 指令
    add("Transpose（16×16，仅 16bit）", 2, "512B / 256B")
    # TransDataTo5HD：一个 repeat 搬 512B
    add("TransDataTo5HD 单 repeat（16×8 fp32）", 2, "512B / 256B")
    add("TransDataTo5HD 整 64×64 转置（4 行组 × 8 repeat = 32 repeat）", 64, "32 repeat × 2 条")
    add("TransDataTo5HD 整 50×50 转置（4 行组 × 7 repeat = 28 repeat）", 56, "28 repeat × 2 条")
    add("Gather n=64 一列（64 个元素）", 1, "1 条 vgather（64 lane）")
    add("Gather n=64 列符号（64 元素 × 1 次）", 1, "1 条")
    print("  %-56s %7s %10s  %s" % ("原语/用法", "指令数", "≈时间", "假设"))
    for name, instrs, t, note in rows:
        print("  %-56s %7d %8.2f us  %s" % (name, instrs, t / 1000.0, note))
    print("\n  对照：n=64 的 8 192 次标量转置（段3）= %.1f us" % (8192 * ns_scalar / 1000.0))
    print("        第 1 名与我们相差的 22 871 次标量 = %.1f us"
          % (22871 * ns_scalar / 1000.0))


def main() -> int:
    exe = build()
    tmp = Path(tempfile.mkdtemp(prefix="w490_"))
    try:
        test_brcb(exe, tmp)
        test_gather(exe, tmp)
        test_gather_mask(exe, tmp)
        test_transpose(exe, tmp)
        test_td5hd(exe, tmp)
        test_td5hd_matrix(exe, tmp)
        test_api_forms(exe, tmp)
        test_primer(exe, tmp)
        test_failures(exe, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print("\n合计: %d/%d PASS" % (npass, len(RESULTS)))
    for name, ok, detail in RESULTS:
        if not ok:
            print("  FAILED: %s  %s" % (name, detail))
    cost_model()
    return 0 if npass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
