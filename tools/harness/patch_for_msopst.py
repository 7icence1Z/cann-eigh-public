#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把一个「算子框架风格」的 eigh kernel 改造成 msopst ascendc_test 能解析的形态。

背景
----
msopst 的真机样例工具只为「朴素 AscendC 样例」设计（`uint8_t*` 参数 + `<<<>>>` 启动 +
`__CCE_KT_TEST__` 包装）。我们的算子是「算子框架」风格（`GM_ADDR` + 自定义 tiling +
OpDef 宿主 + opc 编译）。要用 msopst 跑，必须做四处文本适配 + 一份正确的 json + 一份
正确的 tiling 二进制。

实测确认的硬要求（见 docs/W28-真机打通记录-20261020.md §3.5）
--------------------------------------------------------------
  host:   OpDef(name){         —— 正则 OpDef\\(name\\)\\{(.+) ，中间不能有空格
  kernel: extern "C" 且签名必须单行 —— 正则 extern "C"(.+?)\\n
  kernel: 必须含 __CCE_KT_TEST__
  kernel: 该宏后紧跟 void NAME(uint32_t blockDim, void* stream, <type name>, ...)
          —— 正则 __CCE_KT_TEST__(.+?)\\{ 再 r'stream\\s*,\\s*(.*?)\\s*\\)'
  json:   case_name / format / 整数 shape 全部必填
  json:   条目数 <= kernel 参数数

设计要点
--------
包装函数用**空体**。原因：ascendc_test 只用它来解析参数名（regsubs `stream,(...)</`），
真正被调用的是 kernel 本体（`ICPU_RUN_KF(kernel_func_name, blockDim, param_info)`）。
空体既满足解析，又不会有任何语义风险。

用法
----
    python3 patch_for_msopst.py --src <算子目录> --out <输出目录> --n 200 [--batch 1]

产出
----
    <out>/code/                改好的源码（host + kernel）
    <out>/op.json              ascendc_test 的 -i 输入
    <out>/tiling.bin           40 字节的正确 tiling（生成数据后覆盖用）
    <out>/CHECKLIST.txt        本次做了哪些改动、还剩哪些未验证
"""
import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

# ---- tiling 结构体（linalg_eigh_tiling.h 实测，40 字节，无 padding）--------------
#   off 0  uint32 length      off 4  uint32 batch     off 8  uint32 n
#   off 12 uint32 uplo        off 16 uint32 strideN   off 20 uint32 numBlocks
#   off 24 uint32 maxSweeps   off 28 float  tol       off 32 float  reorthEps
#   off 36 float  reserve0
TILING_BYTES = 40

MAX_SWEEPS = 400
TOL = 1e-7
REORTH_EPS = 1e-4


def gm_tf_slots(n: int) -> int:
    return 6 * n * n + 12 * n + 128


def gm_slice_floats(n: int) -> int:
    raw = 2 * gm_tf_slots(n) + n * n + 127
    return (raw // 128) * 128


def pack_tiling(n: int, batch: int, num_blocks: int, uplo: int = 0) -> bytes:
    b = struct.pack(
        "<7I3f",
        n * n,        # length  = A 的元素总数
        batch,        # batch
        n,            # n
        uplo,         # uplo   0='L'
        n,            # strideN
        num_blocks,   # numBlocks
        MAX_SWEEPS,
        TOL,
        REORTH_EPS,
        0.0,          # reserve0
    )
    assert len(b) == TILING_BYTES, len(b)
    return b


# ---- 文本适配 -----------------------------------------------------------------
RE_KERNEL_ENTRY = re.compile(
    r'(extern\s+"C"\s+)?(__global__\s+__aicore__\s+void\s+(\w+)\s*\((.*?)\)\s*\{)',
    re.S,
)

WRAPPER_FMT = """#ifdef __CCE_KT_TEST__
// msopst 解析用包装：紧贴 __CCE_KT_TEST__，供解析器抓取参数表。
// 空体是刻意的——ascendc_test 只取参数名，真跑的是 {kname} 本体。
void {kname}_kt(uint32_t blockDim, void* unused, void* stream, {params}) {{
    (void)blockDim; (void)unused; (void)stream;
{void_casts}
}}
#endif

"""


def patch_kernel(path: Path, kname: str, params: list) -> list:
    """返回改动说明列表。"""
    raw = path.read_bytes()
    note = []
    # 保留 CRLF 语义：只在内存里操作，最后按原样写回
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")

    m = RE_KERNEL_ENTRY.search(text)
    if not m:
        raise SystemExit(
            "!! 在 %s 里找不到 `__global__ __aicore__ void <name>(...)` 入口" % path
        )
    real_name = m.group(3)
    if real_name != kname:
        note.append("入口名是 %s（不是 %s），包装函数按实际名生成" % (real_name, kname))
        kname = real_name

    params = [p.strip() for p in m.group(4).split(",") if p.strip()]
    note.append("解析到 kernel 参数 %d 个：%s" % (len(params), ", ".join(params)))

    # 1) 签名并成一行 + 补 extern "C"
    joined = "extern \"C\" __global__ __aicore__ void %s(%s) {" % (
        kname,
        ", ".join(params),
    )
    had_extern = bool(m.group(1))
    text = text[: m.start()] + joined + text[m.end():]
    note.append("签名已并成单行" + ("" if had_extern else "，并补上缺失的 extern \"C\""))

    # 2) 把 GM_ADDR 换成 uint8_t*（只换签名那一处，避免动到类内 Init 的声明）
    if "GM_ADDR" in joined:
        text = text.replace(joined, joined.replace("GM_ADDR", "uint8_t*"), 1)
        note.append("签名里的 GM_ADDR 已换成 uint8_t*（语义等价：GM_ADDR 即 __gm__ uint8_t*）")
        joined = joined.replace("GM_ADDR", "uint8_t*")

    # 3) 生成空体包装，插在 kernel 入口之前
    kt_params = []
    void_casts = []
    for p in params:
        toks = p.split()
        # GM_ADDR A  -> ['GM_ADDR','A']；uint8_t* A -> ['uint8_t*','A']
        pname = toks[-1].lstrip("*")
        kt_params.append("uint8_t* %s" % pname)
        void_casts.append("    (void)%s;" % pname)
    wrapper = WRAPPER_FMT.format(
        kname=kname, params=", ".join(kt_params), void_casts="\n".join(void_casts)
    )
    # 先清掉之前可能插入的空守卫，避免重复
    text = re.sub(
        r'#ifdef __CCE_KT_TEST__\n// CPU 域对照入口[^\n]*\n#endif\n\n', "", text
    )
    text = text.replace(joined, wrapper + joined, 1)
    note.append("已插入 __CCE_KT_TEST__ 空体包装 %s_kt(%d 参数)" % (kname, len(params)))

    # 4) 写回，保持原行尾风格
    out = text.replace("\n", "\r\n") if crlf else text
    path.write_bytes(out.encode("utf-8"))
    return note


def patch_host(path: Path) -> list:
    raw = path.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    note = []
    new = re.sub(r"(OpDef\(name\)) \{", r"\1{", text)
    if new != text:
        note.append("host: `OpDef(name) {` -> `OpDef(name){`（正则要求紧贴）")
        text = new
    else:
        note.append("host: `OpDef(name){` 已是紧贴形态，无需改动")
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    return note


def build_json(n: int, batch: int, num_blocks: int, kname: str) -> list:
    """5 个参数全部声明为 input_desc，保证 JSON 顺序 == kernel 参数顺序。

    为什么不是 1 输入 + 2 输出：工具按 inputs 在前、outputs 在后拼接调用参数，
    而 kernel 顺序是 (A, eigenvalues, eigenvectors, workspace, tiling)，
    其中 eigenvalues/eigenvectors 在 OpDef 里是输出。分成两组必然错位。
    全声明为输入后顺序天然正确；代价是不回写结果，但本实验只要 PRINTF 计时。
    """
    ws_floats = gm_slice_floats(n) * batch
    return [
        {
            "case_name": "n%d" % n,
            "op": "LinalgEigh",
            "kernel_name": kname,
            "input_desc": [
                {"name": "A", "format": "ND", "type": "float32", "shape": [n * n]},
                {"name": "eigenvalues", "format": "ND", "type": "float32", "shape": [n]},
                {"name": "eigenvectors", "format": "ND", "type": "float32", "shape": [n * n]},
                {"name": "workspace", "format": "ND", "type": "float32", "shape": [ws_floats]},
                {"name": "tiling", "format": "ND", "type": "float32", "shape": [TILING_BYTES // 4]},
            ],
            "output_desc": [],
        }
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="算子根目录（含 op_host/ 与 op_kernel/）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cores", type=int, default=40, help="numBlocks，910B3 AIV 核数")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    if not (src / "op_kernel").is_dir():
        raise SystemExit("!! %s 下没有 op_kernel/" % src)

    dst = out / "code"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    host_files = sorted((dst / "op_host").glob("*.cpp"))
    kern_files = [p for p in (dst / "op_kernel").glob("*.cpp")]
    if not host_files:
        raise SystemExit("!! 没找到 op_host/*.cpp")
    if not kern_files:
        raise SystemExit("!! 没找到 op_kernel/*.cpp")

    notes = []
    for h in host_files:
        notes += patch_host(h)

    # kernel 入口所在的文件：含 __global__ __aicore__
    kname = "linalg_eigh"
    target = None
    for k in kern_files:
        if "__global__" in k.read_text(encoding="utf-8", errors="ignore"):
            target = k
            break
    if target is None:
        raise SystemExit("!! 没有文件包含 __global__ 入口")

    notes += patch_kernel(target, kname, [])
    # patch_kernel 内部会重新解析参数表，这里回读真实入口名
    text = target.read_text(encoding="utf-8")
    mm = re.search(r'extern "C" __global__ __aicore__ void (\w+)\(', text)
    if mm:
        kname = mm.group(1)

    ops = build_json(args.n, args.batch, args.cores, kname)
    (out / "op.json").write_text(
        json.dumps(ops, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tb = pack_tiling(args.n, args.batch, args.cores)
    (out / "tiling.bin").write_bytes(tb)

    checklist = [
        "=== 本次自动改动 ===",
    ]
    checklist += ["  - " + n for n in notes]
    checklist += [
        "",
        "=== 已生成 ===",
        "  op.json   : %d 条 input_desc，0 条 output_desc（顺序对齐 kernel 参数）" % 5,
        "  tiling.bin: %d 字节  n=%d batch=%d numBlocks=%d" % (
            len(tb), args.n, args.batch, args.cores,
        ),
        "  workspace : %d floats (%.2f MB)" % (
            gm_slice_floats(args.n) * args.batch,
            gm_slice_floats(args.n) * args.batch * 4 / 1e6,
        ),
        "",
        "=== 仍需在真机确认（本文未验证）===",
        "  1. ascendc_test 是否接受 5 条 input_desc / 0 条 output_desc",
        "  2. 生成的 main.cpp 里 kernel 调用是否按 json 顺序传 5 个参数",
        "  3. 生成的数据文件名，以便覆盖 tiling 为 tiling.bin",
        "  4. `<<<>>>` / ICPU_RUN_KF 的启动方式是否与 kernel_func_name 匹配",
        "",
        "=== 若第 1 或 2 条不成立，退路 ===",
        "  - 把 output_desc 恢复成 [eigenvalues, eigenvectors]，并按实际错位重排包装函数参数名",
        "  - 或改走 7C：照 msopst/template/ascendc_snippet.py 自写 driver（kernel 直调）",
    ]
    (out / "CHECKLIST.txt").write_text("\n".join(checklist) + "\n", encoding="utf-8")
    print("\n".join(checklist))
    return 0


if __name__ == "__main__":
    sys.exit(main())
