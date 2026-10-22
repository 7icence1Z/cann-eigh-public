#!/usr/bin/env python3
"""J2 严格证据：给 CPU 仿真 harness 加 sol dump（不改项目树，全部落 /tmp），
三份变体各跑一次，导出 solution 的原始 float 位模式并逐位比较。

用法: python3 instances/VP-401/scripts/dump_sol.py
产物: instances/VP-401/evidence/sol_{a,b,c}.bin, sol_md5.txt, dump_run.log
"""
import hashlib
import os
import pathlib
import shutil
import subprocess

ROOT = pathlib.Path("/home/wzh/go/verimode3")
EVD = ROOT / "instances/VP-401/evidence"
LSTSQ = pathlib.Path("/home/wzh/go/cannjudge/lstsq")
SRC_HARNESS = LSTSQ / "local/cpu_sim"
DUMP = pathlib.Path("/tmp/vm3-VP-401-dump")
GEN = pathlib.Path("/tmp/vm3-VP-401-dump.sh")
OUT = pathlib.Path("/tmp/vm3-VP-401-dumpout")
LOG = EVD / "dump_run.log"


def prepare() -> None:
    if DUMP.exists():
        shutil.rmtree(DUMP)
    shutil.copytree(SRC_HARNESS, DUMP)
    main = DUMP / "cpu_sim_main.cpp"
    text = main.read_text(encoding="utf-8")
    anchor = ("        std::memcpy(Xf.data(), sGM, Xf.size() * sizeof(float));\n")
    assert anchor in text
    dump_code = (
        anchor
        + "        { const char* dp = std::getenv(\"VM3_SOL_DUMP\");\n"
        + "          if (dp) { FILE* fp = std::fopen(dp, \"wb\");\n"
        + "            if (fp) { std::fwrite(Xf.data(), sizeof(float), Xf.size(), fp); std::fclose(fp); } } }\n"
    )
    main.write_text(text.replace(anchor, dump_code, 1), encoding="utf-8")
    # 生成 harness 副本（只改 HERE / PROJ；KERNEL_SRC、KERNEL_DIR 每次运行时用 sed 换）
    sh = (SRC_HARNESS / "build_and_run_lstsq.sh").read_text(encoding="utf-8")
    sh = sh.replace('HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
                    f'HERE="{DUMP}"', 1)
    sh = sh.replace('PROJ="$(cd "$HERE/../.." && pwd)"', f'PROJ="{LSTSQ}"', 1)
    GEN.write_text(sh, encoding="utf-8")


def run_variant(v: str) -> str:
    var = LSTSQ / f"work/W22-V401-{v}/code"
    sh = GEN.read_text(encoding="utf-8")
    sh = sh.replace('KERNEL_SRC="$PROJ/submit/code/op_kernel/linalg_lstsq.cpp"',
                    f'KERNEL_SRC="{var}/op_kernel/linalg_lstsq.cpp"', 1)
    sh = sh.replace('KERNEL_DIR="$PROJ/submit/code/op_kernel"',
                    f'KERNEL_DIR="{var}/op_kernel"', 1)
    run_sh = pathlib.Path(f"/tmp/vm3-VP-401-dump-{v}.sh")
    run_sh.write_text(sh, encoding="utf-8")
    sol = EVD / f"sol_{v}.bin"
    env = os.environ.copy()
    env.update({"LSTSQ_CPU_SIM_OUT": str(OUT), "VM3_SOL_DUMP": str(sol)})
    p = subprocess.run(["bash", str(run_sh), "--m=32", "--n=16", "--k=4", "--batch=4", "--cores=4"],
                       capture_output=True, text=True, env=env)
    out = (p.stdout or "") + (p.stderr or "")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"===== variant {v} rc={p.returncode} =====\n{out}\n")
    assert p.returncode == 0, out[-2000:]
    assert sol.exists() and sol.stat().st_size > 0, f"no dump for {v}"
    return hashlib.sha256(sol.read_bytes()).hexdigest()


def main() -> int:
    EVD.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        LOG.unlink()
    prepare()
    digests = {}
    for v in ("a", "b", "c"):
        digests[v] = run_variant(v)
        size = (EVD / f"sol_{v}.bin").stat().st_size
        print(f"sol_{v}.bin sha256={digests[v]} size={size}")
    same = len(set(digests.values())) == 1
    (EVD / "sol_md5.txt").write_text(
        "".join(f"sol_{v}.bin sha256={d}\n" for v, d in digests.items())
        + f"bit_identical={str(same).lower()}\n", encoding="utf-8")
    print("bit_identical =", same)
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
