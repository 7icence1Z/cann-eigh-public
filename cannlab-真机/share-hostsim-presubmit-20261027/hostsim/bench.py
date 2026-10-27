# -*- coding: utf-8 -*-
"""bench.py —— 内核净计时（直接重复调用 hostsim 编译产物，排除 Python/编译开销）。

用法（作为库）：
    from bench import bench
    t, ok, msg, out = bench(variant, n, batch, uplo, reps=3)
    #  t = 中位数秒数；out = 输出文件（可用 run.load_out 读回）

用法（命令行）：
    python bench.py <变体目录> <n> <batch> [uplo]
"""
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run as R    # noqa: E402

TMP = Path(tempfile.gettempdir())


def _exe_for(variant, n, batch, uplo, mode, seed):
    """先确保已编译（复用 run.py 的签名缓存），再返回缓存里的 exe 路径。"""
    out = TMP / "bench_warm.bin"
    ok, msg = R.build_and_run(Path(variant), n, batch, uplo, mode, seed, out, blocks=1)
    if not ok:
        return None, msg
    return R.LAST_EXE, ""


def bench(variant, n, batch=1, uplo=0, mode=0, seed=12345, reps=3, tag=""):
    exe, msg = _exe_for(variant, n, batch, uplo, mode, seed)
    if exe is None:
        return None, False, msg, None
    out = TMP / f"bench_{Path(variant).name}_{n}_{batch}_{uplo}_{tag}.bin".replace("-", "_")
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = subprocess.run([str(exe), str(n), str(batch), str(uplo),
                            str(mode), str(seed), str(out), "1"],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        ts.append(time.perf_counter() - t0)
        if r.returncode != 0:
            return None, False, "运行失败:\n" + (r.stderr or r.stdout)[:800], None
    return statistics.median(ts), True, "", out


def _main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 1
    v = sys.argv[1]
    n = int(sys.argv[2])
    b = int(sys.argv[3])
    up = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    t, ok, msg, out = bench(v, n, b, up, reps=reps)
    print(f"{Path(v).name:<22} n={n:<4} b={b:<2} uplo={up}  "
          f"{'编译/运行失败: ' + msg if not ok else f'{t*1000:.1f} ms'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_main())
