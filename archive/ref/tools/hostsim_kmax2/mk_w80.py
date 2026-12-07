import shutil, sys
from pathlib import Path
sys.path.insert(0,".")
from bench import bench
base = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
dst = base/"w80-fast"
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(base/"_r2k", dst)
p = dst/"linalg_eigh.cpp"
s = p.read_text(encoding="utf-8")
OLD = "if (n > 512) {"
NEW = "if (n > 256) {"
assert OLD in s
s = s.replace(OLD, NEW, 1)
# 更新那行注释
s = s.replace("[w77] 安全版：回溯向量化 + 根层 GEMM 向量化 + 三对角下三角；",
              "[w80] 回溯向量化 + 合并 GEMM 全层向量化(n>=8) + 三对角下三角 + u/v UB 缓存 + matvec/rank-2 f32;")
p.write_text(s, encoding="utf-8")
print("建好 w80-fast（护栏 n<=256）")
CASES = [(1,16,1,0),(2,64,1,1),(3,256,4,0),(4,15,1,0),(5,50,3,0),(6,200,2,1),
         (7,16,1,1),(8,64,1,0),(9,256,4,1),(10,15,1,1),(11,50,3,1),(12,200,2,0)]
print(f"{'tc':>3} {'n':>4} {'b':>2} {'本地(单矩阵)':>12} {'本地(b 串行)':>12} {'设备推算':>9}")
tot_local = 0.0
for idx,n,b,up in CASES:
    t1, ok, m, _ = bench(dst, n, 1, up, reps=3)
    tb, ok2, m2, _ = bench(dst, n, b, up, reps=3)
    dev = t1 * 8.5
    tot_local += tb
    print(f"{idx:>3} {n:>4} {b:>2} {t1*1000:>10.1f}ms {tb*1000:>10.1f}ms {dev*1000:>7.0f}ms")
print(f"本地 b 串行总 {tot_local*1000:.0f} ms；设备按 batch 并行估算总 {sum(bench(dst,n,1,u,reps=1)[0] for _,n,_,u in CASES)*8.5*1000:.0f} ms")
