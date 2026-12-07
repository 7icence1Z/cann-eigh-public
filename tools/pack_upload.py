#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pack_upload.py — 一条命令做出 CANNLab 上机包（可重复、可校验、不靠手工装配）

做什么
  1. 收编「变体目录」→ 组装成 `pkg/code/<变体>/` 的可编译树
     变体目录有两种形态：
       · 完整树（自带 CMakeLists.txt + op_host/ + op_kernel/）→ 原样搬
       · 扁平四件（只有 4 个源文件，没有 CMakeLists.txt）→ 借骨架的 CMakeLists，
         按命名规则落位：`op_host_xxx` → op_host/xxx，其余 → op_kernel/xxx
  2. 放进 `remote_run.sh`（模板）+ `harness/*.sh`（可选）
  3. 跑一遍 static_check 当门禁（有阻断就拒绝打包，除非 --no-gate）
  4. 打成 upload.tar.gz + MANIFEST.txt（含每个文件的 md5 和你要敲的命令）

用法
  # 两个变体一起（eigh 是扁平四件，要借骨架；lstsq 是完整树）
  python tools/pack_upload.py --tag w21-20261020 \
      --variant eigh=cann-eigh/eigh/versions/20261020-clean-noprobe \
      --skeleton eigh=cann-eigh/eigh/best-submit-6of12 \
      --variant lstsq=cann-eigh/lstsq/work/W21-V245-sanitize \
      --sym lstsq=m=512,n=256,k=4,batch=3

  # 只重打 lstsq 一个（改完再传，省流量）
  python tools/pack_upload.py --tag w21b --variant lstsq=cann-eigh/lstsq/work/W21-V245-sanitize \
      --sym lstsq=m=512,n=256,k=4,batch=3

  # 不带 harness、跳过门禁
  python tools/pack_upload.py --tag t1 --variant eigh=... --no-harness --no-gate

产物
  upload/<tag>/upload.tar.gz     ← 传这个
  upload/<tag>/MANIFEST.txt      ← 传的是什么、怎么敲命令、怎么回看
  upload/<tag>/pkg/              ← 组装后的树（本地可查，别改）
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
SRC_EXT = {".cpp", ".h", ".hpp", ".cce", ".cc"}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    """尽量给相对仓库根的短路径；不在仓库里就原样。"""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def is_full_tree(d: Path) -> bool:
    return (d / "CMakeLists.txt").exists() and (d / "op_host").is_dir() and (d / "op_kernel").is_dir()


def place_flat(dst: Path, flat: Path) -> list:
    """扁平四件 → 按命名落位到 op_host/ 与 op_kernel/。"""
    placed = []
    for f in sorted(flat.iterdir()):
        if not f.is_file() or f.suffix not in SRC_EXT:
            continue
        if f.name.startswith("op_host_"):
            sub, name = "op_host", f.name[len("op_host_"):]
        else:
            sub, name = "op_kernel", f.name
        (dst / sub).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dst / sub / name)
        placed.append("%s/%s  <-  %s" % (sub, name, f.name))
    return placed


def normalize_sh(p: Path):
    """Windows 上写的脚本统一成 LF，避免远端 bash 报 $'\\r': command not found。"""
    if p.suffix in (".sh",) and p.exists():
        b = p.read_bytes().replace(b"\r\n", b"\n")
        p.write_bytes(b)
        try:
            p.chmod(0o755)
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="本次上机批次名，如 w21-20261020")
    ap.add_argument("--variant", action="append", default=[], metavar="NAME=DIR",
                    help="变体名=目录（可重复）")
    ap.add_argument("--skeleton", action="append", default=[], metavar="NAME=DIR",
                    help="扁平变体要借的骨架目录（可重复）")
    ap.add_argument("--sym", action="append", default=[], metavar="NAME=K=V,K=V",
                    help="该变体的 tiling 形状，供 static_check 估 UB（可重复）")
    ap.add_argument("--harness", default="", help="额外 harness 目录（默认用 tools/harness）")
    ap.add_argument("--no-harness", action="store_true")
    ap.add_argument("--no-gate", action="store_true", help="跳过 static_check 门禁")
    ap.add_argument("--out", default="", help="输出根目录（默认 <repo>/upload）")
    a = ap.parse_args()

    if not a.variant:
        print("!! 至少给一个 --variant NAME=DIR")
        return 2

    out_root = Path(a.out) if a.out else ROOT / "upload"
    tagdir = out_root / a.tag
    pkg = tagdir / "pkg"
    if tagdir.exists():
        shutil.rmtree(tagdir)
    (pkg / "code").mkdir(parents=True)

    skeletons = {}
    for s in a.skeleton:
        k, _, v = s.partition("=")
        skeletons[k.strip()] = Path(v.strip())
    syms = {}
    for s in a.sym:
        k, _, v = s.partition("=")
        syms[k.strip()] = v.strip()

    manifest = []
    manifest.append("=" * 78)
    manifest.append("上机包 %s" % a.tag)
    manifest.append("=" * 78)

    # ---------- 1) 组装 ----------
    variants = []
    for spec in a.variant:
        name, _, d = spec.partition("=")
        name, d = name.strip(), Path(d.strip())
        if not d.is_dir():
            print("!! 变体目录不存在: %s" % d)
            return 2
        dst = pkg / "code" / name
        full = is_full_tree(d)
        if full:
            shutil.copytree(d, dst)
            # 去掉笔记类文件，只留源码与构建文件
            for junk in dst.glob("NOTE.md"):
                junk.unlink()
            print("[%s] 完整树，原样搬入 (%d 个源文件)" % (name, sum(1 for f in dst.rglob('*') if f.suffix in SRC_EXT)))
            manifest.append("\n[变体 %s] 完整树  <- %s" % (name, rel(d)))
        else:
            sk = skeletons.get(name)
            if not sk or not sk.is_dir():
                print("!! %s 是扁平四件，必须给 --skeleton %s=<骨架目录>" % (name, name))
                return 2
            shutil.copytree(sk, dst)
            for junk in list(dst.glob("NOTE.md")):
                junk.unlink()
            placed = place_flat(dst, d)
            if not placed:
                print("!! %s 里没找到源文件（.cpp/.h）" % d)
                return 2
            # 骨架里没被覆盖的源文件：可能是旧算子的残留，报出来
            got = {(p.parent.name, p.name) for p in dst.rglob("*") if p.suffix in SRC_EXT}
            stale = sorted("%s/%s" % g for g in got)
            print("[%s] 扁平四件 + 骨架 %s：" % (name, sk.name))
            for line in placed:
                print("     " + line)
            manifest.append("\n[变体 %s] 扁平四件 <- %s（骨架 %s）" % (name, rel(d), sk.name))
            for line in placed:
                manifest.append("  " + line)
            manifest.append("  组装后源文件: " + ", ".join(stale))
        # 源文件 md5 快照
        for f in sorted(p for p in dst.rglob("*") if p.is_file()):
            manifest.append("    %-46s %s" % (str(f.relative_to(pkg)), md5(f)))
        variants.append((name, d))

    # ---------- 2) remote_run.sh + harness ----------
    tpl = TOOLS / "templates" / "remote_run.sh"
    if not tpl.exists():
        print("!! 缺模板 %s" % tpl)
        return 2
    shutil.copyfile(tpl, pkg / "remote_run.sh")
    normalize_sh(pkg / "remote_run.sh")
    hs_dir = Path(a.harness) if a.harness else (TOOLS / "harness")
    n_h = 0
    if not a.no_harness and hs_dir.is_dir():
        (pkg / "harness").mkdir(exist_ok=True)
        for h in sorted(hs_dir.glob("*.sh")):
            shutil.copyfile(h, pkg / "harness" / h.name)
            normalize_sh(pkg / "harness" / h.name)
            n_h += 1

    # ---------- 3) 门禁 ----------
    gate_ok = True
    if not a.no_gate:
        sc = TOOLS / "static_check.py"
        if sc.exists():
            print("\n--- static_check 门禁 ---")
            for name, d in variants:
                cmd = [sys.executable, str(sc), "--dir", str(d), "--quiet-pass"]
                if name in syms:
                    cmd += ["--sym", syms[name]]
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if r.returncode != 0:
                    gate_ok = False
                    print("  [%s] ❌ 有阻断项：" % name)
                    for line in (r.stdout or "").splitlines():
                        if "阻断" in line or line.strip().startswith("阻断"):
                            print("     " + line.strip())
                else:
                    print("  [%s] ✅ 通过" % name)
        else:
            print("WARN: 没找到 static_check.py，跳过门禁")
    if not gate_ok:
        print("\n!! 门禁未通过，拒绝打包（要强行打加 --no-gate）")
        return 1

    # ---------- 4) 打包 ----------
    tarpath = tagdir / "upload.tar.gz"
    with tarfile.open(tarpath, "w:gz") as tf:
        for p in sorted(pkg.rglob("*")):
            arc = str(p.relative_to(pkg))
            ti = tf.gettarinfo(str(p), arcname=arc)
            if p.is_file():
                if p.suffix == ".sh":
                    ti.mode = 0o755
                with p.open("rb") as f:
                    tf.addfile(ti, f)

    # ---------- 5) MANIFEST ----------
    manifest.append("\n" + "=" * 78)
    manifest.append("上传：%s  (%.1f KB)" % (tarpath.name, tarpath.stat().st_size / 1024.0))
    manifest.append("=" * 78)
    manifest.append("""
在 CANNLab WebIDE 里（终端逐条粘贴，一次一条）：
  source /home/developer/Ascend/ascend-toolkit/set_env.sh
  mkdir -p /mnt/workspace/{tag} && cd /mnt/workspace/{tag}
  # 把 upload.tar.gz 拖到左侧文件树的 /mnt/workspace/{tag}/ 下（或右键 Upload）
  tar xzf upload.tar.gz
  bash remote_run.sh 2>&1 | tee run.log

看完这一行就知道成不成：
  cat logs/build.summary

下载回来（WebIDE 文件树右键结果文件 → Download）：
  result.tar.gz
放到本地任意位置，然后：
  python tools/analyze_result.py <result.tar.gz 路径>

注意
  · 实例开机即计费，30 分钟空闲自动关机；用完手动关机。
  · /mnt/workspace 关机后仍在，下次可省掉重新上传。
""".format(tag=a.tag))
    (tagdir / "MANIFEST.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print("打包完成")
    print("  上传包   : %s  (%.1f KB)" % (tarpath, tarpath.stat().st_size / 1024.0))
    print("  清单     : %s" % (tagdir / "MANIFEST.txt"))
    print("  变体     : %s" % ", ".join("%s(%d 源文件)" % (n, sum(1 for f in (pkg / 'code' / n).rglob('*') if f.suffix in SRC_EXT)) for n, _ in variants))
    print("  harness  : %d 个" % n_h)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())

