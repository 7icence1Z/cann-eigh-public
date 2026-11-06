# -*- coding: utf-8 -*-
r"""提交前闸门：判题机只上传 4 个文件，任何 include 指向上传集之外的自造头都会真机 fatal error。

判题机上传规则（cannjudge-submit\project_files.py L142-143）：
    tiling_h     : op_kernel/*_tiling.h        （必须恰好 1 个）
    tiling_key_h : op_kernel/tiling_key_*.h    （必须恰好 1 个）
    host_cpp     : op_host/*.cpp               （必须恰好 1 个）
    kernel_cpp   : op_kernel/*.cpp             （必须恰好 1 个）
⇒ eigh_cube_switch.h 这类独立头**永远不会被上传**（SID 6ae6ddd9 的 Compile Error 就是这么来的）。

用法：py -3 work\w540\includecheck.py <包目录>
退出码 0 = 可以提交；1 = 有会在真机上 fatal 的 include。
"""
import os
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# CANN / 框架自带头或系统头，真机上一定存在（与改动前真机通过过的包一致）
FRAMEWORK_PREFIX = (
    "kernel_operator.h", "kernel_tiling/", "lib/", "register/", "tiling/",
    "tiling_api.h", "ascendc/", "basic_api/", "impl/", "utils/",
)


def main(pkg):
    up = {}
    for pat in ("op_kernel/*_tiling.h", "op_kernel/tiling_key_*.h",
                "op_host/*.cpp", "op_kernel/*.cpp"):
        import glob
        hits = sorted(glob.glob(os.path.join(pkg, pat)))
        up[pat] = hits
        print("%-28s %d 个: %s" % (pat, len(hits), [os.path.basename(h) for h in hits]))
        if len(hits) != 1:
            print("  !!! 判题机要求恰好 1 个 !!!")

    uploaded = {os.path.normcase(os.path.abspath(h)) for v in up.values() for h in v}
    bad = 0
    for f in sorted(uploaded):
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            for ln, line in enumerate(fh, 1):
                m = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
                if not m:
                    continue
                inc = m.group(1)
                if inc.startswith(FRAMEWORK_PREFIX):
                    continue
                tgt = os.path.normcase(os.path.abspath(os.path.join(os.path.dirname(f), inc)))
                ok = tgt in uploaded
                print("%s %s:%d  %-42s -> %s" %
                      ("OK  " if ok else "BAD ", os.path.basename(f), ln, inc,
                       "上传集内" if ok else "不在上传集（真机会 fatal error）"))
                if not ok:
                    bad += 1
    print()
    if bad:
        print("!!!!!!!! %d 处 include 会真机 fatal，禁止提交 !!!!!!!!" % bad)
        return 1
    print("闸门通过：所有自造 include 都在上传集内。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else r"D:\cann2026\work\w540\merged"))
