# -*- coding: utf-8 -*-
"""w571y_negctrl / mkinv.py —— 生成 var_E2inv：**判据正确**但三条 Select 极性写反。

背景（本文件要固定的经验事实）：
  平台/替身里 `AscendC::Select(dst, mask, src0, src1, …)` 的语义是
      dst[i] = mask_bit[i] ? src0[i] : src1[i]      （kernel_operator.h:1100-1116）
  代码库里的既有用法与之一致（cann-eigh-w27 .../w486-merged: `Compare(mk,ax,bA,GT)` 之后
   `Select(tB, mk, pRow, bV)` = 取绝对值更大的那一行 ⇒ mask 真取 **src0**）。

  施工图 §3.3.6 :680-682 把三条 Select 记成 `Select(mkZ,·,x0v)` / `Select(mkZ,·,0.0f)`，
  只写了"掩码后取 x0 / +0"，**没钉死参数位**。若照字面直觉写成
      Select(dst, mkZ, dst, x0v)        # 自反：mask 真 → 保留 NaN
  则在退化步上 NaN 会原样穿过 ⇒ 即便判据取自 `Sm[R0]`（G7b 已修）也照样全线 NaN。
  本脚本造的就是这一支，作为"极性"与"判据"两个缺陷的分离对照。

用法：py -3 mkinv.py
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_VAR = HERE / "var_E2ok" / "linalg_eigh.cpp"
DST_DIR = HERE / "var_E2inv"
MD5_EOK = "716ad42d4cc6fb05eb9651856251a70c"

PAIRS = [
    ("if (e2MkZ) { e2ES = x0; }",
     "if (!e2MkZ) { e2ES = x0; }     // 极性写反：mask 真 → 保留 Lane[sBeta]"),
    ("if (e2MkZ) { e2Lead = 0.0f; }",
     "if (!e2MkZ) { e2Lead = 0.0f; }  // 极性写反"),
    ("if (e2MkZ) { e2Tau = 0.0f; }",
     "if (!e2MkZ) { e2Tau = 0.0f; }   // 极性写反"),
]


def main():
    txt = SRC_VAR.read_text(encoding="utf-8")
    got = hashlib.md5(SRC_VAR.read_bytes()).hexdigest()
    if got != MD5_EOK:
        print("[FATAL] %s md5=%s 期望 %s" % (SRC_VAR, got, MD5_EOK))
        return 2
    n = 0
    for old, new in PAIRS:
        c = txt.count(old)
        if c != 1:
            print("[FATAL] 锚点出现 %d 次（要求唯一）: %r" % (c, old))
            return 2
        txt = txt.replace(old, new)
        n += 1
    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst = DST_DIR / "linalg_eigh.cpp"
    dst.write_text(txt, encoding="utf-8", newline="\n")
    ncopy = 0
    for sib in SRC_VAR.parent.iterdir():          # 把 .h 等同伴文件一起搬过来
        if sib.is_file() and sib.suffix != ".cpp":
            (DST_DIR / sib.name).write_bytes(sib.read_bytes())
            ncopy += 1
    b = dst.read_bytes()
    print("[OK] %d 处替换，%d 个同伴头文件 -> %s  %d bytes  md5=%s" %
          (n, ncopy, dst, len(b), hashlib.md5(b).hexdigest()))
    print("     （与 var_E2ok 只差这三个 ! 号，判据同为 Sm[R0]<=0，是干净 A/B）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
