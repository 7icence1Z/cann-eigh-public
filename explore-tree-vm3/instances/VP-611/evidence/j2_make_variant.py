#!/usr/bin/env python3
"""VP-611 J2：从当前提交基线 submit/code 生成 ISCALE 变体（只加 dsteqr 缩放段）。
用法: python3 j2_make_variant.py <outdir> [f32|lapack]
"""
import sys, pathlib

BASE = pathlib.Path("/home/wzh/go/cannjudge/eigh/submit/code")
out = pathlib.Path(sys.argv[1])
flavor = sys.argv[2] if len(sys.argv) > 2 else "f32"
src = (BASE / "op_kernel/linalg_eigh.cpp").read_text()
orig = src

# ── 1. 常量：dsteqr.f L213–L218（f32 域用于主变体，double 原样用于对照变体）
anchor_c = """    const float SAFMIN  = 1.1754944e-38f;           // FLT_MIN
"""
assert src.count(anchor_c) == 1
if flavor == "f32":
    add_c = anchor_c + """
    // [VP-611] dsteqr.f L213-L218 缩放阈值。kernel 的 TwoFloat.hi 是 f32 ⇒ 与 hi 存储匹配的
    //   f32 域：EPS=2^-23、SAFMIN=FLT_MIN（不沿用 EPS_F=2^-53：那会得 SSFMIN≈8.8e12 误trigger）
    const float EPS_SC  = 1.1920928955078125e-07f;  // 2^-23 (L213)
    const float EPS2SC  = 1.4210854715202004e-14f;  // EPS_SC^2 (L214)
    const float SSFMAX  = SqrtScalar(1.0f / SAFMIN) / 3.0f;  // L217 ≈ 3.0744573e+18
    const float SSFMIN  = SqrtScalar(SAFMIN) / EPS2SC;       // L218 ≈ 7.6293945e-06
"""
else:  # LAPACK 原样 double 域
    add_c = anchor_c + """
    // [VP-611] dsteqr.f L213-L218 原样 double 域常量（SSFMAX=2.2346e153, SSFMIN=3.0255e-123）
    const double EPS_SC  = 2.2204460492503131e-16;   // DLAMCH('E') (L213)
    const double EPS2SC  = 4.9303806576313238e-32;   // (L214)
    const double SSFMAX  = 2.2346346549904327e+153;  // (L217)
    const double SSFMIN  = 3.0254624334760299e-123;  // (L218)
"""
src = src.replace(anchor_c, add_c, 1)

# ── 2. 辅助函数：DLANST('M') + DLASCL('G')（插在 M1DDsteqr 定义之前）
anchor_f = """// ============================================================================
__aicore__ inline void M1DDsteqr(const TfCtx& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ) {
"""
assert src.count(anchor_f) == 1
if flavor == "f32":
    cmp_t, mt_a, mt_b, an_t = "float", "float", "float", "float"
else:
    cmp_t, mt_a, mt_b, an_t = "double", "double", "double", "double"
add_f = """// [VP-611] dsteqr.f L266 DLANST('M')：子块 max(|D(L..LEND)|, |E(L..LEND-1)|)（hi 幅值）
__aicore__ inline %(an)s M1DDlanstMaxV611(const TfCtx& t, int64_t DB, int64_t EB,
                                        int64_t L, int64_t LEND) {
    %(an)s an = 0.0;
    for (int64_t k = L; k <= LEND; ++k) { const float a = tf_abs(tf_get(t, DB + k)); if ((%(an)s)a > an) an = (%(an)s)a; }
    for (int64_t k = L; k <= LEND - 1; ++k) { const float a = tf_abs(tf_get(t, EB + k)); if ((%(an)s)a > an) an = (%(an)s)a; }
    return an;
}
// [VP-611] dsteqr.f L272/L279 DLASCL('G',0,0,CFROM,CTO,...)：A *= CTO/CFROM（two-float 全精度）
__aicore__ inline void M1DDlasclV611(const TfCtx& t, int64_t B, int64_t lo, int64_t hi,
                                     %(a)s CFROM, %(b)s CTO) {
    const TwoFloat cf = tf_mk((float)CFROM), ct = tf_mk((float)CTO);
    for (int64_t k = lo; k <= hi; ++k) tf_set(t, B + k, tf_div(tf_mul(tf_get(t, B + k), ct), cf));
}

""" % {"an": an_t, "a": mt_a, "b": mt_b}
add_f += anchor_f
src = src.replace(anchor_f, add_f, 1)

# ── 3. 正向缩放：插在 30 CONTINUE 的 1×1 早退之后（dsteqr.f L264–L284）
anchor_s = """        if (LEND == L) continue;                       // 1×1 块
"""
assert src.count(anchor_s) == 1
add_s = anchor_s + """        // [VP-611] dsteqr.f L264-L284：ANORM=DLANST('M') → ISCALE=1/2 → 正向 DLASCL(D/E)
        const %(an)s ANORM = M1DDlanstMaxV611(t, DB, EB, L, LEND);
        int64_t ISCALE = 0;
        %(an)s SCFROM = 0.0, SCTO = 0.0;
        if (ANORM == 0.0) continue;                                     // L268-269: GO TO 10
        if (ANORM > SSFMAX) { ISCALE = 1; SCFROM = ANORM; SCTO = (%(an)s)SSFMAX; }        // L270-276
        else if (ANORM < SSFMIN) { ISCALE = 2; SCFROM = ANORM; SCTO = (%(an)s)SSFMIN; }   // L277-283
        if (ISCALE != 0) {
            M1DDlasclV611(t, DB, L, LEND, SCFROM, SCTO);
            M1DDlasclV611(t, EB, L, LEND - 1, SCFROM, SCTO);
        }
""" % {"an": an_t}
src = src.replace(anchor_s, add_s, 1)

# ── 4. 回缩放：插在 QL/QR 两分支之后（dsteqr.f L513–L528, label 140）
anchor_u = """                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L - 1, G);
            }
        }
    }
}
"""
assert src.count(anchor_u) == 1
add_u = """                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L - 1, G);
            }
        }
        // [VP-611] dsteqr.f L513-L528 (140)：撤销缩放（块原始边界 LSV..LENDSV）
        if (ISCALE == 1) {
            M1DDlasclV611(t, DB, LSV, LENDSV, (%(an)s)SSFMAX, ANORM);
            M1DDlasclV611(t, EB, LSV, LENDSV - 1, (%(an)s)SSFMAX, ANORM);
        } else if (ISCALE == 2) {
            M1DDlasclV611(t, DB, LSV, LENDSV, (%(an)s)SSFMIN, ANORM);
            M1DDlasclV611(t, EB, LSV, LENDSV - 1, (%(an)s)SSFMIN, ANORM);
        }
    }
}
""" % {"an": an_t}
src = src.replace(anchor_u, add_u, 1)

# ── 写出 4 文件
(out / "op_kernel").mkdir(parents=True, exist_ok=True)
(out / "op_host").mkdir(parents=True, exist_ok=True)
(out / "op_kernel/linalg_eigh.cpp").write_text(src)
for f in ["op_host/linalg_eigh.cpp", "op_kernel/linalg_eigh_tiling.h",
          "op_kernel/tiling_key_linalg_eigh.h", "op_host/CMakeLists.txt"]:
    # 注意：不得复制 BASE 的 op_kernel/linalg_eigh.cpp（会覆盖补丁版）
    if (BASE / f).exists():
        (out / f).write_text((BASE / f).read_text())
print(f"wrote {out} flavor={flavor} kernel {len(orig)}B -> {len(src)}B, added {src.count(chr(10))-orig.count(chr(10))} lines")
