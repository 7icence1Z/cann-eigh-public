# -*- coding: utf-8 -*-
"""mkprobe.py -- 从 var_orig（pkg_vT 逐字节副本）生成计数探针变体 var_probe。

规矩：
  * 源目录 (work\\w607\\pkg_vT) 只读，本脚本只写 hs_pmgs\\var_probe\\。
  * 每个补丁锚点必须**恰好命中 1 次**，否则直接失败（防止静默打错位置）。
  * 补丁只做两件事：累加计数器、打印。**不改任何数值、不改任何控制流**。
  * 探针只打 MGS 分支 / Normalize 分支的计数与 GM 标量访存计数，
    由后面 pmgs_probe.py 的逐位对拍证明「加了探针，输出不变」。

用法：py -3 mkprobe.py
"""
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "var_orig"
DST = HERE / "var_probe"
FILES = ("linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h")

# ---------------------------------------------------------------- 探针头部
HEAD = r'''
// ================= [W571y POSTMGS PROBE] 只计数，不改逻辑 =================
// 目的：量出 PostMGSAndNormalizeColsGm 的 MGS 分支在 n=256 上到底触发几次。
// 规矩：每个补丁点只做 (a) 计数器自增 (b) 打印；数值与控制流一字不改。
struct W571yPmgs {
    unsigned long long calls, vNaN, mgsCol, mgsK, mgsDot, mgsRenorm, normApp;
    unsigned long long gmRead, gmWrite, normIters;
    unsigned long long devCols[4];      // |normSq-1| 落在 [>5e-5, >1e-6, >1e-7, 其它]
    unsigned int worstDevBits;          // float bit pattern (__atomic has no float)
    long long worstCol;
};
static W571yPmgs g_w571yPmgs;           // 静态零初始化
struct W571yPmgsSnap {
    unsigned long long calls, vNaN, mgsCol, mgsK, mgsDot, mgsRenorm, normApp;
    unsigned long long gmRead, gmWrite, normIters;
    unsigned long long devCols[4];
    float worstDev;
    long long worstCol;
    long long callIdx;
};
#define W571Y_PMGS_ADD(f, k) \
    __atomic_fetch_add(&g_w571yPmgs.f, (unsigned long long)(k), __ATOMIC_RELAXED)
#define W571Y_PMGS_GET(f) __atomic_load_n(&g_w571yPmgs.f, __ATOMIC_RELAXED)

static W571yPmgsSnap W571yPmgsTake() {
    W571yPmgsSnap s;
    s.calls = W571Y_PMGS_GET(calls);
    s.vNaN = W571Y_PMGS_GET(vNaN);
    s.mgsCol = W571Y_PMGS_GET(mgsCol);
    s.mgsK = W571Y_PMGS_GET(mgsK);
    s.mgsDot = W571Y_PMGS_GET(mgsDot);
    s.mgsRenorm = W571Y_PMGS_GET(mgsRenorm);
    s.normApp = W571Y_PMGS_GET(normApp);
    s.gmRead = W571Y_PMGS_GET(gmRead);
    s.gmWrite = W571Y_PMGS_GET(gmWrite);
    s.normIters = W571Y_PMGS_GET(normIters);
    for (int q = 0; q < 4; ++q) s.devCols[q] = W571Y_PMGS_GET(devCols[q]);
    { unsigned int u = __atomic_load_n(&g_w571yPmgs.worstDevBits, __ATOMIC_RELAXED); float f; std::memcpy(&f, &u, 4); s.worstDev = f; }
    s.worstCol = __atomic_load_n(&g_w571yPmgs.worstCol, __ATOMIC_RELAXED);
    s.callIdx = (long long)s.calls;
    return s;
}

static void W571yPmgsNoteDev(float dev, int64_t j) {
    if (!(dev == dev)) return;                     // NaN 单独计（normSq 是 NaN 的分支）
    if (dev > 5e-5f)       W571Y_PMGS_ADD(devCols[0], 1);
    else if (dev > 1e-6f)  W571Y_PMGS_ADD(devCols[1], 1);
    else if (dev > 1e-7f)  W571Y_PMGS_ADD(devCols[2], 1);
    else                   W571Y_PMGS_ADD(devCols[3], 1);
    // worstDev：无锁的"只在更大时写"，blocks=1 时精确；blocks>1 仅诊断用
    unsigned int cu = __atomic_load_n(&g_w571yPmgs.worstDevBits, __ATOMIC_RELAXED);
    float cur; std::memcpy(&cur, &cu, 4);
    if (dev > cur) {
        unsigned int nv; std::memcpy(&nv, &dev, 4);
        __atomic_store_n(&g_w571yPmgs.worstDevBits, nv, __ATOMIC_RELAXED);
        __atomic_store_n(&g_w571yPmgs.worstCol, (long long)j, __ATOMIC_RELAXED);
    }
}

// [判决锁] 编译期注入的 md5 + 运行时由 __FILE__ 重算 FNV：二者对上才说明
//   二进制里编进去的就是 __FILE__ 指的那份源码（防「引号包含回落 SHIM 别的 wrapper」）。
static unsigned long long W571yFnvOf(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return 0;
    unsigned long long h = 1469598103934665603ULL;
    int ch;
    while ((ch = std::fgetc(f)) != EOF) {
        h ^= (unsigned long long)(unsigned char)ch;
        h *= 1099511628211ULL;
    }
    std::fclose(f);
    return h;
}

static void W571yPmgsDump(__gm__ float* q, int64_t n) {
    const char* p = std::getenv("W571Y_DUMP_QM");
    if (p == nullptr) return;
    FILE* f = std::fopen(p, "ab");
    if (f == nullptr) return;
    for (int64_t i = 0; i < n * n; ++i) std::fwrite(&q[i], sizeof(float), 1, f);
    std::fclose(f);
}

static void W571yPmgsReport(const W571yPmgsSnap& s0, int64_t n, const char* tag) {
    const W571yPmgsSnap s1 = W571yPmgsTake();
    std::fprintf(stderr,
        "[PMGS-PROBE] tag=%s call=%lld n=%lld src=%s fnv=%016llx md5=%s | "
        "mgsCol=%llu mgsK=%llu mgsDot=%llu mgsRenorm=%llu | normApp=%llu normIters=%llu | "
        "gmRead=%llu gmWrite=%llu | vNaN=%llu | dev>5e-5:%llu >1e-6:%llu >1e-7:%llu rest:%llu | "
        "worstDev=%.6e @j=%lld\n",
        tag, (long long)(s1.calls - s0.calls), (long long)n, __FILE__,
        W571yFnvOf(__FILE__), W571Y_KMD5,
        (unsigned long long)(s1.mgsCol - s0.mgsCol),
        (unsigned long long)(s1.mgsK - s0.mgsK),
        (unsigned long long)(s1.mgsDot - s0.mgsDot),
        (unsigned long long)(s1.mgsRenorm - s0.mgsRenorm),
        (unsigned long long)(s1.normApp - s0.normApp),
        (unsigned long long)(s1.normIters - s0.normIters),
        (unsigned long long)(s1.gmRead - s0.gmRead),
        (unsigned long long)(s1.gmWrite - s0.gmWrite),
        (unsigned long long)(s1.vNaN - s0.vNaN),
        (unsigned long long)(s1.devCols[0] - s0.devCols[0]),
        (unsigned long long)(s1.devCols[1] - s0.devCols[1]),
        (unsigned long long)(s1.devCols[2] - s0.devCols[2]),
        (unsigned long long)(s1.devCols[3] - s0.devCols[3]),
        s1.worstDev, (long long)s1.worstCol);
    std::fflush(stderr);
}
// ===== 探针头结束 =====

__aicore__ inline float EighKahanNormSqGm(__gm__ float* QoutGm, int64_t n, int64_t j) {'''

PATCHES = [
    # ---------------- P0: 探针头（插在 EighKahanNormSqGm 定义之前）------------
    ("__aicore__ inline float EighKahanNormSqGm(__gm__ float* QoutGm, int64_t n, int64_t j) {",
     HEAD),

    # ---------------- P1: 6439 —— norm pass 的 n 次 GM 标量读 ----------------
    ("""__aicore__ inline float EighKahanNormSqGm(__gm__ float* QoutGm, int64_t n, int64_t j) {
    volatile float s = 0.0f;
    volatile float c = 0.0f;
    for (int64_t i = 0; i < n; ++i) {""",
     """__aicore__ inline float EighKahanNormSqGm(__gm__ float* QoutGm, int64_t n, int64_t j) {
    volatile float s = 0.0f;
    volatile float c = 0.0f;
    W571Y_PMGS_ADD(gmRead, (unsigned long long)n);   /* [probe] :6439 n 次 GM 标量读 */
    for (int64_t i = 0; i < n; ++i) {"""),

    # ---------------- P2: 6490 函数入口 ----------------
    ("""__aicore__ inline void PostMGSAndNormalizeColsGm(__gm__ float* QoutGm, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSqGm(QoutGm, n, j);
        if (normSq != normSq) continue;""",
     """__aicore__ inline void PostMGSAndNormalizeColsGm(__gm__ float* QoutGm, int64_t n) {
    const W571yPmgsSnap w571ySnap = W571yPmgsTake();      /* [probe] 入口快照 */
    W571Y_PMGS_ADD(calls, 1);
    W571yPmgsDump(QoutGm, n);                             /* [probe] 可选：落盘 pre-PostMGS Q */
    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSqGm(QoutGm, n, j);
        if (normSq != normSq) { W571Y_PMGS_ADD(vNaN, 1); continue; }   /* [probe] :6493 */"""),

    # ---------------- P3: 6495 MGS 分支判定 + 6500 内层 k 的 2n 读 ----------------
    ("""        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            for (int64_t k = 0; k < j; ++k) {
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = QoutGm[i * n + k] * QoutGm[i * n + j];""",
     """        W571yPmgsNoteDev(EighAbsF(normSq - 1.0f), j);      /* [probe] :6495 判定量 */
        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            W571Y_PMGS_ADD(mgsCol, 1);                          /* [probe] :6495 分支体入口 */
            for (int64_t k = 0; k < j; ++k) {
                W571Y_PMGS_ADD(mgsK, 1);                        /* [probe] :6496 */
                W571Y_PMGS_ADD(gmRead, 2ull * (unsigned long long)n);  /* [probe] :6500 2n 读 */
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = QoutGm[i * n + k] * QoutGm[i * n + j];"""),

    # ---------------- P4: 6507 校正子循环 ----------------
    ("""                if (EighAbsF(dot) > 1e-5f) {
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        QoutGm[idx] = QoutGm[idx] - dot * QoutGm[i * n + k];""",
     """                if (EighAbsF(dot) > 1e-5f) {
                    W571Y_PMGS_ADD(mgsDot, 1);                  /* [probe] :6507 */
                    W571Y_PMGS_ADD(gmRead, 2ull * (unsigned long long)n);  /* [probe] :6510 2n 读 */
                    W571Y_PMGS_ADD(gmWrite, (unsigned long long)n);        /* [probe] :6510 n 写 */
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        QoutGm[idx] = QoutGm[idx] - dot * QoutGm[i * n + k];"""),

    # ---------------- P5: 6514 MGS 后重算列范数 ----------------
    ("""            normSq = EighKahanNormSqGm(QoutGm, n, j);
        }""",
     """            W571Y_PMGS_ADD(mgsRenorm, 1);                   /* [probe] :6514 */
            normSq = EighKahanNormSqGm(QoutGm, n, j);
        }"""),

    # ---------------- P6: 6517 Normalize 分支 ----------------
    ("""        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {
            float inv = 1.0f / SqrtScalar(normSq);
            inv = inv * (1.5f - 0.5f * normSq * inv * inv);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t idx = i * n + j;
                QoutGm[idx] = QoutGm[idx] * inv;""",
     """        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {
            W571Y_PMGS_ADD(normApp, 1);                         /* [probe] :6517 */
            W571Y_PMGS_ADD(normIters, (unsigned long long)n);   /* [probe] :6520 */
            W571Y_PMGS_ADD(gmRead, (unsigned long long)n);      /* [probe] :6522 n 读 */
            W571Y_PMGS_ADD(gmWrite, (unsigned long long)n);     /* [probe] :6522 n 写 */
            float inv = 1.0f / SqrtScalar(normSq);
            inv = inv * (1.5f - 0.5f * normSq * inv * inv);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t idx = i * n + j;
                QoutGm[idx] = QoutGm[idx] * inv;"""),

    # ---------------- P7: 函数尾声打印 ----------------
    ("""                QoutGm[idx] = QoutGm[idx] * inv;
            }
        }
    }
}""",
     """                QoutGm[idx] = QoutGm[idx] * inv;
            }
        }
    }
    W571yPmgsReport(w571ySnap, n, "pmgs-gm");   /* [probe] 本次调用的增量 */
}"""),

    # ================= 非 Gm 版 PostMGSAndNormalizeCols(:6449) 同款探针 =========
    # 目的：用实测回答「UB 版在 12 格上到底跑不跑」（aLine 覆盖 n<=64 ⇒ 应为死代码）
    ("""__aicore__ inline void PostMGSAndNormalizeCols(LocalTensor<float>& Qout, int64_t n) {

    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSq(Qout, n, j);
        if (normSq != normSq) continue;""",
     """__aicore__ inline void PostMGSAndNormalizeCols(LocalTensor<float>& Qout, int64_t n) {
    const W571yPmgsSnap w571ySnapUb = W571yPmgsTake();     /* [probe] 入口快照 */
    W571Y_PMGS_ADD(calls, 1);
    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSq(Qout, n, j);
        if (normSq != normSq) { W571Y_PMGS_ADD(vNaN, 1); continue; }   /* [probe] :6453 */"""),

    ("""        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            for (int64_t k = 0; k < j; ++k) {
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = Qout.GetValue(i * n + k) * Qout.GetValue(i * n + j);""",
     """        W571yPmgsNoteDev(EighAbsF(normSq - 1.0f), j);      /* [probe] :6456 判定量(UB) */
        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            W571Y_PMGS_ADD(mgsCol, 1);                          /* [probe] :6456 分支体入口(UB) */
            for (int64_t k = 0; k < j; ++k) {
                W571Y_PMGS_ADD(mgsK, 1);
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = Qout.GetValue(i * n + k) * Qout.GetValue(i * n + j);"""),

    ("""                if (EighAbsF(dot) > 1e-5f) {
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        Qout.SetValue(idx, Qout.GetValue(idx) - dot * Qout.GetValue(i * n + k));""",
     """                if (EighAbsF(dot) > 1e-5f) {
                    W571Y_PMGS_ADD(mgsDot, 1);                  /* [probe] :6468(UB) */
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        Qout.SetValue(idx, Qout.GetValue(idx) - dot * Qout.GetValue(i * n + k));"""),

    ("""            normSq = EighKahanNormSq(Qout, n, j);
        }""",
     """            W571Y_PMGS_ADD(mgsRenorm, 1);                   /* [probe] :6475(UB) */
            normSq = EighKahanNormSq(Qout, n, j);
        }"""),

    ("""                Qout.SetValue(idx, Qout.GetValue(idx) * inv);
            }
        }
    }
}""",
     """                Qout.SetValue(idx, Qout.GetValue(idx) * inv);
            }
        }
    }
    W571yPmgsReport(w571ySnapUb, n, "pmgs-ub");   /* [probe] UB 版本次调用增量 */
}"""),
]


def main():
    src = (SRC / "linalg_eigh.cpp").read_text(encoding="utf-8")
    md5 = hashlib.md5((SRC / "linalg_eigh.cpp").read_bytes()).hexdigest()
    fnv = 1469598103934665603
    for b in (SRC / "linalg_eigh.cpp").read_bytes():
        fnv ^= b
        fnv = (fnv * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    print("var_orig linalg_eigh.cpp md5 = %s" % md5)
    print("var_orig linalg_eigh.cpp fnv = %016x" % fnv)
    if md5 != "58dcfc508c1def90dc5311b3d8998aef":
        print("!! 源 md5 与任务书给的 58dcfc508c1def90dc5311b3d8998aef 不符，停止")
        return 1
    txt = src
    for i, (old, new) in enumerate(PATCHES):
        c = txt.count(old)
        if c != 1:
            print("!! 补丁 P%d 锚点命中 %d 次（应 1）：%r" % (i, c, old[:70]))
            return 1
        txt = txt.replace(old, new)
        print("  P%d ok  (%d 字符锚点)" % (i, len(old)))
    # 探针里用到的 md5 由编译期 -DW571Y_KMD5 注入，这里给一个可编译的兜底默认
    txt = txt.replace("#define W571Y_PMGS_ADD(f, k)",
                      "#ifndef W571Y_KMD5\n#define W571Y_KMD5 \"(no -D)\"\n#endif\n"
                      "#define W571Y_PMGS_ADD(f, k)", 1)
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir()
    for f in FILES:
        shutil.copy2(SRC / f, DST / f)
    (DST / "linalg_eigh.cpp").write_text(txt, encoding="utf-8")
    pm = hashlib.md5((DST / "linalg_eigh.cpp").read_bytes()).hexdigest()
    print("var_probe linalg_eigh.cpp md5 = %s  (探针版，非提交版)" % pm)
    print("built %s" % DST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
