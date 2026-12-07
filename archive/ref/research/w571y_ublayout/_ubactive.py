import io, re
L=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read().split("\n")
# 抓每个 __aicore__ 定义的完整签名（到第一个 '{' 之前）
defs={}
i=0
while i < len(L):
    if L[i].startswith("__aicore__") and "(" in L[i]:
        j=i; sig=[]
        while j < len(L) and "{" not in L[j]:
            sig.append(L[j]); j+=1
        if j < len(L): sig.append(L[j].split("{")[0])
        s=" ".join(sig)
        if not s.strip().endswith(";"):
            m=re.search(r"([A-Za-z_]\w*)\s*\(", s)
            if m: defs[m.group(1)]=(i+1, "LocalTensor" in s, s[:90])
        i=j+1
    else:
        i+=1
print("defs", len(defs), "with LocalTensor:", sum(1 for v in defs.values() if v[1]))
fired = """tf_two_sum tf_quick_two_sum tf_two_prod tf_get tf_add tf_set tf_add_f tf_mul tf_sub tf_mk tf_mul_f tf_div tf_abs2 M1DDsecReduce SqrtScalar tf_abs tf_sqrt M1DDsecChunk3 M1DDsecSum3 tf_copysign M1DDvSubConst tf_neg M1DDlartg M1DDsecConverged dvUpdate M1DDsecMaxIter M1DDlaed4EvalILess M1DDsecChunk1 M1DSteqrVecPad tf_div_f tf_le dvInit M1DDlapy2 M1DDsecSum1 M1DSteqrVecScratch M1DSteqrVecTail M1DDlaed4 M1DDsecZMirror M1DDsecBuildIndex M1DSteqrVecOn M1DDlasr M1DDlasrZv EighAbsF M1DDlaed4Call6 M1DDlaed6 EighKahanNormSqGm Dlamrg M1DIdamax M1DDsteqr M1DSteqrVecInit M1DDlaev2 tf_inv M1DSteqrVecExit M1DDlaed1 M1DDlaed2 M1DDlaed3 M1DWnormVecFits M1DWnormVec M1DSmPad Process M1DSolve2Gm M1DTridiagBulkF32 M1DScaleAndDlaed0 M1DDlaed0 M1DBacktransformGmVec PostMGSAndNormalizeColsGm M1DExactSmallRowMode""".split()
print("fired count", len(fired))
print("\n== fired WITH LocalTensor (真·UB 活跃) ==")
for f in fired:
    if f in defs and defs[f][1]:
        print("  %-28s def:%d  %s" % (f, defs[f][0], defs[f][2]))
print("\n== defs with LocalTensor but NOT fired at n=256 ==")
for k,v in sorted(defs.items(), key=lambda kv: kv[1][0]):
    if v[1] and k not in fired:
        print("  %-28s def:%d" % (k, v[0]))
