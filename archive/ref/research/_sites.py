import re,sys,io,json,os
sigs = [
 ("S1_xnz0",        r'if \(xn == 0\.0f\)'),
 ("S2_r0",          r'if \(r == 0\.0f\)'),
 ("S3_sturmdiv",    r'AscendC::Div\(Sm\[WD\], Sm\[E2 \+ i \* kSturmLanes\]'),
 ("S4_sturmmask",   r'AscendC::Compare\(mk, Sm\[PM\], Sm\[TGT\]'),
 ("S5_sturmmaxs",   r'AscendC::Maxs\(Sm\[PM\], Sm\[PM\], -1\.0f, cB\)'),
 ("S5b_sturmmins",  r'AscendC::Mins\(Sm\[PM\], Sm\[PM\], 1\.0f, cB\)'),
 ("S6_sturmscale",  r'AscendC::Muls\(Sm\[PM\], Sm\[PM\], 1\.0e30f, cB\)'),
 ("S7_cnorm",       r'\(nn > 0\.5f && nn < 1\.5f\)'),
 ("S8_tailnorm",    r'if \(tailNorm == 0\.0f\)'),
 ("S9_normz",       r'if \(norm == 0\.0f\)'),
 ("S10_tkz",        r'if \(tk == 0\.0f\)'),
 ("S11_gap",        r'if \(gap < tol\)'),
 ("S12_dsort",      r'if \(dS\[i\] < dS\[i - 1\]\)'),
 ("S13_lamsort",    r'if \(!\(lamS\[i\] >= lamS\[i - 1\]\)\)'),
 ("S14_lNmax",      r'AscendC::Max\(lN, lN, lLo, np\)'),
 ("S15_dadiv",      r'mk\.SetValue\(b, -\(acc\.GetValue\(b\) / da\)\)'),
 ("S16_ddhizero",   r'if \(nrm\.h\.hi == 0\.0f\)'),
 ("S17_dfqhizero",  r'if \(df_sqrt\(tsacc\)\.h\.hi == 0\.0f\)'),
 ("S18_leadzero",   r'if \(lead\.h\.hi == 0\.0f\)'),
 ("S19_tfsqrt0",    r'if \(a\.hi == 0\.0f && a\.lo == 0\.0f\)'),
 ("S20_dfsqrt0",    r'if \(a\.h\.hi == 0\.0f && a\.h\.lo == 0\.0f && a\.l\.hi == 0\.0f'),
 ("S21_dlartg",     r'if \(g\.hi == 0\.0f\)'),
 ("S22_ternaryinv", r'\((temp|nrm) > 0\.0f\) \? \(1\.0f / \1\) : 0\.0f'),
 ("S23_ternary5",   r'\(nrm > 0\.0f\) \? \(acc / nrm\) : acc'),
 ("S24_wguard",     r'if \(!\(w > 0\.0f\)\)'),
 ("S25_wdguard",    r'if \(!\(wd > 0\.0f\)\)'),
 ("S26_normsq",     r'EighAbsF\(normSq - 1\.0f\) > 1e-6f && normSq > 1e-30f'),
 ("S27_oknopass",   r'if \(!\(nn > 0\.25f\)\) \{ ok = false; \}'),
 ("S28_betaz",      r'if \(beta == 0\.0f\) continue;'),
 ("S29_ordcheck",   r'\(column > 0 && value < values\.GetValue\(column - 1\)\)'),
 ("S30_sturmok1",   r'if \(!\(x > -3\.0e38f\) \|\| !\(x < 3\.0e38f\)\) \{ return false; \}'),
 ("S31_lohi",       r'if \(!\(lo < hi\)\) \{ return false; \}'),
 ("S32_wG",         r'if \(!\(loG < hiG\) \|\| !\(wG < 3\.0e38f\)\) \{ return false; \}'),
 ("S33_xnorm",      r'if \(n >= kSturmMinN && M1DSturmNeed'),
 ("S34_fastit",     r'fastIt = lamOk && \(kmax <= kInvitMaxClus\)'),
 ("S35_clus3",      r'while \(e < n && \(lam\[e\] - lam\[e - 1\]\) < tol\)'),
 ("S36_qldefl",     r'kQlDeflTau'),
 ("S37_sqrtscalar", r'SqrtScalar\(float x\) \{'),
 ("S38_defl_m1",    r'if \(M1DSmAbs\(eS\[L - 1\]\) <= kQlDeflTau'),
 ("S39_sturmq",     r'tf_abs\(q\.h\) < 1\.0e-30f'),
 ("S40_sturmcnt",   r'if \(q\.h\.hi < 0\.0f\) \+\+count;'),
]
out={}
for f in sys.argv[1:]:
    txt=io.open(f,encoding='utf-8',errors='replace').read()
    lines=txt.split('\n')
    h=__import__('hashlib').md5(txt.encode('utf-8',errors='replace')).hexdigest()
    # md5 of file bytes may differ from text md5; recompute on raw
    raw=open(f,'rb').read()
    h=__import__('hashlib').md5(raw).hexdigest()[:8]
    rec={"md5":h,"lines":len(lines)-1 if lines and lines[-1]=='' else len(lines),"sites":{}}
    for sid,rx in sigs:
        hits=[i+1 for i,l in enumerate(lines) if re.search(rx,l)]
        if hits: rec["sites"][sid]=hits
    out[f]=rec
print(json.dumps(out,indent=0))