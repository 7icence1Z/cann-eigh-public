import io
p="hostprobe.cpp"
s=io.open(p,encoding="utf-8",newline="").read()
old="""    std::fprintf(stderr, "[UBPROBE] SUM counters vops=%lld velems=%lld ubGet=%lld ubSet=%lld gmGet=%lld gmSet=%lld\\n",
                 ::HsCntTotal(0, 5), ::HsCntTotal(0, 4),
                 ::HsCntTotal(0, 0), ::HsCntTotal(0, 1),
                 ::HsCntTotal(0, 2), ::HsCntTotal(0, 3));"""
new="""    // ⚠ HsCntTotal(phase, field) 只读**一个 phase**；全部 phase 之和必须自己加。
    auto sumField = [](int f) {
        long long v = 0;
        for (int k = 0; k < 128; ++k) v += ::HsCntTotal(k, f);
        return v;
    };
    std::fprintf(stderr, "[UBPROBE] SUM counters vops=%lld velems=%lld ubGet=%lld ubSet=%lld gmGet=%lld gmSet=%lld"
                         " len<=4=%lld <=16=%lld <=64=%lld <=256=%lld >256=%lld\\n",
                 sumField(5), sumField(4), sumField(0), sumField(1), sumField(2), sumField(3),
                 sumField(6), sumField(7), sumField(8), sumField(9), sumField(10));"""
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("ok")
