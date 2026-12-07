import io
p="hostprobe.cpp"
s=io.open(p,encoding="utf-8",newline="").read()
old='static_assert(kSmallUb == true, "L4 fail: kSmallUb != true");'
new='''#if defined(HS_CFG_SWITCH_TEST)
// 锁 4（开关配置版）：故意改 kSmallUb/kSmallALine 做对照实验时，断言**期望值**
//   而不是 true —— 仍然能拦住"编错文件"，因为期望值是本次实验显式声明的。
static_assert(kSmallUb == (HS_CFG_SWITCH_TEST), "L4 fail: kSmallUb != expected(config)");
#else
static_assert(kSmallUb == true, "L4 fail: kSmallUb != true");
#endif'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8",newline="").write(s)

p="ubprobe.py"
s=io.open(p,encoding="utf-8").read()
s=s.replace("def build(vardir, force=False):","def build(vardir, force=False, extra=()):")
s=s.replace('sig = hashlib.md5("|".join([str(kernel), kid, md5f(HERE / "hostprobe.cpp"),',
            'sig = hashlib.md5("|".join([str(kernel), kid, md5f(HERE / "hostprobe.cpp"), " ".join(extra),')
s=s.replace('''    cmd += ["-I", str(POISON), "-I", str(HERE), "-I", str(SHIM), "-I", str(vardir),
            str(host), "-o", str(exe), "-static"]''',
            '''    cmd += ["-I", str(POISON), "-I", str(HERE), "-I", str(SHIM), "-I", str(vardir),
            str(host), "-o", str(exe), "-static"]
    cmd += list(extra)''')
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("ok")
