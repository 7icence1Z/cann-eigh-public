import io, subprocess
src = io.open('host571y.cpp', encoding='utf-8').read()
i = src.index('namespace hs_md5'); j = src.index('}  // namespace hs_md5')
part = src[i:j] + "}\n"
part = part.replace('    char out[33];',
    '    std::fprintf(stderr,"[DBG] final len=%llu n=%zu a=%08x b=%08x c=%08x d=%08x\\n",(unsigned long long)m.len,m.n,m.a,m.b,m.c,m.d);\n    char out[33];')
head = "#include <cstdio>\n#include <cstring>\n#include <cstdint>\n#include <string>\n#include <algorithm>\n"
tail = """
int main(int argc, char** argv){
  for (int i=1;i<argc;++i) printf("%s  %s\\n", hs_md5::file_md5(argv[i]).c_str(), argv[i]);
  return 0;
}
"""
io.open('md5t.cpp','w',encoding='utf-8').write(head+part+tail)
r = subprocess.run([r'C:\mingw64\bin\g++.exe','-O2','-std=c++17','-w','md5t.cpp','-o','md5t.exe'],capture_output=True,text=True)
print("rc", r.returncode, (r.stderr or '')[:1500])
r = subprocess.run(['.\\md5t.exe','_st.txt'],capture_output=True,text=True)
print(r.stdout); print(r.stderr)
print("expect 900150983cd24fb0d6963f7d28e17f72  words a=98500190 b=b04fd23c c=7d3f96d6 d=721fe128")
