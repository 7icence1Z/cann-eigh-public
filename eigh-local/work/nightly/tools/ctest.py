import sys, time
sys.path.insert(0,'/home/wzh/go/cannjudge/eigh/work/nightly')
import llm
from concurrent.futures import ThreadPoolExecutor
def one(m):
    t=time.time(); r=llm.call(m,"用一句话说明 eigh 算子的 GM workspace 为什么不能无限扩容。",max_tokens=3000,timeout=400)
    return m, r['ok'], int((time.time()-t)*1000), (r.get('err') or '')
with ThreadPoolExecutor(3) as p:
    for m,ok,ms,err in p.map(one, ["deepseek-v4.1-flash","claude-haiku-5-5","glm-5.3-flash"]):
        print(f"{m}: ok={ok} {ms}ms {err[:80]}")
