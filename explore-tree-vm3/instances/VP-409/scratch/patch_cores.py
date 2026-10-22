import sys
from pathlib import Path

OLD = ("        uint32_t used = (tiling->batch < (uint32_t)num_cores_aiv) "
       "? tiling->batch : (uint32_t)num_cores_aiv;\n")

NEW1 = "        uint32_t used = 1u;  // VP-409: 强制单核（对照 4 核）\n"
NEW4 = "        uint32_t used = 4u;  // VP-409: 强制 4 核（对照单核）\n"

targets = {
    '1': ('/home/wzh/go/cannjudge/lstsq/work/W22-V409-cores1/code/op_host/linalg_lstsq.cpp', NEW1),
    '4': ('/home/wzh/go/cannjudge/lstsq/work/W22-V409-cores4/code/op_host/linalg_lstsq.cpp', NEW4),
}

which = sys.argv[1]
p, new = targets[which]
s = Path(p).read_text(encoding='utf-8')
n = s.count(OLD)
if n != 1:
    print(f'FAIL: expected 1 occurrence, found {n} in {p}')
    sys.exit(1)
Path(p).write_text(s.replace(OLD, new), encoding='utf-8')
print(f'OK: {p} used -> {which} core(s)')
