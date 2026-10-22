p = '/tmp/vm3-VP-109-neg/code/op_kernel/linalg_lstsq.cpp'
s = open(p).read()
a = 'for (uint32_t b = 0u; b < mBatch; ++b) {'
b = 'for (uint32_t b = 0u; b + 1u < mBatch; ++b) {'
assert s.count(a) == 1, s.count(a)
open(p, 'w').write(s.replace(a, b))
print('patched: only first batch-1 batches solved')
