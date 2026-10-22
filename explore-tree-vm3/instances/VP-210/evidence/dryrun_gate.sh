#!/usr/bin/env bash
# VP-210 J1: enqueue.py 零信息闸门 dry-run 拒绝测试（不真入队：一律不传 payload）
set -u
cd /home/wzh/go/verimode3
V70_PR="1.000000,0.000000,0.750977,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.999583"
NOVEL_PR="0.123456,0.123456,0.123456,0.123456,0.123456,0.123456,0.123456,0.123456,0.123456,0.123456,0.123456,0.123456"

echo "=== queue before ==="
sqlite3 state/queue.db "select count(*), max(id) from submissions;"

echo
echo "=== T1 hit: --predicted-pr = W16-V70 pr (fp 7a042418c8154fbf, in ledger) ==="
python3 submit/enqueue.py --vp VP-210 --predicted-pr "$V70_PR"
echo "T1 rc=$?"

echo
echo "=== T2 family prune: --mechanism-family sync (fp.db families.sync.zero_info=[W10-C2]) ==="
python3 submit/enqueue.py --vp VP-210 --mechanism-family sync
echo "T2 rc=$?"

echo
echo "=== T3 miss/control: --predicted-pr = novel vector (must pass gate, then rc=2 'need payload') ==="
python3 submit/enqueue.py --vp VP-210 --predicted-pr "$NOVEL_PR"
echo "T3 rc=$?"

echo
echo "=== queue after ==="
sqlite3 state/queue.db "select count(*), max(id) from submissions;"

echo
echo "=== fp.db md5 after (before=1c68a01c97355f298b04775e77f15da6) ==="
md5sum state/fp.db.json
