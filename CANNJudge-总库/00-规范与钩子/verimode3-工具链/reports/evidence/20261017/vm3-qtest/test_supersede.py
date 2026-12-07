#!/usr/bin/env python3
"""隔离测试：supersede 语义。只使用 /tmp/vm3-qtest/queue.db 副本，不碰生产 state/。"""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

TEST_DIR = Path("/tmp/vm3-qtest")
DB = TEST_DIR / "queue.db"
ENQ = "/home/wzh/go/verimode3/submit/enqueue.py"
SUBMIT_DIR = "/home/wzh/go/verimode3/submit"
assert str(DB) != "/home/wzh/go/verimode3/state/queue.db"

os.environ["VM3_QUEUE_DB"] = str(DB)          # 必须在 import worker 之前设置
sys.path.insert(0, SUBMIT_DIR)
import worker  # noqa: E402

# 隔离：锁文件、状态目录、速率闸门都指向 /tmp
worker.STATE = TEST_DIR
worker.LOCK_FILE = TEST_DIR / "submit.lock"
worker.RATE_LIMIT_SEC = 0
worker.REPORTS = TEST_DIR / "reports"

PASSED = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        raise SystemExit(f"断言失败: {msg}")
    PASSED.append(msg)


def cli(*args, payload_text=None):
    env = dict(os.environ, VM3_QUEUE_DB=str(DB))
    r = subprocess.run([sys.executable, ENQ, *args], capture_output=True, text=True, env=env)
    print(f"$ enqueue.py {' '.join(args[:4])} ...  -> rc={r.returncode} {r.stdout.strip()}")
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("enqueue CLI 失败")
    return r.stdout


def q(sql, *a):
    """执行并提交（写语句必须落盘）。"""
    c = sqlite3.connect(DB)
    try:
        rows = c.execute(sql, a).fetchall()
        c.commit()
        return rows
    finally:
        c.close()


def status_of(i):
    return q("SELECT status FROM submissions WHERE id=?", i)[0][0]


def main():
    # 每次从干净副本开始：删除旧副本，用生产库的 schema 无关的最小库重建
    for p in TEST_DIR.glob("queue.db*"):
        p.unlink()
    # 从生产库只读复制一份（backup API，正确处理 WAL），之后所有写操作只落在副本上
    src = sqlite3.connect("file:/home/wzh/go/verimode3/state/queue.db?mode=ro", uri=True)
    dst = sqlite3.connect(DB)
    src.backup(dst)
    dst.close(); src.close()
    worker.db().close()  # 确保 SCHEMA/WAL 在副本上就绪
    assert Path(worker.QUEUE_DB).resolve() == DB.resolve(), worker.QUEUE_DB

    inc = json.dumps({"verdict": "INCONCLUSIVE", "vp": "VP-T1", "v": 1})
    passp = json.dumps({"verdict": "PASS", "vp": "VP-T1", "v": 2})

    # ── 场景 A：同 vp 中间态 → 最终 PASS ─────────────────────────────
    cli("--vp", "VP-T1", "--payload", inc, "--sink", "jsonl")
    old_id = q("SELECT id FROM submissions WHERE vp='VP-T1' AND payload LIKE '%INCONCLUSIVE%'")[0][0]
    cli("--vp", "VP-T1", "--payload", passp, "--sink", "jsonl")
    new_id = q("SELECT id FROM submissions WHERE vp='VP-T1' AND payload LIKE '%\"PASS\"%'")[0][0]
    check(status_of(old_id) == "SUPERSEDED", f"A1 旧 INCONCLUSIVE(id={old_id}) → SUPERSEDED")
    check(status_of(new_id) == "PENDING", f"A2 新 PASS(id={new_id}) → PENDING")

    # ── 场景 A2：已 JUDGING 的同 vp 条目绝不改动 ─────────────────────
    q("INSERT INTO submissions(vp,instance,sink,payload,payload_sha,status,created_at) "
      "VALUES('VP-T1','','jsonl','{\"x\":1}','deadbeef','JUDGING','2026-01-01T00:00:00+00:00')")
    jd_id = q("SELECT id FROM submissions WHERE payload_sha='deadbeef'")[0][0]
    cli("--vp", "VP-T1", "--payload", json.dumps({"verdict": "PASS", "vp": "VP-T1", "v": 3}))
    check(status_of(jd_id) == "JUDGING", f"A3 JUDGING 条目(id={jd_id})不被 supersede")
    check(status_of(new_id) == "SUPERSEDED", f"A4 上一轮 PENDING(id={new_id}) 被新版本取代")

    # ── 场景 A5：--no-supersede 时旧 PENDING 保留 ───────────────────
    cli("--vp", "VP-T9", "--payload", json.dumps({"n": 1}), "--no-supersede")
    k1 = q("SELECT id FROM submissions WHERE vp='VP-T9'")[0][0]
    cli("--vp", "VP-T9", "--payload", json.dumps({"n": 2}), "--no-supersede")
    check(status_of(k1) == "PENDING", "A5 --no-supersede 时旧 PENDING 保持 PENDING")

    # ── 场景 A6：同 payload 重复入队走幂等，不 supersede 自己 ─────────
    before = q("SELECT COUNT(*) FROM submissions WHERE vp='VP-T9'")[0][0]
    cli("--vp", "VP-T9", "--payload", json.dumps({"n": 2}))
    after = q("SELECT COUNT(*) FROM submissions WHERE vp='VP-T9'")[0][0]
    n2 = q("SELECT id,status FROM submissions WHERE vp='VP-T9' AND payload=?",
           json.dumps({"n": 2}))
    check(before == after, f"A6 幂等命中，未新增行（{before}→{after}）")
    check(all(s == "PENDING" for _, s in n2), "A6 幂等复用的 PENDING 行未被误标 SUPERSEDED")

    # ── 场景 B：worker.process_one 跳过旧条分支 ───────────────────────
    # 清掉 VP-T1 之外的干扰，单独造 VP-T2 两条 PENDING
    # 清理：pick_one 是全局 FIFO，场景 A 残留的 PENDING（VP-T1 最终版）会排在前面，
    # 这里把非 VP-T2 的测试残留标为 FAILED，使 B 场景只看 VP-T2
    q("UPDATE submissions SET status='FAILED', error='test-isolation cleanup' "
      "WHERE status='PENDING' AND vp<>'VP-T2'")
    cli("--vp", "VP-T2", "--payload", json.dumps({"verdict": "INCONCLUSIVE", "vp": "VP-T2"}),
        "--no-supersede")
    cli("--vp", "VP-T2", "--payload", json.dumps({"verdict": "PASS", "vp": "VP-T2"}),
        "--no-supersede")
    t2 = q("SELECT id,status FROM submissions WHERE vp='VP-T2' ORDER BY id")
    t2_old, t2_new = t2[0][0], t2[1][0]
    check(t2[0][1] == "PENDING" and t2[1][1] == "PENDING",
          f"B0 构造 VP-T2 两条 PENDING（old={t2_old}, new={t2_new}）")

    calls = []

    def spy_sink(row):
        calls.append(row["id"])
        return True, "", "spy"

    worker.SINKS["jsonl"] = spy_sink
    # 先只看选取逻辑：pick_one 应先拿到 old（id 更小）
    c = sqlite3.connect(DB)
    picked = worker.pick_one(c)
    c.close()
    check(picked[0] == t2_old, f"B1 pick_one 先取到旧条 id={t2_old}")

    r = worker.process_one("jsonl")
    check(r is True, "B2 process_one 返回 True（已处理一条）")
    check(status_of(t2_old) == "SUPERSEDED", f"B3 旧条(id={t2_old}) 被标 SUPERSEDED")
    check(t2_old not in calls, "B4 旧条未调用 sink")
    check(calls == [], f"B5 本次 process_one 未调用任何 sink（calls={calls}）")
    check(status_of(t2_new) == "PENDING", f"B6 新条(id={t2_new}) 仍 PENDING，未被误动")

    # 再跑一轮：新条应被正常提交（用 spy 代替真实 sink）
    r = worker.process_one("jsonl")
    check(calls == [t2_new], f"B7 下一轮只提交新条，sink 调用={calls}")
    check(status_of(t2_new) == "JUDGING", f"B8 新条提交成功 → JUDGING")

    # ── 汇总 ─────────────────────────────────────────────────────────
    print("\n最终队列：")
    for row in q("SELECT id,vp,status,substr(payload,1,60) FROM submissions ORDER BY id"):
        print("  ", row)
    print(f"\n全部 {len(PASSED)} 条断言通过")


if __name__ == "__main__":
    main()
