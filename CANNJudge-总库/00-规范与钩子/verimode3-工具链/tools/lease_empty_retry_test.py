#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""注入式单测：证明 lease.chat 的“空正文专项预算”按配置生效（不联网）。"""
import sys
sys.path.insert(0, "/home/wzh/go/verimode3/gate")
import lease  # noqa: E402

orig_once = lease.chat_once


def run(chan, plan, label):
    """plan: 每次 chat_once 的返回序列。"""
    calls = {"n": 0}

    def fake(c, p, mt=None):
        i = calls["n"]
        calls["n"] += 1
        return plan[min(i, len(plan) - 1)]

    lease.chat_once = fake
    try:
        ok, txt, code = lease.chat(dict(chan), "ping")
    finally:
        lease.chat_once = orig_once
    print(f"{label}: ok={ok} calls={calls['n']} text={str(txt)[:40]}")
    return ok, calls["n"]


E = (False, "empty content (reasoning_tokens=0)", 200)
OK = (True, "42", 200)
T429 = (False, "429 too many requests", 429)

# 1) 带 empty_retries=6 的通道：前 5 次空正文，第 6 次成功 ⇒ 应 ok，调用 6 次
gem = {"name": "test-gem", "empty_retries": 6, "empty_backoff": [0] * 6,
       "retries": 3, "backoff": [0, 0, 0], "max_inflight": 1}
a = run(gem, [E] * 5 + [OK], "empty_retries=6, 第6次成功")

# 2) 同通道全空 ⇒ 应失败且调用 6 次（不是 3 次）
b = run(gem, [E] * 20, "empty_retries=6, 全空")

# 3) 未配置 empty_retries 的通道（retries=3）⇒ 空正文只试 3 次
plain = {"name": "test-plain", "retries": 3, "backoff": [0, 0, 0], "max_inflight": 1}
c = run(plain, [E] * 20, "默认通道, 全空")

# 4) 429 走普通预算：retries=3 ⇒ 3 次
d = run(plain, [T429] * 20, "默认通道, 429")

ok_all = (a == (True, 6) and b[0] is False and b[1] == 6
          and c[0] is False and c[1] == 3 and d[0] is False and d[1] == 3)
print("SELFTEST", "PASS" if ok_all else "FAIL")
sys.exit(0 if ok_all else 1)
