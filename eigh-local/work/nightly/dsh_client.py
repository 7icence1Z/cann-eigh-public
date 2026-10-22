#!/usr/bin/env python3
"""dsh_client.py — dsh ruflo 会话客户端（夜间迭代的执行体）

职责:
  1. create(cwd)        — 建 dsh 会话（preset=standard，模型由 settings 决定）
  2. prompt(sid, text)  — 投递任务书（★ 长文本必须文件投递，正文会触发 content_filter）
  3. wait(sid, ...)     — 轮询直到 turn 结束（找 turn/end 或 running=false）
  4. history(sid)       — 取最近事件

设计要点:
  - 通过 dsh RPC（:18090/api/<method>）直连，不依赖 MCP 桥
  - prompt 用 queue 模式；等待用 session.list 的 running 位 + history tail
  - 任务书文件投递：把 brief 写到 work/nightly/briefs/ 再让 dsh 读文件（规避 content_filter）
"""
import json, time, sys, os, urllib.request, uuid

DSH_BASE = "http://127.0.0.1:18090"


def _rpc(method, payload=None, timeout=60):
    rpc_id = str(uuid.uuid4())
    body = {"type": "client-request", "rpcId": rpc_id, "method": method, "payload": payload or {}}
    req = urllib.request.Request(
        f"{DSH_BASE}/api/{method}",
        data=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json", "user-agent": "curl/8.5.0"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        full = json.loads(resp.read().decode("utf-8"))
    result = full.get("result")
    if not result or result.get("ok") is not True:
        err = (result or {}).get("error") or {"code": "unknown", "message": "no result"}
        raise RuntimeError(f"dsh RPC {method} failed: [{err.get('code')}] {err.get('message')}")
    return result.get("value")


def create(cwd, preset="ruflo"):
    v = _rpc("session.create", {"cwd": cwd, "agentPreset": preset}, timeout=45)
    return v.get("sessionId")


def select_model(sid, model="gpt-6-luna", provider="opencode-go", reasoning_effort=None):
    """切换会话模型。默认 opencode-go/gpt-6-luna（经 :7789 桥）。"""
    p = {"sessionId": sid, "provider": provider, "model": model}
    if reasoning_effort:
        p["reasoningEffort"] = reasoning_effort
    return _rpc("session.selectModel", p, timeout=30)


def create_with_model(cwd, preset="ruflo", model="gpt-6-luna", provider="opencode-go"):
    sid = create(cwd, preset=preset)
    select_model(sid, model=model, provider=provider)
    return sid


def prompt(sid, text, mode="queue"):
    v = _rpc("session.prompt", {"sessionId": sid, "mode": mode,
                                "content": [{"type": "text", "text": text}]}, timeout=45)
    return v


def is_running(sid):
    try:
        v = _rpc("session.list", {}, timeout=30)
        items = v.get("items") if isinstance(v, dict) else (v or [])
        for it in items:
            if it.get("sessionId") == sid:
                return bool(it.get("running")), it
    except Exception as e:
        return None, {"err": str(e)}
    return None, None


def history(sid, limit=30, max_chars=800):
    v = _rpc("session.history", {"sessionId": sid, "limit": limit, "maxChars": max_chars}, timeout=45)
    return v


def wait_settle(sid, timeout=3600, interval=15, idle_grace=90):
    """轮询直到会话不再 running（settled）。返回 (settled, waited_s)。"""
    t0 = time.time()
    seen_running = False
    last_running_at = t0
    while time.time() - t0 < timeout:
        running, info = is_running(sid)
        if running is None:
            time.sleep(interval)
            continue
        if running:
            seen_running = True
            last_running_at = time.time()
        else:
            # 需见过 running 或已闲置一段时间，避免刚投递时的假 settled
            if seen_running or (time.time() - t0) > idle_grace:
                return True, int(time.time() - t0)
        time.sleep(interval)
    return False, int(time.time() - t0)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        sid = create_with_model("/tmp", preset="ruflo", model="gpt-6-luna")
        print("created", sid)
        prompt(sid, "只回复：DSH_OK")
        ok, w = wait_settle(sid, timeout=180, interval=8, idle_grace=20)
        print("settled", ok, "waited", w, "s")
        h = history(sid, limit=40, max_chars=600)
        for ev in h.get("events", []):
            e = ev.get("event", {})
            if e.get("type") in ("assistant/message", "turn/end"):
                print(e.get("type"), json.dumps(e.get("data"), ensure_ascii=False)[:300])
