#!/usr/bin/env python3
"""llm.py — 夜间迭代的四模型调用层（标准模式三 · planner/critics）

通道（2026-10-14 实测）:
  - deepseek-v4.1-flash / claude-haiku-5-5 / glm-5.3-flash: oc-bridge :8791（openai-completions）
  - gpt-6-luna: zen-bridge :7789（chat⇄responses 适配 + ISP 回退）

设计要点:
  - 所有调用走文件闭环，prompt 从文件读、结果写文件（敏感/长文本不进会话）
  - 统一返回 dict: {ok, text, reasoning, model, usage, ms, err}
  - 超时/失败可重试；重试失败返回 ok=False（调用方决定降级）
"""
import json, os, time, urllib.request, urllib.error

OCBR = "http://127.0.0.1:8791/v1/chat/completions"
OCBR_ANTH = "http://127.0.0.1:8791/v1/messages"   # anthropic-messages 协议
ZBR = "http://127.0.0.1:7789/v1/chat/completions"  # luna

# 模型 → (端点, 协议族)：haiku 只认 anthropic-messages
# [2026-10-15] Gemini 4 走 Google 原生 generateContent（非 OpenAI 兼容）：
#   文档 Desktop/CANNJudge-总库/02-资料/免费模型渠道/gemini-4-argon-contributor-调用说明-20261015.md
#   要点：① base 是 /inference/go/v1（不是 /zen/go/v1）② 必须带 x-opencode-session
#        ③ 角色只有 user/model ④ system 用 systemInstruction ⑤ 只发算子代码/公开资料（会用于训练）
GEMINI_MODEL = "gemini-4-argon-contributor"
GEMINI_URL = ("https://opencode.ai/inference/go/v1/models/"
              + GEMINI_MODEL + ":generateContent")
GEMINI_SESSION = "cannjudge-nightly-review"

ROUTES = {
    "deepseek-v4.1-flash": (OCBR, "chat"),
    "claude-haiku-5-5": (OCBR_ANTH, "anthropic"),
    "glm-5.3-flash": (OCBR, "chat"),
    "gpt-6-luna": (ZBR, "chat"),
    GEMINI_MODEL: (GEMINI_URL, "google"),
}
DEFAULT_TIMEOUT = 300

# ★ key 从文件读（脚本闭环，明文不进会话）：oc-bridge 只覆盖 authorization，
#   anthropic 协议的 x-api-key 会透传到上游，必须用真 key。
_KEYFILE = os.environ.get("OC_BRIDGE_KEYFILE", "/mnt/c/Users/汪子恒/oc-bridge/oc_bridge_key.txt")


def _go_key():
    """go 池真 key（Gemini 需要）。从 ~/go/opencode-keys.env 读 OPENCODE_GO_API_KEY。"""
    try:
        with open(os.path.expanduser("~/go/opencode-keys.env"), encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln.startswith("export "):
                    ln = ln[7:]
                if ln.startswith("OPENCODE_GO_API_KEY="):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
    except Exception:
        pass
    return os.environ.get("OPENCODE_GO_API_KEY", "")


def _norm_google(body):
    """Google 原生响应 → 统一 {text, usage, finish}。"""
    cand = (body.get("candidates") or [{}])[0]
    parts = ((cand.get("content") or {}).get("parts")) or []
    text = "".join(p.get("text") or "" for p in parts if isinstance(p, dict))
    return {"text": text, "usage": body.get("usageMetadata"), "finish": cand.get("finishReason")}


def _key():
    try:
        with open(_KEYFILE, encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return "local-dev-key"


def _post(url, payload, timeout, protocol="chat"):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    # ★ UA 必须仿 curl：上游 Cloudflare 对 Python-urllib 默认 UA 返回 403 code 1010
    hdr = {
        "content-type": "application/json",
        "user-agent": "curl/8.5.0",
        "accept": "*/*",
    }
    if protocol == "anthropic":
        hdr["x-api-key"] = _key()
        hdr["anthropic-version"] = "2023-06-01"
    elif protocol == "google":
        # Gemini（go 池）走真 key + 强制 session header（缺了直接 400 MissingSessionID）
        hdr["authorization"] = "Bearer " + _go_key()
        hdr["x-opencode-session"] = GEMINI_SESSION
    else:
        hdr["authorization"] = "Bearer local-dev-key"
    req = urllib.request.Request(url, data=data, headers=hdr, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, int((time.time() - t0) * 1000)


def _norm_anthropic(body):
    """anthropic /v1/messages 响应 → 统一 {text, usage, finish}。"""
    text = "".join(c.get("text") or "" for c in body.get("content", []) if c.get("type") == "text")
    return {"text": text, "usage": body.get("usage"), "finish": body.get("stop_reason")}


def call(model, prompt, system=None, max_tokens=8000, timeout=DEFAULT_TIMEOUT, retries=2):
    """调用单个模型。返回 dict。"""
    if model not in ROUTES:
        return {"ok": False, "err": f"unknown model {model}", "model": model, "text": ""}
    url, proto = ROUTES[model]
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    if proto == "google":
        try:
            import memory_hub as _mh
            prompt = _mh.redact_for_gemini(prompt)
            if system:
                system = _mh.redact_for_gemini(system)
        except Exception:
            pass
        # Google 原生：contents(无 system role) + systemInstruction + generationConfig
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        payload["generationConfig"] = {"maxOutputTokens": min(int(max_tokens), 65536)}
    elif proto == "anthropic":
        payload = {"model": model, "max_tokens": max_tokens, "messages": msgs}
    else:
        payload = {"model": model, "messages": msgs, "max_tokens": max_tokens, "stream": False}
    last_err = None
    for attempt in range(retries + 1):
        try:
            body, ms = _post(url, payload, timeout, protocol=proto)
            if proto in ("anthropic", "google"):
                n = _norm_anthropic(body) if proto == "anthropic" else _norm_google(body)
                return {"ok": True, "text": n["text"], "reasoning": "", "model": model,
                        "usage": n["usage"], "ms": ms, "err": None, "finish": n["finish"]}
            ch = (body.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            return {"ok": True, "text": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                    "model": model, "usage": body.get("usage"), "ms": ms, "err": None,
                    "finish": ch.get("finish_reason")}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400] if hasattr(e, "read") else ""
            last_err = f"HTTP {e.code}: {detail}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        if attempt < retries:
            time.sleep(3 + attempt * 5)
    return {"ok": False, "err": last_err, "model": model, "text": "", "ms": 0}


def call_panel(models, prompt, system=None, max_tokens=8000, timeout=DEFAULT_TIMEOUT):
    """并行调用多个模型（顺序实现即可，单次 300s 内），返回 {model: result}。"""
    return {m: call(m, prompt, system=system, max_tokens=max_tokens, timeout=timeout) for m in models}


if __name__ == "__main__":
    import sys
    m = sys.argv[1] if len(sys.argv) > 1 else "deepseek-v4.1-flash"
    p = sys.argv[2] if len(sys.argv) > 2 else "只回复：OK"
    r = call(m, p, max_tokens=500)
    print(json.dumps(r, ensure_ascii=False, indent=1)[:1500])
