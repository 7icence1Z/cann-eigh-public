#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""memory_hub — CANNJudge eigh「四型记忆」中枢（M5 模式三循环加强接线）。

设计依据：`docs/工程设计草案-v0.1-20261016.md` §4/§5/§6
    §4.3 决策点2（推荐 B）：scheduler 继续管机械推进；ruflo 只管 memory/embeddings/agent。
    §5.2 四型记忆：F 事实 / C 结论 / P 过程 / S 语义。
    §5.3 决策点2：**本机 md+jsonl 为唯一真相源，ruflo 只做可重建索引**。

核心职责：
  * 本机真相源（`memory/*.md`、`memory/*.jsonl`）读写 = source of truth。
  * `RufloLiteBridge` 通过 stdio JSON-RPC 挂 `/home/wzh/go/ruflo-runtime/ruflo-mcp-lite.py`，
    封装 memory_* / embeddings_* / agent_* 族；**不可用/超时 → 自动优雅回退本地 TF-IDF/BM25 + 向量缓存**。
  * `rebuild_index()` 从本机源全量重建索引（同步推 ruflo + 写 `.index_cache.json`）。
  * `ingest_round()` 半自动抽取 F/C/P/S 写回本机 md/jsonl 并同步索引。
  * `retrieve_context()` 按固定检索协议返回 Top-K 的 F + C（高亮 ❌已否证）+ S 注入块。
  * `redact_for_gemini()` 出网前正则脱敏（邮箱/手机/凭据/24位hex UID/个人路径）。

CLI：status | rebuild | query "<q>" | test-redact | test-agent
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict

# ─────────────────────────── 配置 ───────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR = os.environ.get("MEMORY_DIR", os.path.join(HERE, "memory"))
INDEX_CACHE = os.environ.get("INDEX_CACHE", os.path.join(HERE, ".index_cache.json"))

# ruflo
RUFLO_LITE = os.environ.get("RUFLO_LITE", "/home/wzh/go/ruflo-runtime/ruflo-mcp-lite.py")
RUFLO_PY = os.environ.get("RUFLO_LITE_PY", "/home/wzh/go/cannjudge/pyvenv/bin/python")
RUFLO_NAMESPACE = os.environ.get("RUFLO_NAMESPACE", "cannjudge-eigh")
RUFLO_HOME = os.environ.get("RUFLO_LITE_HOME", os.path.join(HERE, ".ruflo_home"))
RUFLO_WORK = os.environ.get("RUFLO_LITE_WORKDIR", os.path.join(HERE, ".ruflo_work"))

# 本机只读参考源（可重建 ledger 索引）
LEDGER = os.environ.get("EIGH_LEDGER", "/home/wzh/go/cannjudge/eigh/work/nightly/ledger.md")

FACTS_MD = os.path.join(MEMORY_DIR, "facts.md")
CONCL_MD = os.path.join(MEMORY_DIR, "conclusions.md")
PROCESS_JSONL = os.path.join(MEMORY_DIR, "process.jsonl")
SEMANTICS_JSONL = os.path.join(MEMORY_DIR, "semantics.jsonl")

BM25_K1 = 1.5
BM25_B = 0.75
HASH_DIM = 512  # 向量回退维度（bag-of-hashed-tokens，cosine）


# ─────────────────────────── 工具：分词 ───────────────────────────
_ASCII_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str):
    """英数单词 + CJK unigram/bigram（无分词器下的中英混合检索）。"""
    if not text:
        return []
    low = text.lower()
    toks = _ASCII_RE.findall(low)
    for run in _CJK_RE.findall(low):
        for ch in run:
            toks.append(ch)
        for i in range(len(run) - 1):
            toks.append(run[i:i + 2])
    return toks


def _hash_vec(tokens):
    """bag-of-hashed-tokens 稀疏向量（[ [idx...], [val...] ]）；用于 embeddings 回退。"""
    acc = defaultdict(float)
    for t in tokens:
        h = hashlib.md5(t.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % HASH_DIM
        sign = 1.0 if (h[4] & 1) else -1.0
        acc[idx] += sign
    norm = math.sqrt(sum(v * v for v in acc.values())) or 1.0
    items = sorted(acc.items())
    return {"i": [k for k, _ in items], "v": [round(v / norm, 6) for _, v in items]}


def _cos_sparse(a, b):
    d = dict(zip(b["i"], b["v"]))
    s = 0.0
    for i, v in zip(a["i"], a["v"]):
        if i in d:
            s += v * d[i]
    return s


# ─────────────────────────── 本机源解析 ───────────────────────────
def parse_facts(path=FACTS_MD):
    """解析 facts.md 中的 `- F-xxx | key | value | source` 行。"""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\s*-\s*(F-\S+)\s*\|\s*(.*)$", line)
            if not m:
                continue
            fid, rest = m.group(1), m.group(2).strip()
            parts = [p.strip() for p in rest.split("|")]
            key = parts[0] if len(parts) > 0 else ""
            value = parts[1] if len(parts) > 1 else ""
            source = parts[2] if len(parts) > 2 else ""
            out.append({"id": fid, "type": "F", "key": key, "value": value,
                        "source": source,
                        "text": "%s %s %s" % (fid, key, value),
                        "text_all": "%s %s %s %s" % (fid, key, value, source)})
    return out


def parse_conclusions(path=CONCL_MD):
    """解析 conclusions.md 的 `- C-xxx | [MARK] | text | evidence | ...` 行。"""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\s*-\s*(C-\S+)\s*\|\s*(\[[^\]]+\])\s*\|\s*(.*)$", line)
            if not m:
                continue
            cid, mark, rest = m.group(1), m.group(2), m.group(3)
            parts = [p.strip() for p in rest.split("|")]
            text = parts[0] if parts else ""
            evidence = parts[1] if len(parts) > 1 else ""
            invalidated = "INVALIDATED" in mark.upper()
            out.append({"id": cid, "type": "C", "mark": mark, "text": text,
                        "evidence": evidence, "invalidated": invalidated,
                        "source": CONCL_MD,
                        "text_all": "%s %s %s %s" % (cid, mark, text, evidence)})
    return out


def parse_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def parse_semantics(path=SEMANTICS_JSONL):
    out = []
    for rec in parse_jsonl(path):
        sid = rec.get("id", "")
        title = rec.get("title", "")
        text = rec.get("text", "")
        kind = rec.get("kind", "")
        status = rec.get("status", "")
        tags = rec.get("tags", []) or []
        out.append({"id": sid, "type": "S", "kind": kind, "title": title,
                    "text": text, "status": status, "tags": tags,
                    "source": rec.get("source", ""),
                    "text_all": "%s %s %s %s %s" % (sid, title, text, kind, " ".join(tags))})
    return out


def parse_ledger(path=LEDGER):
    """从 ledger.md 提取 P 过程（每轮一个 dict）。"""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    for blk in re.split(r"(?m)^###\s+", text):
        if not blk or not re.match(r"R\d", blk):
            continue
        head, _, body = blk.partition("\n")
        label = head.strip()
        m = re.match(r"R(\d+)", label)
        if not m:
            continue

        def field(name):
            mm = re.search(r"^- %s:\s*(.*)$" % re.escape(name), body, re.M)
            return mm.group(1).strip() if mm else ""

        direction = field("方向")
        family = field("方向族")
        verdict = field("判定")
        rec = {"id": "P-" + label, "round": int(m.group(1)), "label": label, "type": "P",
               "ts": field("时间"), "family": family, "direction": direction,
               "verdict": verdict, "avg": None,
               "source": "work/nightly/ledger.md"}
        rec["text_all"] = "R%d %s %s %s" % (rec["round"], family, direction, verdict)
        out.append(rec)
    return out


# ─────────────────────────── RufloLiteBridge ───────────────────────────
class RufloLiteBridge:
    """stdio JSON-RPC 客户端，挂 ruflo-mcp-lite.py（333→5 族白名单代理）。

    不可用 / 报错 / 超时 → 自动标记 `self.ok=False`，所有工具返回 None，
    由 MemoryHub 优雅回退本地索引。
    """

    HANDSHAKE_TIMEOUT = 30.0
    CALL_TIMEOUT = 25.0

    def __init__(self, lite=RUFLO_LITE, py=RUFLO_PY, verbose=False):
        self.lite, self.py = lite, py
        self.verbose = verbose
        self.ok = False
        self.reason = "not-started"
        self.tools = []
        self.proc = None
        self._inbox = {}
        self._errs = []
        self._lock = threading.Lock()
        self._id = 0
        self.last_error = None
        self._start()

    # -- 生命周期 --
    def _log(self, msg):
        if self.verbose:
            sys.stderr.write("[ruflo-bridge] %s\n" % msg)

    def _start(self):
        if not (os.path.exists(self.lite) and os.path.exists(self.py)):
            self.reason = "lite-or-python-missing"
            return
        os.makedirs(RUFLO_HOME, exist_ok=True)
        os.makedirs(RUFLO_WORK, exist_ok=True)
        env = dict(os.environ)
        # 关键：注入沙箱 HOME + CWD ⇒ 上游 node 把策略状态/DB 写进沙箱（激活 memory/agent 族）
        env["HOME"] = RUFLO_HOME
        env["RUFLO_LITE_CWD"] = RUFLO_WORK
        try:
            self.proc = subprocess.Popen(
                [self.py, self.lite],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=env,
            )
        except Exception as e:
            self.reason = "spawn-failed: %r" % (e,)
            return
        threading.Thread(target=self._reader, daemon=True).start()
        try:
            r = self._call("initialize", {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "cannjudge-memory-hub", "version": "1.0"}},
                timeout=self.HANDSHAKE_TIMEOUT)
            if not r or "result" not in r:
                self.reason = "initialize-failed"
                self._teardown()
                return
            self._notify("notifications/initialized")
            tl = self._call("tools/list", {}, timeout=self.HANDSHAKE_TIMEOUT)
            if tl and "result" in tl:
                self.tools = [t.get("name") for t in tl["result"].get("tools", [])]
            self.ok = True
            self.reason = "ok (%d tools)" % len(self.tools)
        except Exception as e:
            self.reason = "handshake-exception: %r" % (e,)
            self._teardown()

    def _teardown(self):
        try:
            if self.proc and self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        if self.proc:
            try:
                self.proc.terminate()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None

    def close(self):
        self._teardown()
        self.ok = False

    # -- IO --
    def _reader(self):
        try:
            for raw in self.proc.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                mid = obj.get("id")
                if mid is not None:
                    with self._lock:
                        self._inbox[mid] = obj
        except Exception as e:
            self._errs.append("reader: %r" % (e,))

    def _next_id(self):
        self._id += 1
        return self._id

    def _call(self, method, params=None, timeout=CALL_TIMEOUT):
        if self.proc is None:
            return None
        mid = self._next_id()
        msg = {"jsonrpc": "2.0", "id": mid, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except Exception as e:
            self.ok = False
            self.reason = "write-failed: %r" % (e,)
            return None
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if mid in self._inbox:
                    return self._inbox.pop(mid)
            time.sleep(0.05)
        self._errs.append("timeout: %s" % method)
        return None

    def _notify(self, method, params=None):
        if self.proc is None:
            return
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except Exception:
            pass

    def tool(self, name, arguments=None, timeout=CALL_TIMEOUT):
        """调用一个 MCP 工具；返回解析后的 payload（dict），失败返回 None。"""
        if not self.ok:
            return None
        if self.tools and name not in self.tools:
            self._log("tool %s not in allowlist" % name)
            return None
        r = self._call("tools/call", {"name": name, "arguments": arguments or {}},
                       timeout=timeout)
        if not r:
            return None
        if "error" in r:
            self.last_error = r["error"].get("message")
            self._log("%s error: %s" % (name, self.last_error))
            return None
        try:
            content = r["result"]["content"]
            txt = content[0]["text"]
            return json.loads(txt)
        except Exception:
            try:
                return r["result"]
            except Exception:
                return None

    # -- 语义化封装 --
    def memory_store(self, key, value, namespace=RUFLO_NAMESPACE, tags=None):
        args = {"key": key, "value": value, "namespace": namespace}
        if tags:
            args["tags"] = tags
        return self.tool("memory_store", args)

    def memory_retrieve(self, key, namespace=RUFLO_NAMESPACE):
        return self.tool("memory_retrieve", {"key": key, "namespace": namespace})

    def memory_search(self, query, namespace=RUFLO_NAMESPACE, limit=8):
        return self.tool("memory_search", {"query": query, "namespace": namespace, "limit": limit})

    def embeddings_generate(self, text):
        return self.tool("embeddings_generate", {"text": text})

    def embeddings_search(self, query, limit=8):
        return self.tool("embeddings_search", {"query": query, "limit": limit})

    def agent_spawn(self, agent_type="researcher", task="", name=None):
        args = {"agentType": agent_type, "task": task}
        if name:
            args["name"] = name
        return self.tool("agent_spawn", args)

    def agent_execute(self, agent_id, prompt):
        return self.tool("agent_execute", {"agentId": agent_id, "prompt": prompt})

    def agent_status(self, agent_id):
        return self.tool("agent_status", {"agentId": agent_id})

    def agent_list(self):
        return self.tool("agent_list", {})

    def agent_terminate(self, agent_id):
        return self.tool("agent_terminate", {"agentId": agent_id})

    def status(self):
        return {"ok": self.ok, "reason": self.reason,
                "tools": self.tools, "errors": self._errs[-5:]}


# ─────────────────────────── MemoryHub ───────────────────────────
class MemoryHub:
    def __init__(self, memory_dir=MEMORY_DIR, bridge=None, verbose=False):
        self.memory_dir = memory_dir
        self.verbose = verbose
        self.bridge = bridge
        self._cache = None

    # ---- 索引构建（本地） ----
    def _collect_docs(self):
        docs = []
        docs += parse_facts(os.path.join(self.memory_dir, "facts.md"))
        docs += parse_conclusions(os.path.join(self.memory_dir, "conclusions.md"))
        docs += parse_semantics(os.path.join(self.memory_dir, "semantics.jsonl"))
        docs += parse_ledger()
        return docs

    def _build_local_index(self, docs):
        N = len(docs)
        df = defaultdict(int)
        postings = {}
        doc_len = {}
        vectors = {}
        for d in docs:
            toks = tokenize(d.get("text_all") or d.get("text") or "")
            d["_toks"] = toks  # 暂存
            tf = Counter(toks)
            doc_len[d["id"]] = len(toks)
            for t in tf:
                df[t] += 1
            postings[d["id"]] = dict(tf)
            vectors[d["id"]] = _hash_vec(toks)
        avgdl = (sum(doc_len.values()) / N) if N else 1.0
        idf = {t: math.log(1 + (N - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        return {
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "N": N,
            "avgdl": avgdl,
            "doc_len": doc_len,
            "postings": postings,
            "idf": idf,
            "vectors": vectors,
            "docs": [{k: v for k, v in d.items() if k != "_toks"} for d in docs],
        }

    def _bm25(self, query, index, doc_ids=None):
        q = tokenize(query)
        N, avgdl = index["N"], index["avgdl"]
        k1, b = BM25_K1, BM25_B
        idf = index["idf"]
        scores = defaultdict(float)
        for t in q:
            if t not in idf:
                continue
            for did, tf in index["postings"].items():
                if did not in tf:
                    continue
                if doc_ids is not None and did not in doc_ids:
                    continue
                dl = index["doc_len"][did]
                f = tf[t]
                scores[did] += idf[t] * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))
        return scores

    def _vec_search(self, query, index, doc_ids=None):
        qv = _hash_vec(tokenize(query))
        out = {}
        for did, dv in index["vectors"].items():
            if doc_ids is not None and did not in doc_ids:
                continue
            out[did] = _cos_sparse(qv, dv)
        return out

    def _load_index(self):
        if self._cache is not None:
            return self._cache
        if os.path.exists(INDEX_CACHE):
            try:
                with open(INDEX_CACHE, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
                return self._cache
            except Exception:
                pass
        self._cache = self._build_local_index(self._collect_docs())
        return self._cache

    # ---- rebuild_index ----
    def rebuild_index(self, push_ruflo=True):
        """从本机 md/jsonl 全量构建索引；同步推 ruflo + 写 .index_cache.json。"""
        docs = self._collect_docs()
        index = self._build_local_index(docs)
        idx_by_id = {d["id"]: d for d in index["docs"]}

        pushed, failed = [], []
        if push_ruflo and self.bridge and self.bridge.ok:
            # 清空旧索引（memory_delete 逐 key）
            for d in index["docs"]:
                payload = self.bridge.memory_store(d["id"], (d.get("text_all") or "")[:4000],
                                                    tags=[d["type"]])
                if payload and payload.get("stored"):
                    pushed.append(d["id"])
                else:
                    failed.append(d["id"])
        index["ruflo"] = {"available": bool(self.bridge and self.bridge.ok),
                          "pushed": pushed, "failed": failed}
        with open(INDEX_CACHE, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=1)
        self._cache = index
        return {"docs": index["N"], "pushed": len(pushed), "failed": len(failed),
                "ruflo": index["ruflo"]["available"], "cache": INDEX_CACHE}

    # ---- ingest_round ----
    def ingest_round(self, round_no, plan, rec, verdict, conclusion=None):
        """半自动抽取 F/C/P/S 写回本机 md/jsonl 并同步索引。

        round_no : int
        plan     : dict(family, direction, file, target_tc, ...)
        rec      : dict(may contain avg, sid, prs, ts, ...)
        verdict  : str
        conclusion: optional dict(mark='VALID'|'INVALIDATED', text, evidence)
        """
        plan = plan or {}
        rec = rec or {}
        ts = rec.get("ts") or time.strftime("%Y-%m-%dT%H:%M:%S")
        family = plan.get("family", "")
        direction = (plan.get("direction") or "").strip()

        written = {"P": False, "F": [], "S": False, "C": False}

        # --- P 过程（追加 process.jsonl） ---
        proc = {"round": int(round_no), "label": "R%d" % round_no, "ts": ts,
                "family": family, "direction": direction[:400],
                "verdict": verdict, "avg": rec.get("avg"),
                "source": "ingest_round"}
        self._append_jsonl_unique(os.path.join(self.memory_dir, "process.jsonl"), proc,
                                  key=lambda r: (r.get("round"), r.get("verdict")))
        written["P"] = True

        # --- F 事实（若 rec 含可量化读数） ---
        if rec.get("avg") is not None:
            fid = "F-R%03d" % int(round_no)
            line = "- %s | round.%d.avg | `%s`（%s） | ingest round-%d" % (
                fid, int(round_no), rec.get("avg"), verdict, int(round_no))
            written["F"].append(self._append_md_unique(os.path.join(self.memory_dir, "facts.md"),
                                                       "- %s |" % fid, line))
        if rec.get("sid"):
            fid = "F-R%03d.sid" % int(round_no)
            line = "- %s | round.%d.sid | `%s` | ingest round-%d" % (
                fid, int(round_no), rec["sid"], int(round_no))
            written["F"].append(self._append_md_unique(os.path.join(self.memory_dir, "facts.md"),
                                                       "- %s |" % fid, line))

        # --- S 语义（每轮方向摘要） ---
        srec = {"id": "S-R%03d" % int(round_no), "kind": "direction",
                "title": "R%d · %s" % (int(round_no), family or "(无族)"),
                "text": direction[:1000], "tags": [family] if family else [],
                "status": verdict, "source": "ingest_round"}
        self._append_jsonl_unique(os.path.join(self.memory_dir, "semantics.jsonl"), srec,
                                  key=lambda r: r.get("id"))
        written["S"] = True

        # --- C 结论（可选） ---
        if conclusion:
            cid = conclusion.get("id") or "C-R%03d" % int(round_no)
            mark = conclusion.get("mark", "VALID")
            line = "- %s | [%s] | %s | 证据：%s | ingest round-%d" % (
                cid, mark, conclusion.get("text", ""), conclusion.get("evidence", ""),
                int(round_no))
            written["C"] = self._append_md_unique(
                os.path.join(self.memory_dir, "conclusions.md"),
                "- %s |" % cid, line)

        # --- 同步索引 ---
        rebuild = self.rebuild_index(push_ruflo=True)
        return {"written": written, "index": rebuild}

    def _append_jsonl_unique(self, path, rec, key):
        existing = parse_jsonl(path)
        for r in existing:
            try:
                if key(r) == key(rec):
                    return False
            except Exception:
                continue
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return True

    def _append_md_unique(self, path, marker, line):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                if marker in f.read():
                    return False
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        return True

    # ---- retrieve_context ----
    def retrieve_context(self, query, top_k=8):
        """固定检索协议：Top-K 的 F + C（高亮 ❌已否证）+ S 注入块。"""
        index = self._load_index()
        by_id = {d["id"]: d for d in index["docs"]}
        type_ids = defaultdict(set)
        for d in index["docs"]:
            type_ids[d["type"]].add(d["id"])

        def ranked_ids(types):
            ids = set()
            for t in types:
                ids |= type_ids.get(t, set())
            bm = self._bm25(query, index, doc_ids=ids)
            vec = self._vec_search(query, index, doc_ids=ids)
            maxb = max(bm.values()) if bm else 1.0
            sc = {}
            for did in ids:
                sc[did] = (bm.get(did, 0.0) / (maxb or 1.0)) + 0.3 * max(0.0, vec.get(did, 0.0))
            # ruflo 命中加权
            return sorted(sc.items(), key=lambda kv: kv[1], reverse=True)

        # ruflo 命中集合
        ruflo_hits = []
        if self.bridge and self.bridge.ok:
            p = self.bridge.memory_search(query, limit=top_k)
            if p:
                for r in (p.get("results") or []):
                    if r.get("key"):
                        ruflo_hits.append(r["key"])
        hit_set = set(ruflo_hits)

        fc_rank = ranked_ids(("F", "C"))
        s_rank = ranked_ids(("S",))

        def boost(items):
            return sorted(items, key=lambda kv: (kv[1] + (0.5 if kv[0] in hit_set else 0.0)),
                          reverse=True)

        fc = [(sc, by_id[did]) for did, sc in boost(fc_rank) if did in by_id][:top_k]
        s = [(sc, by_id[did]) for did, sc in boost(s_rank) if did in by_id][:max(3, top_k // 2)]

        lines = ["# §上下文注入块 · eigh 循环记忆（query=%r）" % query, ""]
        lines.append("## F 事实（Top）")
        for _, d in fc:
            if d["type"] == "F":
                lines.append("- `%s` %s = %s  ⟵ %s" % (d["id"], d.get("key", ""),
                                                       d.get("value", ""), d.get("source", "")))
        lines.append("")
        lines.append("## C 结论（★ ❌ 为已否证，勿重踩）")
        for _, d in fc:
            if d["type"] == "C":
                flag = "❌已否证" if d.get("invalidated") else "✅成立"
                ev = d.get("evidence", "")
                if ev.startswith("证据"):
                    ev = re.sub(r"^证据：?", "", ev)
                lines.append("- [%s] `%s` %s  ⟵ 证据：%s" % (flag, d["id"], d.get("text", ""), ev))
        lines.append("")
        lines.append("## S 语义（方向 / 失败模式 / 假设召回）")
        for _, d in s:
            lines.append("- `%s`【%s】%s :: %s" % (d["id"], d.get("kind", ""),
                                                   d.get("title", ""), (d.get("text", "") or "")[:200]))
        lines.append("")
        lines.append("## 检索元信息")
        lines.append("- 本机索引 docs=%d  ruflo=%s  ruflo_hits=%d" % (
            index["N"], "ok" if (self.bridge and self.bridge.ok) else "fallback-local",
            len(ruflo_hits)))
        return "\n".join(lines)

    # ---- redact_for_gemini ----
    @staticmethod
    def redact_for_gemini(text):
        """出网（Gemini 4 contributor 档）前脱敏。"""
        if text is None:
            return text
        redactions = []
        pats = [
            ("<REDACTED_EMAIL>", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
            ("<REDACTED_PHONE>", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
            ("<REDACTED_PHONE>", re.compile(r"(?<!\d)\d{3}[-\s]?\d{4}[-\s]?\d{4}(?!\d)")),
            # 个人路径（整条）：Windows 盘符路径（含中文名）+ WSL 挂载路径 + 显式 home
            ("<REDACTED_PATH>", re.compile(r"(?:[A-Za-z]:\\Users\\|/mnt/c/Users/)[^\s\"']+")),
            ("<REDACTED_PATH>", re.compile(r"(?:/home|/Users)/[^\s\"':]+")),
            # 凭据 / Key（先 Bearer，再前缀式，再 k=v 式）
            ("<REDACTED_KEY>", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-\.]{6,}")),
            ("<REDACTED_KEY>", re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")),
            ("<REDACTED_KEY>", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
            ("<REDACTED_KEY>", re.compile(r"(?i)\b(api[_\-]?key|secret|passwd|password|pwd|token)\b\s*[:=]\s*[\"']?[A-Za-z0-9_\-\.]{6,}")),
            # 24 位 hex UID（平台提交 id）
            ("<REDACTED_UID>", re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{24}(?![0-9a-fA-F])")),
        ]
        out = text
        for repl, pat in pats:
            out, n = pat.subn(repl, out)
            if n:
                redactions.append("%s x%d" % (repl, n))
        return out

    def status(self):
        idx = self._load_index()
        files = {}
        for p in (FACTS_MD, CONCL_MD, PROCESS_JSONL, SEMANTICS_JSONL):
            files[os.path.basename(p)] = os.path.getsize(p) if os.path.exists(p) else None
        return {
            "memory_dir": self.memory_dir,
            "index_cache": INDEX_CACHE if os.path.exists(INDEX_CACHE) else "(not built)",
            "docs": idx["N"],
            "by_type": dict(Counter(d["type"] for d in idx["docs"])),
            "source_files": files,
            "ruflo": self.bridge.status() if self.bridge else {"ok": False, "reason": "no-bridge"},
        }


# ─────────────────────────── CLI ───────────────────────────
def _print_status(hub):
    st = hub.status()
    print("=================== memory_hub status ===================")
    print("MEMORY_DIR   :", st["memory_dir"])
    print("INDEX_CACHE  :", st["index_cache"])
    print("docs total   :", st["docs"], " by_type:", st["by_type"])
    print("source files :")
    for k, v in st["source_files"].items():
        print("    %-16s %s" % (k, v))
    r = st["ruflo"]
    print("ruflo bridge : ok=%s reason=%s" % (r.get("ok"), r.get("reason")))
    if r.get("tools"):
        print("ruflo tools  : %d  sample=%s" % (len(r["tools"]), r["tools"][:8]))
    if r.get("errors"):
        print("ruflo errors :", r["errors"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="CANNJudge eigh 四型记忆中枢（M5）")
    ap.add_argument("--memory-dir", default=MEMORY_DIR)
    ap.add_argument("--no-ruflo", action="store_true", help="跳过 ruflo bridge（纯本地）")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("rebuild")
    q = sub.add_parser("query")
    q.add_argument("text")
    q.add_argument("--top-k", type=int, default=8)
    sub.add_parser("test-redact")
    sub.add_parser("test-agent")
    sub.add_parser("ingest-demo")

    ns = ap.parse_args(argv)

    bridge = None
    if not ns.no_ruflo:
        bridge = RufloLiteBridge(verbose=ns.verbose)
    hub = MemoryHub(memory_dir=ns.memory_dir, bridge=bridge, verbose=ns.verbose)

    try:
        if ns.cmd == "status":
            _print_status(hub)
        elif ns.cmd == "rebuild":
            res = hub.rebuild_index(push_ruflo=not ns.no_ruflo)
            print("[rebuild] docs=%(docs)d  ruflo=%(ruflo)s  pushed=%(pushed)d  failed=%(failed)d" % res)
            print("[rebuild] cache -> %s" % res["cache"])
        elif ns.cmd == "query":
            print(hub.retrieve_context(ns.text, top_k=ns.top_k))
        elif ns.cmd == "test-redact":
            sample = (
                "联系人 zhangsan@example.com / 13800138000；"
                "key=sk-ABCDEF0123456789abcdef，token: 'Bearer abcdef123456'；"
                "提交 UID 6ad09126aad397b6d9dacd6a；"
                "个人路径 /mnt/c/Users/汪子恒/Desktop/secret.txt 与 C:\\Users\\林小满\\a.txt。"
            )
            print("---- BEFORE ----")
            print(sample)
            print("---- AFTER ----")
            print(hub.redact_for_gemini(sample))
        elif ns.cmd == "test-agent":
            print("[test-agent] ruflo ok =", bridge.ok if bridge else False)
            if bridge and bridge.ok:
                sp = bridge.agent_spawn("researcher", "M5 接线连通性测试",
                                        name="t3-m5-probe")
                print("[test-agent] spawn ->", json.dumps(sp, ensure_ascii=False)[:400])
                lst = bridge.agent_list()
                print("[test-agent] list  ->", json.dumps(lst, ensure_ascii=False)[:400])
                aid = (sp or {}).get("agentId")
                if aid:
                    print("[test-agent] status->", json.dumps(bridge.agent_status(aid),
                                                              ensure_ascii=False)[:300])
                    print("[test-agent] termi ->", json.dumps(bridge.agent_terminate(aid),
                                                              ensure_ascii=False)[:300])
            else:
                print("[test-agent] 优雅回退：ruflo 不可用，已跳过（本地索引不受影响）")
        elif ns.cmd == "ingest-demo":
            res = hub.ingest_round(
                999,
                {"family": "demo-family", "direction": "M5 ingest_round 自检方向"},
                {"avg": 1.0, "sid": "demo-sid-0000", "ts": "2026-10-16T00:00:00"},
                "demo-verdict",
                conclusion={"id": "C-R999", "mark": "VALID",
                            "text": "ingest_round 自检结论", "evidence": "CLI ingest-demo"},
            )
            print(json.dumps(res, ensure_ascii=False, indent=1))
    finally:
        if bridge:
            bridge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
