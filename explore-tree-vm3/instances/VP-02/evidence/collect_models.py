#!/usr/bin/env python3
"""只读采集 VP-02 两个模型目录并输出摘要证据。"""
import json
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
summary = {"method": "curl --noproxy '*' GET /v1/models; read-only, no chat calls", "endpoints": {}}
for port in ("7789", "8080"):
    url = f"http://127.0.0.1:{port}/v1/models"
    proc = subprocess.run(
        ["curl", "-sS", "--noproxy", "*", "-w", "\\nHTTP_CODE=%{http_code}\\n", url],
        capture_output=True, text=True, check=False,
    )
    text = proc.stdout
    marker = "\nHTTP_CODE="
    body, _, tail = text.rpartition(marker)
    code = tail.strip()
    raw = OUT / f"models-{port}.json"
    raw.write_text(body, encoding="utf-8")
    item = {"url": url, "curl_exit": proc.returncode, "http_code": code}
    try:
        data = json.loads(body)
        ids = [row.get("id") for row in data.get("data", [])]
        item.update({"valid_json": True, "model_count": len(ids), "unique_ids": len(set(ids)), "model_ids": ids})
    except Exception as exc:
        item.update({"valid_json": False, "parse_error": str(exc)})
    if proc.stderr:
        item["stderr"] = proc.stderr[-500:]
    summary["endpoints"][port] = item
(OUT / "model-discovery.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({port: {k: v for k, v in info.items() if k != "model_ids"} for port, info in summary["endpoints"].items()}, ensure_ascii=False))
