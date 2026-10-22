#!/usr/bin/env python3
"""从只读目录 JSON 生成端点级候选 same_source_group 映射，不声称账号归属。"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
counts = Counter()
rows = []
for port in ("7789", "8080"):
    payload = json.loads((ROOT / f"models-{port}.json").read_text(encoding="utf-8"))
    group = f"unverified-endpoint-{port}"
    for model in payload.get("data", []):
        model_id = model.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise SystemExit(f"invalid model id at endpoint {port}: {model!r}")
        counts[group] += 1
        rows.append((port, model_id, group))
lines = [
    "# 仅基于 API endpoint 的同源组候选，不代表已审计的独立 provider 账号映射。",
    "# 每一行对应 endpoint+model id；重复 model id 若出现在不同 endpoint，分别保留。",
    "channels:",
]
for port, model_id, group in rows:
    lines.extend([
        f'  - base_url: "http://127.0.0.1:{port}/v1"',
        f'    model: {json.dumps(model_id, ensure_ascii=False)}',
        f'    same_source_group: {group}',
        "    max_inflight: 1",
    ])
(ROOT / "proposed-same-source-groups.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
summary = {
    "mapping_rows": len(rows),
    "rows_by_endpoint": {port: sum(1 for p, _, _ in rows if p == port) for port in ("7789", "8080")},
    "candidate_group_model_counts": dict(counts),
    "groups_at_or_above_8_models": sorted(group for group, count in counts.items() if count >= 8),
    "model_id_unique_count_across_endpoints": len({model_id for _, model_id, _ in rows}),
    "coverage_definition": "100% of endpoint+model_id entries returned by the two /v1/models endpoints; not proof of upstream account inventory",
    "independent_provider_account_count": None,
    "interpretation": "endpoint-level same_source_group candidates only; API directory does not expose auditable upstream account ownership",
}
(ROOT / "mapping-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False))
