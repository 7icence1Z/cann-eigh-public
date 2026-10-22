#!/usr/bin/env python3
"""验证 VP-02 必需产物、schema 与目录映射覆盖。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
result = json.loads((ROOT / "result.json").read_text(encoding="utf-8"))
assert set(result) == {"vp", "verdict", "evidence", "artifacts", "cost_tokens_est", "notes"}
assert result["vp"] == "VP-02"
assert result["verdict"] in {"PASS", "FAIL", "INCONCLUSIVE"}
assert isinstance(result["evidence"], list) and result["evidence"]
assert isinstance(result["artifacts"], list)
assert isinstance(result["cost_tokens_est"], int)
summary = json.loads((EVIDENCE / "mapping-summary.json").read_text(encoding="utf-8"))
discovery = json.loads((EVIDENCE / "model-discovery.json").read_text(encoding="utf-8"))
mapping_path = EVIDENCE / "proposed-same-source-groups.yaml"
mapping = mapping_path.read_text(encoding="utf-8")
assert summary["mapping_rows"] == 50
assert summary["rows_by_endpoint"] == {"7789": 37, "8080": 13}
for port, count in (("7789", 37), ("8080", 13)):
    endpoint = discovery["endpoints"][port]
    assert endpoint["http_code"] == "200" and endpoint["valid_json"] is True
    assert endpoint["model_count"] == count and endpoint["unique_ids"] == count
    raw = json.loads((EVIDENCE / f"models-{port}.json").read_text(encoding="utf-8"))
    for item in raw["data"]:
        assert f'    model: {json.dumps(item["id"], ensure_ascii=False)}' in mapping
assert mapping.count("    same_source_group: unverified-endpoint-") == 50
notes = (ROOT / "notes.md").read_text(encoding="utf-8").splitlines()
assert 3 <= len(notes) <= 10
assert result["verdict"] == "INCONCLUSIVE"
print("PASS: result schema valid; 50/50 endpoint-model mapping rows covered; raw directories match 37+13; notes lines=", len(notes))
