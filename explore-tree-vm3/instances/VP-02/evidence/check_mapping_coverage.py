#!/usr/bin/env python3
"""Machine-check endpoint/model mapping coverage for VP-02."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
mapping = (root / "proposed-same-source-groups.yaml").read_text(encoding="utf-8")
counts = {}
all_ok = True
for port, expected in (("7789", 37), ("8080", 13)):
    payload = json.loads((root / f"models-{port}.json").read_text(encoding="utf-8"))
    ids = [model["id"] for model in payload["data"]]
    missing = [model_id for model_id in ids if f"    model: {json.dumps(model_id, ensure_ascii=False)}" not in mapping]
    counts[port] = {"directory_ids": len(ids), "mapped_ids": len(ids) - len(missing), "missing_ids": missing}
    all_ok = all_ok and len(ids) == expected and len(set(ids)) == expected and not missing
result = {"command": "python3 instances/VP-02/evidence/check_mapping_coverage.py", "counts": counts,
          "coverage_total": sum(row["mapped_ids"] for row in counts.values()), "expected_total": 50,
          "j1_pass": all_ok and sum(row["mapped_ids"] for row in counts.values()) == 50}
(root / "j1-mapping-check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
