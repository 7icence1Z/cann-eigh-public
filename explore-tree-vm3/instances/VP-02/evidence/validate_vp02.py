#!/usr/bin/env python3
"""Validate VP-02 result schema and J1/J2/J3 evidence consistency."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
evidence = root / "evidence"
result = json.loads((root / "result.json").read_text(encoding="utf-8"))
mapping = json.loads((evidence / "j1-mapping-check.json").read_text(encoding="utf-8"))
experiment = json.loads((evidence / "group-cap.json").read_text(encoding="utf-8"))
assert set(result) == {"vp", "verdict", "evidence", "artifacts", "cost_tokens_est", "notes"}
assert result["vp"] == "VP-02" and result["verdict"] == "PASS"
assert mapping["j1_pass"] and mapping["coverage_total"] == 50
assert mapping["counts"]["7789"]["mapped_ids"] == 37
assert mapping["counts"]["8080"]["mapped_ids"] == 13
assert len(experiment["groups"]) == 3 and experiment["concurrency"] == 2
assert experiment["rollback_ok"] is True
assert experiment["caps_before"] == experiment["caps_final"]
for group in experiment["experiments"]:
    assert len(group["requests"]) == 2 and group["e429"] == 0
    assert all(request.get("code") is not None for request in group["requests"])
    assert all(request["code"] != 429 for request in group["requests"])
assert len((root / "notes.md").read_text(encoding="utf-8").splitlines()) in range(3, 11)
print("PASS: result schema; J1=50/50; J2=3 groups x 2 requests, 429=0; J3 rollback_ok=true and group_caps identical")
