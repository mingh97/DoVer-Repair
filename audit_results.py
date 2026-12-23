"""Recompute outcomes from minimal milestone records without loading a runtime."""
import json
from collections import Counter
from pathlib import Path
from scripts.run_local_repair_search import summarize_evaluation, compare_progress


def summary(row):
    states = row["states"]
    if not states or set(states) - {"achieved", "partial", "missed"}:
        raise ValueError("Invalid milestone statuses")
    if type(row["success"]) is not bool:
        raise ValueError("Expected a boolean assessment")
    return summarize_evaluation({"result": {
        "milestone_progress": [{"order": i, "status": s} for i, s in enumerate(states, 1)],
        "new_path_assessment": {"is_successful": row["success"]},
    }})


def audit(records):
    counts, changes, seen = Counter(), [], set()
    total = 0
    for row in records:
        sid = row["scenario"]
        base = summary(row["baseline"])
        if sid in seen or base["is_successful"] or not row["attempts"]:
            raise ValueError("Expected distinct failed baselines with replay attempts")
        seen.add(sid)
        for index, attempt in enumerate(row["attempts"], 1):
            if index != attempt["attempt"] or len(row["baseline"]["states"]) != len(attempt["states"]):
                raise ValueError("Inconsistent attempt order or milestone count")
            total += 1
            result = compare_progress(base, summary(attempt))
            if result["reason"] != attempt["recorded_reason"]:
                changes.append((sid, index, attempt["recorded_reason"], result["reason"]))
            if result["has_progress"] and index != len(row["attempts"]):
                raise ValueError("Unexpected replay after progress")
        outcome = "answer_success" if attempt["success"] else (
            "progress_only" if result["has_progress"] else "no_progress")
        counts[outcome] += 1
    return dict(scenarios=len(seen), attempts=total, outcomes=dict(counts), reason_changes=changes)


if __name__ == "__main__":
    path = Path(__file__).parent / "examples/results.json"
    print(json.dumps(audit(json.loads(path.read_text(encoding="utf-8"))), indent=2))
