#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DEFAULT_MILESTONE_MODEL = "gpt-4o"
DEFAULT_ROOT_CAUSE_MODEL = "gpt-5.1"
DEFAULT_REPAIR_MODEL = "gpt-5.1"


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def coerce_path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def now_timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def run_python_script(script_name: str, args: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(SCRIPTS_DIR / script_name), *args]
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    return subprocess.run(
        command,
        cwd=str(cwd or PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def parse_json_from_stdout(stdout: str) -> Dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        raise ValueError("subprocess returned empty stdout")
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def try_parse_json_from_stdout(stdout: str) -> Optional[Dict[str, Any]]:
    try:
        return parse_json_from_stdout(stdout)
    except Exception:
        return None


def read_path_from_stdout(stdout: str) -> Path:
    text = (stdout or "").strip()
    if not text:
        raise ValueError("subprocess returned empty stdout")
    line = text.splitlines()[-1].strip()
    if not line:
        raise ValueError("subprocess returned empty last line")
    if line.startswith("{") and line.endswith("}"):
        payload = try_parse_json_from_stdout(line)
        if isinstance(payload, dict):
            error = payload.get("error")
            if error:
                raise RuntimeError(str(error))
            raise RuntimeError(json.dumps(payload, ensure_ascii=False))
    return coerce_path(line)


def find_milestone_statuses(evaluation_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    result = evaluation_payload.get("result")
    if not isinstance(result, dict):
        return []
    progress = result.get("milestone_progress")
    if isinstance(progress, list):
        return [item for item in progress if isinstance(item, dict)]
    return []


def summarize_evaluation(evaluation_payload: Dict[str, Any]) -> Dict[str, Any]:
    statuses = find_milestone_statuses(evaluation_payload)
    completed_count = 0
    partial_count = 0
    missed_count = 0
    achieved_frontier = 0
    ordered_statuses: List[Dict[str, Any]] = []
    status_by_order: Dict[int, str] = {}

    for item in statuses:
        order = item.get("order")
        raw_status = str(item.get("status") or "").strip().lower()
        if raw_status in {"completed", "achieved"}:
            status = "achieved"
        elif raw_status == "partial":
            status = "partial"
        else:
            status = "missed"
        ordered_statuses.append(
            {
                "order": order,
                "status": status,
                "milestone": item.get("milestone"),
                "evidence": item.get("evidence"),
            }
        )
        if isinstance(order, int):
            status_by_order[order] = status
        if status == "achieved":
            completed_count += 1
            if isinstance(order, int):
                achieved_frontier = max(achieved_frontier, order)
        elif status == "partial":
            partial_count += 1
        else:
            missed_count += 1

    return {
        "completed_count": completed_count,
        "partial_count": partial_count,
        "missed_count": missed_count,
        "achieved_frontier": achieved_frontier,
        "milestone_statuses": ordered_statuses,
        "status_by_order": status_by_order,
        "is_successful": bool((evaluation_payload.get("result") or {}).get("new_path_assessment", {}).get("is_successful")),
    }


def compare_progress(old_summary: Dict[str, Any], new_summary: Dict[str, Any]) -> Dict[str, Any]:
    old_completed = int(old_summary.get("completed_count", 0))
    new_completed = int(new_summary.get("completed_count", 0))
    old_achieved_frontier = int(old_summary.get("achieved_frontier", 0))
    new_achieved_frontier = int(new_summary.get("achieved_frontier", 0))
    old_status_by_order = old_summary.get("status_by_order") or {}
    new_status_by_order = new_summary.get("status_by_order") or {}
    old_successful = bool(old_summary.get("is_successful"))
    new_successful = bool(new_summary.get("is_successful"))

    if new_successful and not old_successful:
        return {
            "has_progress": True,
            "reason": "task_newly_successful",
            "old": old_summary,
            "new": new_summary,
        }
    if new_achieved_frontier > old_achieved_frontier:
        return {
            "has_progress": True,
            "reason": "achieved_frontier_increased",
            "old": old_summary,
            "new": new_summary,
        }
    if new_achieved_frontier < old_achieved_frontier:
        return {
            "has_progress": False,
            "reason": "achieved_frontier_regressed",
            "old": old_summary,
            "new": new_summary,
        }
    if new_achieved_frontier == old_achieved_frontier:
        next_idx = old_achieved_frontier + 1
        old_next_status = str(old_status_by_order.get(next_idx, "missed"))
        new_next_status = str(new_status_by_order.get(next_idx, "missed"))
        if old_next_status == "missed" and new_next_status == "partial":
            return {
                "has_progress": True,
                "reason": "next_milestone_partial_improved",
                "old": old_summary,
                "new": new_summary,
            }
        if old_next_status == "partial" and new_next_status == "missed":
            return {
                "has_progress": False,
                "reason": "next_milestone_partial_regressed",
                "old": old_summary,
                "new": new_summary,
            }
    if new_completed > old_completed:
        return {
            "has_progress": True,
            "reason": "completed_count_increased",
            "old": old_summary,
            "new": new_summary,
        }
    if new_completed < old_completed:
        return {
            "has_progress": False,
            "reason": "completed_count_regressed",
            "old": old_summary,
            "new": new_summary,
        }
    return {
        "has_progress": False,
        "reason": "no_progress",
        "old": old_summary,
        "new": new_summary,
    }


def copy_artifact_if_exists(source: Optional[Path], target: Path) -> Optional[Path]:
    if source is None or not source.exists():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    return target


def normalize_usage(usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    payload = usage if isinstance(usage, dict) else {}
    prompt_tokens = int(payload.get("prompt_tokens", 0) or 0)
    completion_tokens = int(payload.get("completion_tokens", 0) or 0)
    total_tokens = int(payload.get("total_tokens", prompt_tokens + completion_tokens) or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def add_usage(total: Dict[str, int], usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    normalized = normalize_usage(usage)
    total["prompt_tokens"] += normalized["prompt_tokens"]
    total["completion_tokens"] += normalized["completion_tokens"]
    total["total_tokens"] += normalized["total_tokens"]
    return normalized


def extract_milestone_pipeline_usage(pipeline_payload: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    extraction_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    evaluation_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    extraction_output_path = pipeline_payload.get("extraction_output_path")
    if extraction_output_path:
        extraction_payload = read_json(coerce_path(str(extraction_output_path)))
        extraction_usage = normalize_usage(extraction_payload.get("usage"))

    evaluation_output_path = pipeline_payload.get("evaluation_output_path")
    if evaluation_output_path:
        evaluation_payload = read_json(coerce_path(str(evaluation_output_path)))
        evaluation_usage = normalize_usage(evaluation_payload.get("usage"))

    combined_usage = {
        "prompt_tokens": extraction_usage["prompt_tokens"] + evaluation_usage["prompt_tokens"],
        "completion_tokens": extraction_usage["completion_tokens"] + evaluation_usage["completion_tokens"],
        "total_tokens": extraction_usage["total_tokens"] + evaluation_usage["total_tokens"],
    }
    return {
        "extraction": extraction_usage,
        "evaluation": evaluation_usage,
        "combined": combined_usage,
    }


def run_milestone_pipeline(
    scenario: str,
    round_id: str,
    hist_path: Path,
    model: str,
    human_annotation_steps_file: Optional[Path] = None,
    milestone_source_file: Optional[Path] = None,
) -> Dict[str, Any]:
    args = [
        "--scenario",
        scenario,
        "--round",
        round_id,
        "--hist-path",
        str(hist_path),
        "--model",
        model,
    ]
    if human_annotation_steps_file is not None:
        args.extend(["--human-annotation-steps-file", str(human_annotation_steps_file)])
    if milestone_source_file is not None:
        args.extend(["--milestone-source-file", str(milestone_source_file)])

    proc = run_python_script("run_milestone_pipeline.py", args)
    if proc.returncode != 0:
        raise RuntimeError(
            f"run_milestone_pipeline.py failed with code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    payload = parse_json_from_stdout(proc.stdout)
    return {
        "command": [sys.executable, str(SCRIPTS_DIR / "run_milestone_pipeline.py"), *args],
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "payload": payload,
    }


def run_root_cause(scenario: str, hist_path: Path, model: str, attempt_index: int = 1) -> Dict[str, Any]:
    args = [
        "--scenario",
        scenario,
        "--hist-path",
        str(hist_path),
        "--model",
        model,
        "--attempt-index",
        str(attempt_index),
    ]
    proc = run_python_script("root_cause2.py", args)
    if proc.returncode != 0:
        raise RuntimeError(f"root_cause2.py failed with code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    stdout_payload = try_parse_json_from_stdout(proc.stdout)
    if isinstance(stdout_payload, dict) and stdout_payload.get("error"):
        raise RuntimeError(
            f"root_cause2.py returned error payload: {stdout_payload.get('error')}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    out_path = read_path_from_stdout(proc.stdout)
    return {
        "command": [sys.executable, str(SCRIPTS_DIR / "root_cause2.py"), *args],
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "output_path": out_path,
        "payload": read_json(out_path),
    }


def run_local_repair_generation(scenario: str, hist_path: Path, root_cause_path: Path, candidate_id: int, model: str) -> Dict[str, Any]:
    args = [
        "--scenario",
        scenario,
        "--hist-path",
        str(hist_path),
        "--root-cause-path",
        str(root_cause_path),
        "--candidate-id",
        str(candidate_id),
        "--model",
        model,
    ]
    proc = run_python_script("local_repair_generator.py", args)
    if proc.returncode != 0:
        raise RuntimeError(
            f"local_repair_generator.py failed with code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    stdout_payload = try_parse_json_from_stdout(proc.stdout)
    if isinstance(stdout_payload, dict) and stdout_payload.get("error"):
        raise RuntimeError(
            f"local_repair_generator.py returned error payload: {stdout_payload.get('error')}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    out_path = read_path_from_stdout(proc.stdout)
    return {
        "command": [sys.executable, str(SCRIPTS_DIR / "local_repair_generator.py"), *args],
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "output_path": out_path,
        "payload": read_json(out_path),
    }


def run_manual_local_repair(
    scenario: str,
    round_id: str,
    repair_json_path: Path,
    history_pickle: Path,
    cache_pickle: Path,
    repair_id: int,
    output_dir: Path,
    port: str,
) -> Dict[str, Any]:
    output_history_pickle = output_dir / f"scenario_{scenario}_manual_history.pickle"
    output_cache_pickle = output_dir / f"scenario_{scenario}_manual_cache.pickle"
    output_history_json = output_dir / f"scenario_{scenario}_manual_history.json"
    output_logs_json = output_dir / f"scenario_{scenario}_manual_logs.json"
    args = [
        "--scenario",
        scenario,
        "--round",
        round_id,
        "--repair-json",
        str(repair_json_path),
        "--history-pickle",
        str(history_pickle),
        "--cache-pickle",
        str(cache_pickle),
        "--repair-id",
        str(repair_id),
        "--output-history-pickle",
        str(output_history_pickle),
        "--output-cache-pickle",
        str(output_cache_pickle),
        "--output-history-json",
        str(output_history_json),
        "--output-logs-json",
        str(output_logs_json),
        "--port",
        port,
    ]
    proc = run_python_script("manual_local_repair.py", args)
    if proc.returncode != 0:
        raise RuntimeError(
            f"manual_local_repair.py failed with code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    payload = parse_json_from_stdout(proc.stdout)
    return {
        "command": [sys.executable, str(SCRIPTS_DIR / "manual_local_repair.py"), *args],
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "payload": payload,
    }


def select_ranked_candidates(root_cause_payload: Dict[str, Any], max_root_cause_candidates: int) -> List[Dict[str, Any]]:
    ranked = ((root_cause_payload.get("adjudication_stage") or {}).get("root_cause_candidates") or [])
    if not isinstance(ranked, list):
        return []
    candidates = [item for item in ranked if isinstance(item, dict)]
    candidates.sort(key=lambda item: int(item.get("rank", 10**9)))
    return candidates[:max_root_cause_candidates]


def copy_baseline_artifacts(
    baseline_dir: Path,
    extraction_output_path: Optional[Path],
    evaluation_output_path: Path,
    root_cause_output_path: Path,
) -> Dict[str, Optional[str]]:
    copied: Dict[str, Optional[str]] = {
        "extraction": None,
        "evaluation": None,
        "root_cause": None,
    }
    if extraction_output_path is not None and extraction_output_path.exists():
        copied_path = baseline_dir / extraction_output_path.name
        copy_artifact_if_exists(extraction_output_path, copied_path)
        copied["extraction"] = str(copied_path)
    copied_eval_path = baseline_dir / evaluation_output_path.name
    copy_artifact_if_exists(evaluation_output_path, copied_eval_path)
    copied["evaluation"] = str(copied_eval_path)
    copied_root_cause_path = baseline_dir / root_cause_output_path.name
    copy_artifact_if_exists(root_cause_output_path, copied_root_cause_path)
    copied["root_cause"] = str(copied_root_cause_path)
    return copied


def main() -> None:
    ap = argparse.ArgumentParser(description="Run local repair search with milestone-based stopping criterion")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--round", required=True)
    ap.add_argument("--hist-path", required=True, help="Original failed history JSON path")
    ap.add_argument("--history-pickle", required=True, help="Original failed history pickle path")
    ap.add_argument("--cache-pickle", required=True, help="Original failed cache pickle path")
    ap.add_argument("--human-annotation-steps-file", required=True, help="Human annotation steps txt path")
    ap.add_argument("--output-dir", default=None, help="Directory for consolidated search artifacts")
    ap.add_argument("--search-name", default=None, help="Optional output subdirectory name under logs/scenario_{id}/{round}/")
    ap.add_argument("--milestone-model", default=DEFAULT_MILESTONE_MODEL)
    ap.add_argument("--root-cause-model", default=DEFAULT_ROOT_CAUSE_MODEL)
    ap.add_argument("--repair-model", default=DEFAULT_REPAIR_MODEL)
    ap.add_argument("--max-root-cause-candidates", type=int, default=2)
    ap.add_argument("--max-repairs-per-candidate", type=int, default=2)
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--base-port", type=int, default=8081)
    args = ap.parse_args()

    scenario = str(args.scenario).strip()
    round_id = str(args.round).strip()
    hist_path = coerce_path(args.hist_path)
    history_pickle = coerce_path(args.history_pickle)
    cache_pickle = coerce_path(args.cache_pickle)
    human_annotation_steps_file = coerce_path(args.human_annotation_steps_file)

    if not hist_path.exists():
        raise SystemExit(f"history json not found: {hist_path}")
    if not history_pickle.exists():
        raise SystemExit(f"history pickle not found: {history_pickle}")
    if not cache_pickle.exists():
        raise SystemExit(f"cache pickle not found: {cache_pickle}")
    if not human_annotation_steps_file.exists():
        raise SystemExit(f"human annotation steps file not found: {human_annotation_steps_file}")

    default_parent = PROJECT_ROOT / "logs" / f"scenario_{scenario}" / round_id
    search_name = args.search_name or "search_run_1"
    output_dir = coerce_path(args.output_dir) if args.output_dir else (default_parent / search_name).resolve()
    baseline_dir = output_dir / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)

    search_summary_path = output_dir / "search_summary.json"
    search_summary: Dict[str, Any] = {
        "status": "running",
        "started_at": now_timestamp(),
        "scenario": scenario,
        "round": round_id,
        "inputs": {
            "hist_path": str(hist_path),
            "history_pickle": str(history_pickle),
            "cache_pickle": str(cache_pickle),
            "human_annotation_steps_file": str(human_annotation_steps_file),
        },
        "models": {
            "milestone_model": args.milestone_model,
            "root_cause_model": args.root_cause_model,
            "repair_model": args.repair_model,
        },
        "limits": {
            "max_root_cause_candidates": args.max_root_cause_candidates,
            "max_repairs_per_candidate": args.max_repairs_per_candidate,
            "max_attempts": args.max_attempts,
        },
        "output_dir": str(output_dir),
        "token_usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "by_stage": {
                "baseline_milestone_pipeline": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "baseline_root_cause": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "repair_generation": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "reevaluation_milestone_pipeline": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        },
        "baseline": {},
        "attempts": [],
        "final_result": None,
    }
    write_json(search_summary_path, search_summary)

    try:
        baseline_pipeline = run_milestone_pipeline(
            scenario=scenario,
            round_id=round_id,
            hist_path=hist_path,
            model=args.milestone_model,
            human_annotation_steps_file=human_annotation_steps_file,
        )
        baseline_payload = baseline_pipeline["payload"]
        baseline_extraction_output_path = baseline_payload.get("extraction_output_path")
        baseline_evaluation_output_path = baseline_payload.get("evaluation_output_path")
        if baseline_evaluation_output_path is None:
            raise RuntimeError("baseline milestone pipeline did not return evaluation_output_path")

        baseline_extraction_path = coerce_path(baseline_extraction_output_path) if baseline_extraction_output_path else None
        baseline_evaluation_path = coerce_path(baseline_evaluation_output_path)
        baseline_evaluation_payload = read_json(baseline_evaluation_path)
        baseline_summary = summarize_evaluation(baseline_evaluation_payload)
        baseline_milestone_usage = extract_milestone_pipeline_usage(baseline_payload)
        add_usage(search_summary["token_usage"], baseline_milestone_usage["combined"])
        search_summary["token_usage"]["by_stage"]["baseline_milestone_pipeline"] = baseline_milestone_usage["combined"]

        root_cause_run = run_root_cause(scenario=scenario, hist_path=hist_path, model=args.root_cause_model, attempt_index=1)
        root_cause_path = Path(root_cause_run["output_path"]).resolve()
        root_cause_payload = root_cause_run["payload"]
        root_cause_usage = normalize_usage((root_cause_payload.get("usage") or {}))
        add_usage(search_summary["token_usage"], root_cause_usage)
        search_summary["token_usage"]["by_stage"]["baseline_root_cause"] = root_cause_usage

        baseline_copies = copy_baseline_artifacts(
            baseline_dir=baseline_dir,
            extraction_output_path=baseline_extraction_path,
            evaluation_output_path=baseline_evaluation_path,
            root_cause_output_path=root_cause_path,
        )

        search_summary["baseline"] = {
            "milestone_pipeline": {
                "command": baseline_pipeline["command"],
                "extraction_output_path": str(baseline_extraction_path) if baseline_extraction_path else None,
                "evaluation_output_path": str(baseline_evaluation_path),
                "token_usage": baseline_milestone_usage,
            },
            "root_cause": {
                "command": root_cause_run["command"],
                "output_path": str(root_cause_path),
                "token_usage": root_cause_usage,
            },
            "copied_artifacts": baseline_copies,
            "evaluation_summary": baseline_summary,
        }
        write_json(search_summary_path, search_summary)

        ranked_candidates = select_ranked_candidates(root_cause_payload, args.max_root_cause_candidates)
        if not ranked_candidates:
            raise RuntimeError("no adjudicated root cause candidates found")

        attempt_counter = 0
        final_result: Optional[Dict[str, Any]] = None

        for candidate in ranked_candidates:
            candidate_id = int(candidate.get("candidate_id"))
            candidate_rank = int(candidate.get("rank", candidate_id))
            candidate_dir = output_dir / f"candidate_{candidate_rank}"
            candidate_dir.mkdir(parents=True, exist_ok=True)

            repair_generation_run = run_local_repair_generation(
                scenario=scenario,
                hist_path=hist_path,
                root_cause_path=root_cause_path,
                candidate_id=candidate_id,
                model=args.repair_model,
            )
            repair_json_path = Path(repair_generation_run["output_path"]).resolve()
            repair_payload = repair_generation_run["payload"]
            repair_generation_usage = normalize_usage(repair_payload.get("usage"))
            add_usage(search_summary["token_usage"], repair_generation_usage)
            add_usage(search_summary["token_usage"]["by_stage"]["repair_generation"], repair_generation_usage)
            repairs = repair_payload.get("repairs") or []
            if not isinstance(repairs, list):
                repairs = []
            repairs = [item for item in repairs if isinstance(item, dict)]
            repairs = repairs[: args.max_repairs_per_candidate]

            copied_repair_path = candidate_dir / repair_json_path.name
            copy_artifact_if_exists(repair_json_path, copied_repair_path)

            if not repairs:
                search_summary["attempts"].append(
                    {
                        "attempt_type": "repair_generation_only",
                        "candidate_id": candidate_id,
                        "candidate_rank": candidate_rank,
                        "candidate": candidate,
                        "repair_json_path": str(repair_json_path),
                        "repair_count": 0,
                        "token_usage": repair_generation_usage,
                        "status": "skipped_no_repairs",
                    }
                )
                write_json(search_summary_path, search_summary)
                continue

            for repair in repairs:
                if attempt_counter >= args.max_attempts:
                    break
                attempt_counter += 1
                repair_id = int(repair.get("repair_id"))
                repair_dir = candidate_dir / f"repair_{repair_id}"
                repair_dir.mkdir(parents=True, exist_ok=True)
                port = str(args.base_port + attempt_counter - 1)

                manual_repair_run = run_manual_local_repair(
                    scenario=scenario,
                    round_id=round_id,
                    repair_json_path=repair_json_path,
                    history_pickle=history_pickle,
                    cache_pickle=cache_pickle,
                    repair_id=repair_id,
                    output_dir=repair_dir,
                    port=port,
                )
                manual_payload = manual_repair_run["payload"]
                output_history_json = coerce_path(str(manual_payload["output_history_json"]))
                output_history_pickle = coerce_path(str(manual_payload["output_history_pickle"]))
                output_cache_pickle = coerce_path(str(manual_payload["output_cache_pickle"]))
                output_logs_json = coerce_path(str(manual_payload["output_logs_json"]))

                reevaluation_run = run_milestone_pipeline(
                    scenario=scenario,
                    round_id=round_id,
                    hist_path=output_history_json,
                    model=args.milestone_model,
                    milestone_source_file=baseline_extraction_path,
                )
                reevaluation_payload = reevaluation_run["payload"]
                reevaluation_output_path_value = reevaluation_payload.get("evaluation_output_path")
                if reevaluation_output_path_value is None:
                    raise RuntimeError("reevaluation pipeline did not return evaluation_output_path")
                reevaluation_output_path = coerce_path(reevaluation_output_path_value)
                reevaluation_json = read_json(reevaluation_output_path)
                reevaluation_summary = summarize_evaluation(reevaluation_json)
                reevaluation_usage = extract_milestone_pipeline_usage(reevaluation_payload)
                add_usage(search_summary["token_usage"], reevaluation_usage["combined"])
                add_usage(search_summary["token_usage"]["by_stage"]["reevaluation_milestone_pipeline"], reevaluation_usage["combined"])
                progress = compare_progress(baseline_summary, reevaluation_summary)

                trial_summary = {
                    "attempt_index": attempt_counter,
                    "candidate_id": candidate_id,
                    "candidate_rank": candidate_rank,
                    "candidate": candidate,
                    "repair_id": repair_id,
                    "repair": repair,
                    "repair_json_path": str(repair_json_path),
                    "repair_generation_token_usage": repair_generation_usage,
                    "manual_repair": {
                        "command": manual_repair_run["command"],
                        "result": manual_payload,
                    },
                    "reevaluation": {
                        "command": reevaluation_run["command"],
                        "evaluation_output_path": str(reevaluation_output_path),
                        "token_usage": reevaluation_usage,
                        "summary": reevaluation_summary,
                    },
                    "progress": progress,
                }
                write_json(repair_dir / "trial_summary.json", trial_summary)

                attempt_record = {
                    "attempt_index": attempt_counter,
                    "candidate_id": candidate_id,
                    "candidate_rank": candidate_rank,
                    "critical_step": candidate.get("critical_step"),
                    "critical_module": candidate.get("critical_module"),
                    "repair_id": repair_id,
                    "repair_target": repair.get("repair_target"),
                    "repair_json_path": str(repair_json_path),
                    "repair_dir": str(repair_dir),
                    "replayed_history_json": str(output_history_json),
                    "replayed_history_pickle": str(output_history_pickle),
                    "replayed_cache_pickle": str(output_cache_pickle),
                    "replayed_logs_json": str(output_logs_json),
                    "reevaluation_output_path": str(reevaluation_output_path),
                    "repair_generation_token_usage": repair_generation_usage,
                    "reevaluation_token_usage": reevaluation_usage,
                    "progress": progress,
                    "status": "progress" if progress["has_progress"] else "no_progress",
                }
                search_summary["attempts"].append(attempt_record)
                write_json(search_summary_path, search_summary)

                if progress["has_progress"]:
                    final_result = {
                        "status": "success",
                        "stopped_reason": progress["reason"],
                        "successful_attempt_index": attempt_counter,
                        "successful_candidate_id": candidate_id,
                        "successful_candidate_rank": candidate_rank,
                        "successful_repair_id": repair_id,
                        "successful_history_path": str(output_history_json),
                        "successful_evaluation_path": str(reevaluation_output_path),
                        "progress": progress,
                    }
                    break

            if final_result is not None or attempt_counter >= args.max_attempts:
                break

        if final_result is None:
            final_result = {
                "status": "exhausted",
                "stopped_reason": "no_progress_found",
                "attempt_count": attempt_counter,
            }

        search_summary["status"] = final_result["status"]
        search_summary["finished_at"] = now_timestamp()
        search_summary["final_result"] = final_result
        write_json(search_summary_path, search_summary)
        print(json.dumps(search_summary, ensure_ascii=False, indent=2))
    except Exception as exc:
        search_summary["status"] = "error"
        search_summary["finished_at"] = now_timestamp()
        search_summary["final_result"] = {
            "status": "error",
            "error": str(exc),
        }
        write_json(search_summary_path, search_summary)
        raise


if __name__ == "__main__":
    main()
