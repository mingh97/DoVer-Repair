#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.openai_compat_client import (
    DEFAULT_OPENAI_BASE_URL,
    OPENAI_API_KEY_ENV_VAR,
    chat_json_once_with_usage,
    make_openai_client,
)
from scripts.extract_meaningful_history import extract_meaningful_entries
from scripts.root_cause_judge import (
    SCENARIO_TMPL,
    extract_steps_from_meaningful_history,
    format_steps_for_prompt,
    infer_scenario_id,
    infer_task_description,
    load_problem_gt,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AZURE_OPENAI_ENDPOINT_ENV_VAR = "AZURE_OPENAI_ENDPOINT"
OPENAI_BASE_URL_ENV_VAR = "OPENAI_BASE_URL"
DEFAULT_OPENAI_API_BASE = (
    os.environ.get(OPENAI_BASE_URL_ENV_VAR)
    or os.environ.get(AZURE_OPENAI_ENDPOINT_ENV_VAR)
    or DEFAULT_OPENAI_BASE_URL
)

LOCAL_REPAIR_SYSTEM_PROMPT = """You are an expert at proposing local repairs for root-cause steps in failed multi-agent trajectories.

TASK: {task_description}
TASK RESULT: FAILED

ROOT-CAUSE SUMMARY:
{root_cause_summary}

FOCUS STEP:
- Critical step: {critical_step}
- Critical module: {critical_module}

ORIGINAL STEP CONTENT:
{original_step_content}

PREFIX AVAILABLE FOR REPAIR:
{prefix_0_to_t}

Your job is to propose plausible local repairs for the current step.

REPAIR COUNT REQUIREMENT:
- Target number of repairs: {target_repair_count}
- If the root-cause confidence is high, prefer exactly 1 strongest repair.
- If the root-cause confidence is not high, provide exactly 2 meaningfully different repairs unless no valid local repair is possible.
- Do not output duplicate or trivially reworded repairs.

Hard constraints:
1. Use only information available up to the critical step.
2. Do not rely on later observations or hindsight.
3. Keep the repair local to the current step.
4. Make the smallest meaningful change that directly addresses the root cause.
5. Preserve the original step’s functional role and style as much as possible.
6. If no valid local repair is possible from the prefix alone, output "no_valid_local_repair".
7. Prefer minimally editing the original step rather than fully replacing it. Replace the whole step only if a smaller edit would be incoherent.

A valid local repair should:
- directly fix a concrete local error,
- remain executable/plausible from the available prefix,
- avoid speculative new information,
- and stay within the scope of the original step.


Output the revised content of the current step itself, not advice to the agent.

Output valid JSON only.

REQUIRED OUTPUT FORMAT (JSON):
{{
  "critical_step": <step_number>,
  "critical_module": "<module_name>",
  "repair_generation_status": "<generated|no_valid_local_repair>",
  "repairs": [
    {{
      "repair_id": 1,
      "repair_target": "<short label>",
      "repair_strategy": "<brief description>",
      "repaired_step_content": "<replacement content for the current step>",
      "rationale": "<why this repair is plausible and appropriately local>"
    }}
  ],
  "no_repair_reason": "<fill only if no valid local repair can be generated>"
}}
"""

def format_prefix_for_prompt(steps: List[Dict[str, Any]], critical_step: int) -> str:
    prefix_steps = [step for step in steps if int(step.get("step_idx", -1)) <= critical_step]
    return format_steps_for_prompt(prefix_steps)


def load_root_cause_judgment(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def get_step_by_idx(steps: List[Dict[str, Any]], step_idx: int) -> Optional[Dict[str, Any]]:
    for step in steps:
        try:
            if int(step.get("step_idx", -1)) == step_idx:
                return step
        except (TypeError, ValueError):
            continue
    return None


def meaningful_entries_to_steps(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            continue
        message_type = item.get("message_type")
        if message_type not in {"GroupChatAgentResponse", "GroupChatStart", "GroupChatTermination"}:
            continue
        name = item.get("name") or item.get("source") or item.get("sender") or "Unknown"
        content = item.get("content", "")
        if isinstance(content, list):
            text_parts: List[str] = []
            for part in content:
                if isinstance(part, dict):
                    part_content = part.get("content")
                    if part_content is not None:
                        text_parts.append(str(part_content))
                elif part is not None:
                    text_parts.append(str(part))
            content = "\n".join(text_parts)
        else:
            content = str(content) if content is not None else ""
        steps.append(
            {
                "step_idx": idx,
                "timestamp": item.get("timestamp", idx),
                "message_index": item.get("message_index"),
                "message_type": message_type,
                "name": str(name),
                "content": content,
            }
        )
    return steps


def load_steps_from_history_path(hist_path: Path) -> List[Dict[str, Any]]:
    history_obj = json.loads(hist_path.read_text(encoding="utf-8"))
    if isinstance(history_obj, list):
        return extract_steps_from_meaningful_history(hist_path)

    meaningful_entries = extract_meaningful_entries(history_obj)
    return meaningful_entries_to_steps(meaningful_entries)


def format_original_step_content(step: Dict[str, Any]) -> str:
    step_idx = step.get("step_idx")
    name = step.get("name", "Unknown")
    msg_type = step.get("message_type", "Unknown")
    content = step.get("content", "")
    return f"[Step {step_idx}] ({msg_type}) \"{name}\": {json.dumps(content, ensure_ascii=False)}"


def build_root_cause_summary(candidate: Dict[str, Any]) -> str:
    root_cause_value = candidate.get("root_cause")
    if root_cause_value is None or root_cause_value == "":
        root_cause_value = candidate.get("causal_explanation")
    if root_cause_value is None or root_cause_value == "":
        root_cause_value = candidate.get("why_root_cause")

    why_root_cause_value = candidate.get("why_root_cause")
    if why_root_cause_value is None or why_root_cause_value == "":
        why_root_cause_value = candidate.get("causal_explanation")
    if why_root_cause_value is None or why_root_cause_value == "":
        why_root_cause_value = candidate.get("root_cause")

    error_type_value = candidate.get("error_type")
    if error_type_value is None or error_type_value == "":
        error_type_value = candidate.get("reason_type")

    fields = [
        ("rank", candidate.get("rank")),
        ("candidate_id", candidate.get("candidate_id")),
        ("critical_timestamp", candidate.get("critical_timestamp")),
        ("error_type", error_type_value),
        ("root_cause", root_cause_value),
        ("evidence", candidate.get("evidence")),
        ("why_root_cause", why_root_cause_value),
        ("confidence", candidate.get("confidence")),
    ]
    return "\n".join(f"- {key}: {value}" for key, value in fields if value is not None and value != "")


def load_root_cause_candidate(path: Path, candidate_id: int) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    adjudication_stage = payload.get("adjudication_stage")
    if isinstance(adjudication_stage, dict):
        adjudication_candidates = adjudication_stage.get("root_cause_candidates")
        if isinstance(adjudication_candidates, list):
            for candidate in adjudication_candidates:
                try:
                    if int(candidate.get("candidate_id", -1)) == candidate_id:
                        return dict(candidate)
                except (TypeError, ValueError):
                    continue

    raise ValueError(f"candidate_id {candidate_id} not found in root cause file: {str(path)}")


def build_output_path(hist_path: Path, model: str, step: int, candidate_id: Optional[int] = None) -> Path:
    safe_model = model.replace("/", "_").replace("\\", "_").replace(":", "_")
    if candidate_id is not None:
        return hist_path.parent / f"local_repair_generation_candidate{candidate_id}_step{step}_{safe_model}.json"
    return hist_path.parent / f"local_repair_generation_step{step}_{safe_model}.json"


def write_json_file(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_local_repair(
    client: Any,
    model: str,
    max_tokens: int,
    hist_path: Path,
    root_cause_path: Optional[Path],
    scenario_id: str,
    task_description: str,
    ground_truth: str,
    candidate: Dict[str, Any],
    steps: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str, Dict[str, int]]:
    critical_step = candidate.get("critical_step")
    critical_timestamp = candidate.get("critical_timestamp")
    critical_module = candidate.get("critical_module")
    confidence = candidate.get("confidence")
    if not isinstance(critical_step, int):
        raise ValueError("critical_step missing or not an integer in root cause candidate")
    if not isinstance(critical_module, str) or not critical_module:
        raise ValueError("critical_module missing or invalid in root cause candidate")

    critical_step_obj = get_step_by_idx(steps, critical_step)
    if critical_step_obj is None:
        raise ValueError(f"critical step {critical_step} not found in history")

    original_step_content = format_original_step_content(critical_step_obj)
    root_cause_summary = build_root_cause_summary(candidate)
    prefix_0_to_t = format_prefix_for_prompt(steps, critical_step)
    target_repair_count = 1 if isinstance(confidence, str) and confidence.lower() == "high" else 2

    prompt = LOCAL_REPAIR_SYSTEM_PROMPT.format(
        task_description=task_description,
        root_cause_summary=root_cause_summary,
        critical_step=critical_step,
        critical_module=critical_module,
        original_step_content=original_step_content,
        prefix_0_to_t=prefix_0_to_t,
        target_repair_count=target_repair_count,
    )

    user_payload = {
        "task_result": "failed",
        "task_description": task_description,
        "candidate_id": candidate.get("candidate_id"),
        "target_repair_count": target_repair_count,
        "root_cause_confidence": confidence,
        "instruction": "Return valid JSON only and follow the required schema exactly. Use only prefix information through the critical step.",
    }

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    response = chat_json_once_with_usage(client, model=model, messages=messages, max_tokens=max_tokens)
    raw = response["content"]
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("model did not return a JSON object")

    result["history_path"] = str(hist_path)
    result["root_cause_path"] = str(root_cause_path) if root_cause_path is not None else None
    result["model"] = model
    result["scenario"] = scenario_id
    result["task_description"] = task_description
    result["ground_truth"] = ground_truth
    result["task_metadata_source"] = str(Path(str(SCENARIO_TMPL).format(sid=scenario_id))) if scenario_id else None
    result["selected_root_cause_candidate"] = candidate
    result["critical_timestamp"] = critical_timestamp
    result["target_repair_count"] = target_repair_count
    result["usage"] = dict(response.get("usage") or {})
    return result, raw, dict(response.get("usage") or {})


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate local repair suggestions for an explicitly specified root-cause step")
    ap.add_argument(
        "--hist-path",
        default=str(PROJECT_ROOT / "logs" / "scenario_22" / "1" / "scenario_22_history_meaningful.json"),
        help="Path to the raw history JSON file or a pre-extracted meaningful history JSON file.",
    )
    ap.add_argument(
        "--root-cause-path",
        default=None,
        help="Optional path to a root cause JSON file used as the primary source of root-cause candidate metadata.",
    )
    ap.add_argument("--scenario", default=None, help="Scenario id for loading optional task metadata. If omitted, infer from --hist-path.")
    ap.add_argument("--model", default="gpt-5.1", help="Model to use for repair generation.")
    ap.add_argument("--critical-step", type=int, default=None, help="The step index to repair. Optional if --candidate-id and --root-cause-path are provided.")
    ap.add_argument("--critical-module", default=None, help="The module or role responsible for the target step. Optional if --candidate-id and --root-cause-path are provided.")
    ap.add_argument("--candidate-id", type=int, required=True, help="Root-cause candidate id to use for repair generation.")
    ap.add_argument("--rank", type=int, default=None, help="Optional root-cause rank for provenance.")
    ap.add_argument("--critical-timestamp", type=int, default=None, help="Optional critical timestamp for provenance.")
    ap.add_argument("--reason-type", default=None, help="Optional reason/error type for the root cause.")
    ap.add_argument("--root-cause", default=None, help="Short root cause statement.")
    ap.add_argument("--why-root-cause", default=None, help="Detailed explanation of why this is the root cause.")
    ap.add_argument("--evidence", default=None, help="Optional evidence string supporting the root cause.")
    ap.add_argument("--confidence", default=None, help="Optional confidence label for provenance.")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument(
        "--api-base",
        default=DEFAULT_OPENAI_API_BASE,
        help="OpenAI-compatible API base URL (default from OPENAI_BASE_URL or AZURE_OPENAI_ENDPOINT).",
    )
    ap.add_argument(
        "--api-key",
        default=os.environ.get(OPENAI_API_KEY_ENV_VAR),
        help="OpenAI-compatible API key (default from OPENAI_API_KEY).",
    )
    ap.add_argument(
        "--azure-endpoint",
        default=os.environ.get(AZURE_OPENAI_ENDPOINT_ENV_VAR),
        help="Compatibility alias for --api-base. Defaults from AZURE_OPENAI_ENDPOINT.",
    )
    args = ap.parse_args()

    if not (args.api_base or args.azure_endpoint):
        ap.error(
            f"API base not provided. Set {OPENAI_BASE_URL_ENV_VAR} or {AZURE_OPENAI_ENDPOINT_ENV_VAR}, or pass --api-base."
        )
    if not args.api_key:
        ap.error(f"API key not provided. Set {OPENAI_API_KEY_ENV_VAR} or pass --api-key.")

    hist_path = Path(args.hist_path)
    if not hist_path.exists():
        print(json.dumps({"error": f"history not found: {str(hist_path)}"}, ensure_ascii=False))
        return

    root_cause_path = Path(args.root_cause_path) if args.root_cause_path else None
    if root_cause_path is not None and not root_cause_path.exists():
        print(json.dumps({"error": f"root cause judgment not found: {str(root_cause_path)}"}, ensure_ascii=False))
        return

    try:
        steps = load_steps_from_history_path(hist_path)
    except Exception as exc:
        print(json.dumps({"error": f"failed to load history: {str(exc)}"}, ensure_ascii=False))
        return
    if not steps:
        print(json.dumps({"error": "no usable steps extracted"}, ensure_ascii=False))
        return

    scenario_id = str(args.scenario).strip() if args.scenario is not None else infer_scenario_id(hist_path)
    task_description, ground_truth = load_problem_gt(scenario_id) if scenario_id else ("", "")
    task_description = infer_task_description(steps, fallback=task_description)

    client = make_openai_client(args.api_base, args.api_key, azure_endpoint=args.azure_endpoint)

    candidate_from_file: Dict[str, Any] | None = None
    if root_cause_path is not None:
        try:
            candidate_from_file = load_root_cause_candidate(root_cause_path, args.candidate_id)
        except Exception as exc:
            if args.critical_step is None or args.critical_module is None:
                print(json.dumps({"error": str(exc)}, ensure_ascii=False))
                return

    candidate = {
        **(candidate_from_file or {}),
        "candidate_id": args.candidate_id,
    }

    if args.rank is not None:
        candidate["rank"] = args.rank
    if args.critical_step is not None:
        candidate["critical_step"] = args.critical_step
    if args.critical_module is not None:
        candidate["critical_module"] = args.critical_module
    if args.critical_timestamp is not None:
        candidate["critical_timestamp"] = args.critical_timestamp
    if args.reason_type is not None:
        candidate["reason_type"] = args.reason_type
    if args.root_cause is not None:
        candidate["root_cause"] = args.root_cause
    if args.why_root_cause is not None:
        candidate["why_root_cause"] = args.why_root_cause
    if args.evidence is not None:
        candidate["evidence"] = args.evidence
    if args.confidence is not None:
        candidate["confidence"] = args.confidence

    if candidate["critical_step"] is None or candidate["critical_module"] is None:
        print(
            json.dumps(
                {
                    "error": "critical_step/critical_module missing. Provide --root-cause-path with a valid candidate_id, or pass --critical-step and --critical-module manually.",
                },
                ensure_ascii=False,
            )
        )
        return

    try:
        result, raw, usage = generate_local_repair(
            client=client,
            model=args.model,
            max_tokens=args.max_tokens,
            hist_path=hist_path,
            root_cause_path=root_cause_path,
            scenario_id=scenario_id,
            task_description=task_description,
            ground_truth=ground_truth,
            candidate=candidate,
            steps=steps,
        )
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return

    result["usage"] = usage
    out_path = build_output_path(hist_path, args.model, int(candidate["critical_step"]), candidate_id=args.candidate_id)
    write_json_file(out_path, result)
    print(str(out_path))


if __name__ == "__main__":
    main()
