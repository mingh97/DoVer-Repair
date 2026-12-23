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
    chat_json_once,
    make_openai_client,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AZURE_OPENAI_ENDPOINT_ENV_VAR = "AZURE_OPENAI_ENDPOINT"
OPENAI_BASE_URL_ENV_VAR = "OPENAI_BASE_URL"
GEMINI_API_KEY_ENV_VAR = "GEMINI_API_KEY"
GEMINI_BASE_URL_ENV_VAR = "GEMINI_BASE_URL"
DEFAULT_OPENAI_API_BASE = (
    os.environ.get(GEMINI_BASE_URL_ENV_VAR)
    or os.environ.get(OPENAI_BASE_URL_ENV_VAR)
    or os.environ.get(AZURE_OPENAI_ENDPOINT_ENV_VAR)
    or DEFAULT_OPENAI_BASE_URL
)
SCENARIO_TMPL = PROJECT_ROOT / "Agents_Failure_Attribution/Who&When/Hand-Crafted/{sid}.json"

ROOT_CAUSE_SYSTEM_PROMPT = """You are an expert annotator for identifying root-cause errors in failed multi-agent trajectories.

TASK: {task_description}
TASK RESULT: FAILED

DEBUG ITERATION CONTEXT:
- Attempt index: {attempt_index}
- Previous follow-up instructions:
{previous_instructions}

STEP-BY-STEP TRAJECTORY:
{all_steps}

Your job is to identify the earliest concrete, observable step-level error that most plausibly caused the downstream failure.

Selection criteria:
1. Prefer the earliest step that contains a specific execution-grounded mistake.
2. The selected step should plausibly explain later downstream errors or failed recovery attempts.
3. Do not simply choose the final visible failure if it is better explained by an earlier mistake.
4. Do not choose overly abstract, weakly supported, or purely speculative earlier steps.
5. External/system failures are valid root causes when they made success impossible despite otherwise reasonable progress.

Do not mark as root cause:
- unsupported world-knowledge judgments,
- speculative suspicions,
- merely non-optimal but still reasonable early exploration,
- downstream symptoms that are better explained by an earlier step,
- judgments that require future information unavailable at that time.

Special note:
- In step 1, do not treat missing memory/reflection as errors if those modules are not expected there.

Output rules:
- By default, return 3 ranked candidates.
- Return only 1 candidate if the top candidate clearly dominates alternative earlier candidates.
- If any earlier concrete candidate remains plausible, include it rather than forcing a single-candidate answer.
- Keep explanations concise and specific.
- Output valid JSON only.

REQUIRED OUTPUT FORMAT (JSON):
{{
  \"task_result\": \"failed\",
  \"overall_uncertainty\": \"<low|medium|high>\",
  \"root_cause_candidates\": [
    {{
      \"rank\": 1,
      \"critical_step\": <step_number>,
      \"critical_module\": \"<memory|reflection|planning|action|system|others>\",
      \"error_type\": \"<short_label>\",
      \"evidence\": \"<specific observation from the trajectory>\",
      \"causal_explanation\": \"<why this is the earliest concrete causal error>\",
      \"cascading_effects\": [
        {{
          \"step\": <step_number>,
          \"impact\": \"<description>\"
        }}
      ],
      \"confidence\": \"<high|medium|low>\"
    }}
  ]
}}"""


def load_problem_gt(sid: str) -> Tuple[str, str]:
    path = Path(str(SCENARIO_TMPL).format(sid=sid))
    if not path.exists():
        return "", ""
    obj = json.loads(path.read_text(encoding="utf-8"))
    q = obj.get("question") or obj.get("task") or obj.get("query") or ""
    gt = obj.get("ground_truth", "")
    return q, gt


def extract_steps_from_meaningful_history(history_path: Path) -> List[Dict[str, Any]]:
    obj = json.loads(history_path.read_text(encoding="utf-8"))
    if not isinstance(obj, list):
        raise ValueError("Expected meaningful history JSON to be a list")

    steps: List[Dict[str, Any]] = []
    for idx, item in enumerate(obj):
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


def infer_task_description(steps: List[Dict[str, Any]], fallback: str = "") -> str:
    if fallback:
        return fallback
    for step in steps:
        if step.get("message_type") == "GroupChatStart":
            content = step.get("content", "").strip()
            if content:
                return content
    for step in steps:
        content = step.get("content", "").strip()
        if content:
            return content
    return ""


def format_steps_for_prompt(steps: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for step in steps:
        idx = step.get("step_idx")
        name = step.get("name", "Unknown")
        msg_type = step.get("message_type", "Unknown")
        content = step.get("content", "")
        lines.append(f"[Step {idx}] ({msg_type}) \"{name}\": {json.dumps(content, ensure_ascii=False)}")
    return "\n".join(lines)


def build_output_path(hist_path: Path, model: str) -> Path:
    safe_model = model.replace("/", "_").replace("\\", "_").replace(":", "_")
    return hist_path.parent / f"root_cause_judgment_{safe_model}.json"


def infer_scenario_id(hist_path: Path) -> str:
    for part in hist_path.parts:
        if part.startswith("scenario_"):
            return part.split("_", 1)[1]
    stem = hist_path.stem
    if stem.startswith("scenario_"):
        rest = stem.split("_", 1)[1]
        return rest.split("_", 1)[0]
    return ""


def _coerce_int(value: Any) -> Optional[int]:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        return int(digits) if digits else None
    return None


def attach_accurate_timestamps(result: Dict[str, Any], steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    ts_map: Dict[int, Any] = {}
    for step in steps:
        idx = _coerce_int(step.get("step_idx"))
        if idx is not None:
            ts_map[idx] = step.get("timestamp")

    candidates = result.get("root_cause_candidates")
    if not isinstance(candidates, list):
        return result

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        critical_step = _coerce_int(candidate.get("critical_step"))
        if critical_step is not None:
            candidate["critical_timestamp"] = ts_map.get(critical_step)

        cascading_effects = candidate.get("cascading_effects")
        if not isinstance(cascading_effects, list):
            continue

        for effect in cascading_effects:
            if not isinstance(effect, dict):
                continue
            effect_step = _coerce_int(effect.get("step"))
            if effect_step is not None:
                effect["timestamp"] = ts_map.get(effect_step)

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Root-cause judge for meaningful multi-agent history logs")
    ap.add_argument(
        "--hist-path",
        default=str(PROJECT_ROOT / "logs" / "scenario_22" / "1" / "scenario_22_history_meaningful.json"),
        help="Path to the meaningful history JSON file.",
    )
    ap.add_argument("--scenario", default=None, help="Scenario id for loading optional task metadata. If omitted, infer from --hist-path.")
    ap.add_argument("--attempt-index", type=int, default=1)
    ap.add_argument("--previous-instructions", default="None")
    ap.add_argument("--model", default="gpt-5", help="Model to use for judging root cause.")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument(
        "--api-base",
        default=DEFAULT_OPENAI_API_BASE,
        help="OpenAI-compatible API base URL (default from GEMINI_BASE_URL, OPENAI_BASE_URL, or AZURE_OPENAI_ENDPOINT).",
    )
    ap.add_argument(
        "--api-key",
        default=os.environ.get(OPENAI_API_KEY_ENV_VAR) or os.environ.get(GEMINI_API_KEY_ENV_VAR),
        help="OpenAI-compatible API key (default from OPENAI_API_KEY or GEMINI_API_KEY).",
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

    steps = extract_steps_from_meaningful_history(hist_path)
    if not steps:
        print(json.dumps({"error": "no usable steps extracted"}, ensure_ascii=False))
        return

    scenario_id = str(args.scenario).strip() if args.scenario is not None else infer_scenario_id(hist_path)
    task_description, ground_truth = load_problem_gt(scenario_id) if scenario_id else ("", "")
    task_description = infer_task_description(steps, fallback=task_description)
    all_steps = format_steps_for_prompt(steps)

    prompt = ROOT_CAUSE_SYSTEM_PROMPT.format(
        task_description=task_description,
        attempt_index=args.attempt_index,
        previous_instructions=args.previous_instructions,
        all_steps=all_steps,
    )

    user_payload = {
        "task_result": "failed",
        "task_description": task_description,
        "ground_truth": ground_truth,
        "history_path": str(hist_path),
        "instruction": "Return valid JSON only and follow the required schema exactly.",
    }

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    client = make_openai_client(args.api_base, args.api_key, azure_endpoint=args.azure_endpoint)
    raw = chat_json_once(client, model=args.model, messages=messages, max_tokens=args.max_tokens)

    try:
        result = json.loads(raw)
    except Exception:
        print(json.dumps({"error": "model did not return valid JSON", "raw": raw[:2000]}, ensure_ascii=False))
        return

    result = attach_accurate_timestamps(result, steps)

    result["history_path"] = str(hist_path)
    result["model"] = args.model
    result["scenario"] = scenario_id
    result["task_description"] = task_description
    result["ground_truth"] = ground_truth
    result["task_metadata_source"] = str(Path(str(SCENARIO_TMPL).format(sid=scenario_id))) if scenario_id else None

    out_path = build_output_path(hist_path, args.model)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out_path))


if __name__ == "__main__":
    main()
