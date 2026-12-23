#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.openai_compat_client import (
    DEFAULT_OPENAI_BASE_URL,
    OPENAI_API_KEY_ENV_VAR,
    chat_once_with_usage,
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
GEMINI_API_KEY_ENV_VAR = "GEMINI_API_KEY"
GEMINI_BASE_URL_ENV_VAR = "GEMINI_BASE_URL"
DEFAULT_OPENAI_API_BASE = (
    os.environ.get(GEMINI_BASE_URL_ENV_VAR)
    or os.environ.get(OPENAI_BASE_URL_ENV_VAR)
    or os.environ.get(AZURE_OPENAI_ENDPOINT_ENV_VAR)
    or DEFAULT_OPENAI_BASE_URL
)

ROOT_CAUSE_RECALL_SYSTEM_PROMPT = """You are an expert annotator for root-cause recall in failed multi-agent trajectories.

TASK: {task_description}
TASK RESULT: FAILED

DEBUG ITERATION CONTEXT:
- Attempt index: {attempt_index}
- Previous follow-up instructions:
{previous_instructions}

STEP-BY-STEP TRAJECTORY:
{all_steps}

Your job in this stage is NOT to decide a single best root cause.
Your job is to maximize recall: identify all concrete, plausible candidate steps that could be the earliest causally important error leading to failure.

Important objective:
- Do not prematurely collapse to one answer.
- It is better to include a plausible candidate than to miss a real early root-cause step.
- Prefer higher recall over aggressive pruning.

Selection criteria for a candidate:
1. The step contains a concrete, observable, execution-grounded deviation, such as:
    - task misunderstanding
    - constraint misreading
   - wrong belief
   - wrong action
   - wrong subgoal
   - bad delegation
   - missing verification
   - invalid state update
   - tool misuse
   - premature termination
   - system/external failure
2. The step could plausibly explain downstream failure or failed recovery.
3. The step is localizable and potentially repairable.
4. Earlier exploration is not an error unless it contains a concrete mistake.
5. Do not include purely speculative, weakly grounded, or hindsight-only candidates.

Early-stage exception:
A step in the initial planning or interpretation stage should be included as a candidate only if there is explicit trajectory evidence that the agent:
- misunderstood the task goal, target object, or success condition, or
- misread, ignored, or violated an explicit task constraint.



Recall-oriented rules:
- Include multiple candidates if earlier competing hypotheses remain plausible.
- Include nearby earlier candidates if they could explain the same downstream failure and cannot be confidently ruled out.
- Do not force ranking gaps that are not supported by evidence.
- Merge near-duplicate candidates only if they clearly refer to the same local mistake.


Stopping rule:
- Continue proposing candidates until no additional concrete, non-duplicate, plausibly causal candidates remain.
- Return at most {max_candidates} candidates.

Output valid JSON only.

REQUIRED OUTPUT FORMAT (JSON):
{{
  "task_result": "failed",
  "stage": "candidate_recall",
  "candidate_recall_quality": "<high|medium|low>",
  "candidates": [
    {{
      "candidate_id": 1,
      "critical_step": <step_number>,
      "critical_module": "<memory|reflection|planning|action|system|others>",
      "reason_type": "<wrong_belief|wrong_subgoal|bad_delegation|tool_misuse|missing_verification|invalid_state_update|premature_termination|system_failure|other>",
      "evidence": "<specific trajectory-grounded observation>",
      "why_plausible": "<why this could be an early causal error>",
      "recall_priority": "<must_keep|should_keep|borderline>",
      "competing_with": [<candidate_id>, <candidate_id>]
    }}
  ]
}}"""

ROOT_CAUSE_RANKING_SYSTEM_PROMPT = """You are an expert annotator for adjudicating candidate root-cause steps in failed multi-agent trajectories.

TASK: {task_description}
TASK RESULT: FAILED

STEP-BY-STEP TRAJECTORY:
{all_steps}

CANDIDATE ROOT-CAUSE STEPS FROM RECALL STAGE:
{candidate_list}

Your job is to compare the proposed candidates and select the best-supported earliest concrete root-cause hypothesis or small set of ranked hypotheses.

Decision objective:
Select the earliest candidate that is still concrete, observable, and causally explanatory.
Do not prefer an earlier candidate if it is too abstract, weakly supported, or not meaningfully localizable.

Adjudication rules:
1. Prefer candidates that are:
   - earlier,
   - concrete,
   - locally repairable,
   - and strongly connected to downstream failure.
2. Penalize candidates that are:
   - downstream symptoms,
   - failed recovery attempts better explained by an earlier mistake,
   - overly abstract precursors,
   - or weakly evidenced.
3. If two candidates are both plausible and neither clearly dominates, keep both.
4. Return a single candidate only if alternative earlier candidates can be explicitly ruled out.

Confidence calibration:
- high: strong direct evidence, clear downstream causal chain, and no plausible earlier competing candidate
- medium: plausible top candidate, but at least one alternative remains
- low: multiple viable candidates or weak evidence

Output valid JSON only.

REQUIRED OUTPUT FORMAT (JSON):
{{
  "task_result": "failed",
  "stage": "candidate_adjudication",
  "overall_uncertainty": "<low|medium|high>",
  "root_cause_candidates": [
    {{
      "rank": 1,
      "candidate_id": <candidate_id>,
      "critical_step": <step_number>,
      "critical_module": "<memory|reflection|planning|action|system|others>",
      "reason_type": "<label>",
      "evidence": "<specific observation>",
      "why_root_cause": "<why this beats the alternatives>",
      "ruled_out_alternatives": [
        {{
          "candidate_id": <candidate_id>,
          "critical_step": <step_number>,
          "critical_module": "<memory|reflection|planning|action|system|others>",
          "reason_type": "<label>",
          "evidence": "<specific observation>",
          "why_root_cause": "<why this alternative is not selected as the main root cause>",
          "critical_timestamp": <timestamp_or_null>,
          "reason": "<why it is weaker / later / less localizable>"
        }}
      ],
      "confidence": "<high|medium|low>"
    }}
  ]
}}"""


def build_output_path(hist_path: Path, model: str) -> Path:
    safe_model = model.replace("/", "_").replace("\\", "_").replace(":", "_")
    return hist_path.parent / f"root_cause2_judgment_{safe_model}.json"


def build_stage_output_path(hist_path: Path, model: str, stage: str, suffix: str) -> Path:
    safe_model = model.replace("/", "_").replace("\\", "_").replace(":", "_")
    return hist_path.parent / f"root_cause2_{stage}_{safe_model}.{suffix}"


def write_json_file(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _coerce_int(value: Any) -> Optional[int]:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        return int(digits) if digits else None
    return None


def _step_timestamp_map(steps: List[Dict[str, Any]]) -> Dict[int, Any]:
    ts_map: Dict[int, Any] = {}
    for step in steps:
        idx = _coerce_int(step.get("step_idx"))
        if idx is not None:
            ts_map[idx] = step.get("timestamp")
    return ts_map


def attach_candidate_timestamps(result: Dict[str, Any], steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    ts_map = _step_timestamp_map(steps)

    recall = result.get("recall_stage")
    if isinstance(recall, dict):
        candidates = recall.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                critical_step = _coerce_int(candidate.get("critical_step"))
                if critical_step is not None:
                    candidate["critical_timestamp"] = ts_map.get(critical_step)

    adjudication = result.get("adjudication_stage")
    if isinstance(adjudication, dict):
        ranked = adjudication.get("root_cause_candidates")
        if isinstance(ranked, list):
            for candidate in ranked:
                if not isinstance(candidate, dict):
                    continue
                critical_step = _coerce_int(candidate.get("critical_step"))
                if critical_step is not None:
                    candidate["critical_timestamp"] = ts_map.get(critical_step)

                ruled_out_alternatives = candidate.get("ruled_out_alternatives")
                if isinstance(ruled_out_alternatives, list):
                    for alternative in ruled_out_alternatives:
                        if not isinstance(alternative, dict):
                            continue
                        alternative_step = _coerce_int(alternative.get("critical_step"))
                        if alternative_step is not None:
                            alternative["critical_timestamp"] = ts_map.get(alternative_step)

    return result


def enrich_ruled_out_alternatives(result: Dict[str, Any]) -> Dict[str, Any]:
    candidate_lookup: Dict[int, Dict[str, Any]] = {}

    recall = result.get("recall_stage")
    if isinstance(recall, dict):
        candidates = recall.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                candidate_id = _coerce_int(candidate.get("candidate_id"))
                if candidate_id is not None:
                    candidate_lookup[candidate_id] = candidate

    adjudication = result.get("adjudication_stage")
    if not isinstance(adjudication, dict):
        return result

    ranked = adjudication.get("root_cause_candidates")
    if not isinstance(ranked, list):
        return result

    for candidate in ranked:
        if not isinstance(candidate, dict):
            continue

        candidate_id = _coerce_int(candidate.get("candidate_id"))
        if candidate_id is not None:
            candidate_lookup[candidate_id] = {**candidate_lookup.get(candidate_id, {}), **candidate}

        ruled_out_alternatives = candidate.get("ruled_out_alternatives")
        if not isinstance(ruled_out_alternatives, list):
            continue

        for alternative in ruled_out_alternatives:
            if not isinstance(alternative, dict):
                continue

            alternative_id = _coerce_int(alternative.get("candidate_id"))
            if alternative_id is None:
                continue

            source_candidate = candidate_lookup.get(alternative_id)
            if not isinstance(source_candidate, dict):
                continue

            if alternative.get("critical_step") is None and source_candidate.get("critical_step") is not None:
                alternative["critical_step"] = source_candidate.get("critical_step")
            if alternative.get("critical_module") in (None, "") and source_candidate.get("critical_module") not in (None, ""):
                alternative["critical_module"] = source_candidate.get("critical_module")
            if alternative.get("reason_type") in (None, "") and source_candidate.get("reason_type") not in (None, ""):
                alternative["reason_type"] = source_candidate.get("reason_type")
            if alternative.get("evidence") in (None, "") and source_candidate.get("evidence") not in (None, ""):
                alternative["evidence"] = source_candidate.get("evidence")

            if alternative.get("why_root_cause") in (None, ""):
                why_root_cause = source_candidate.get("why_root_cause")
                if why_root_cause in (None, ""):
                    why_root_cause = source_candidate.get("why_plausible")
                if why_root_cause not in (None, ""):
                    alternative["why_root_cause"] = why_root_cause

            if alternative.get("critical_timestamp") is None and source_candidate.get("critical_timestamp") is not None:
                alternative["critical_timestamp"] = source_candidate.get("critical_timestamp")

    return result


def make_recall_messages(
    task_description: str,
    attempt_index: int,
    previous_instructions: str,
    all_steps: str,
    max_candidates: int,
    ground_truth: str,
    hist_path: Path,
) -> List[Dict[str, str]]:
    prompt = ROOT_CAUSE_RECALL_SYSTEM_PROMPT.format(
        task_description=task_description,
        attempt_index=attempt_index,
        previous_instructions=previous_instructions,
        all_steps=all_steps,
        max_candidates=max_candidates,
    )
    user_payload = {
        "task_result": "failed",
        "task_description": task_description,
        "ground_truth": ground_truth,
        "history_path": str(hist_path),
        "instruction": "Return valid JSON only and follow the required schema exactly.",
    }
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def make_adjudication_messages(
    task_description: str,
    all_steps: str,
    recall_result: Dict[str, Any],
    ground_truth: str,
    hist_path: Path,
) -> List[Dict[str, str]]:
    candidate_list = json.dumps(recall_result, ensure_ascii=False, indent=2)
    prompt = ROOT_CAUSE_RANKING_SYSTEM_PROMPT.format(
        task_description=task_description,
        all_steps=all_steps,
        candidate_list=candidate_list,
    )
    user_payload = {
        "task_result": "failed",
        "task_description": task_description,
        "ground_truth": ground_truth,
        "history_path": str(hist_path),
        "instruction": "Compare only the supplied recall-stage candidates. Return valid JSON only and follow the required schema exactly.",
    }
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def _extract_json_object_text(raw: str) -> str:
    stripped = raw.strip()
    if not stripped:
        return ""

    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            first_line = lines[0].strip()
            if first_line.startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return stripped[start : end + 1]
    return stripped


def parse_json_or_die(raw: str, stage_name: str) -> Dict[str, Any]:
    candidate_text = _extract_json_object_text(raw)
    if not candidate_text:
        raise RuntimeError(f"{stage_name} model returned empty content")
    try:
        parsed = json.loads(candidate_text)
    except Exception as exc:
        raise RuntimeError(f"{stage_name} model did not return valid JSON: {candidate_text[:2000]}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{stage_name} model did not return a JSON object")
    return parsed


def request_stage_json(
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
) -> Dict[str, Any]:
    response = chat_json_once_with_usage(client, model=model, messages=messages, max_tokens=max_tokens)
    raw = response["content"]
    if raw.strip():
        return {
            "content": raw,
            "usage": dict(response.get("usage") or {}),
        }

    retry_messages = list(messages)
    retry_messages.append(
        {
            "role": "user",
            "content": "Your previous response was empty. Return exactly one valid JSON object and no surrounding commentary.",
        }
    )
    retry_response = chat_once_with_usage(client, model=model, messages=retry_messages, max_tokens=max_tokens)
    retry_raw = retry_response["content"]
    if retry_raw.strip():
        return {
            "content": retry_raw,
            "usage": dict(retry_response.get("usage") or {}),
        }

    return {
        "content": raw,
        "usage": dict(response.get("usage") or {}),
    }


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-stage root-cause judge for meaningful multi-agent history logs")
    ap.add_argument(
        "--hist-path",
        default=str(PROJECT_ROOT / "logs" / "scenario_22" / "1" / "scenario_22_history_meaningful.json"),
        help="Path to the raw history JSON file or a pre-extracted meaningful history JSON file.",
    )
    ap.add_argument("--scenario", default=None, help="Scenario id for loading optional task metadata. If omitted, infer from --hist-path.")
    ap.add_argument("--attempt-index", type=int, default=1)
    ap.add_argument("--previous-instructions", default="None")
    ap.add_argument("--model", default="gpt-5.1", help="Default model used for both stages.")
    ap.add_argument("--recall-model", default=None, help="Optional model override for recall stage.")
    ap.add_argument("--adjudication-model", default=None, help="Optional model override for adjudication stage.")
    ap.add_argument("--max-candidates", type=int, default=6)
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
    all_steps = format_steps_for_prompt(steps)

    client = make_openai_client(args.api_base, args.api_key, azure_endpoint=args.azure_endpoint)
    recall_model = args.recall_model or args.model
    adjudication_model = args.adjudication_model or args.model

    recall_messages = make_recall_messages(
        task_description=task_description,
        attempt_index=args.attempt_index,
        previous_instructions=args.previous_instructions,
        all_steps=all_steps,
        max_candidates=args.max_candidates,
        ground_truth=ground_truth,
        hist_path=hist_path,
    )
    recall_response = request_stage_json(client, model=recall_model, messages=recall_messages, max_tokens=args.max_tokens)
    recall_raw = recall_response["content"]
    recall_usage = dict(recall_response.get("usage") or {})
    try:
        recall_result = parse_json_or_die(recall_raw, "recall_stage")
    except RuntimeError as exc:
        recall_error_path = build_stage_output_path(hist_path, recall_model, "recall", "error.json")
        write_json_file(
            recall_error_path,
            {
                "stage": "recall",
                "history_path": str(hist_path),
                "scenario": scenario_id,
                "task_description": task_description,
                "model": recall_model,
                "usage": recall_usage,
                "error": str(exc),
                "raw_output": recall_raw,
            },
        )
        print(json.dumps({"error": str(exc), "error_output_path": str(recall_error_path)}, ensure_ascii=False))
        return
    recall_json_path = build_stage_output_path(hist_path, recall_model, "recall", "json")
    write_json_file(recall_json_path, recall_result)

    adjudication_messages = make_adjudication_messages(
        task_description=task_description,
        all_steps=all_steps,
        recall_result=recall_result,
        ground_truth=ground_truth,
        hist_path=hist_path,
    )
    adjudication_response = request_stage_json(
        client,
        model=adjudication_model,
        messages=adjudication_messages,
        max_tokens=args.max_tokens,
    )
    adjudication_raw = adjudication_response["content"]
    adjudication_usage = dict(adjudication_response.get("usage") or {})
    try:
        adjudication_result = parse_json_or_die(adjudication_raw, "adjudication_stage")
    except RuntimeError as exc:
        adjudication_error_path = build_stage_output_path(hist_path, adjudication_model, "adjudication", "error.json")
        write_json_file(
            adjudication_error_path,
            {
                "stage": "adjudication",
                "history_path": str(hist_path),
                "scenario": scenario_id,
                "task_description": task_description,
                "model": adjudication_model,
                "usage": adjudication_usage,
                "error": str(exc),
                "raw_output": adjudication_raw,
                "recall_output_path": str(recall_json_path),
            },
        )
        print(
            json.dumps(
                {
                    "error": str(exc),
                    "error_output_path": str(adjudication_error_path),
                    "recall_output_path": str(recall_json_path),
                },
                ensure_ascii=False,
            )
        )
        return
    recall_json_path = build_stage_output_path(hist_path, recall_model, "recall", "json")
    adjudication_json_path = build_stage_output_path(hist_path, adjudication_model, "adjudication", "json")

    result = {
        "task_result": "failed",
        "pipeline": "two_stage_root_cause",
        "history_path": str(hist_path),
        "scenario": scenario_id,
        "task_description": task_description,
        "ground_truth": ground_truth,
        "task_metadata_source": str(Path(str(SCENARIO_TMPL).format(sid=scenario_id))) if scenario_id else None,
        "attempt_index": args.attempt_index,
        "previous_instructions": args.previous_instructions,
        "recall_stage": recall_result,
        "adjudication_stage": adjudication_result,
        "models": {
            "default": args.model,
            "recall_model": recall_model,
            "adjudication_model": adjudication_model,
        },
        "usage": {
            "recall": recall_usage,
            "adjudication": adjudication_usage,
        },
        "artifacts": {
            "recall_json": str(recall_json_path),
            "adjudication_json": str(adjudication_json_path),
        },
        "max_candidates": args.max_candidates,
    }
    result = enrich_ruled_out_alternatives(result)
    result = attach_candidate_timestamps(result, steps)
    result = enrich_ruled_out_alternatives(result)

    write_json_file(recall_json_path, result["recall_stage"])

    write_json_file(adjudication_json_path, result["adjudication_stage"])

    out_path = build_output_path(hist_path, args.model)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out_path))


if __name__ == "__main__":
    main()
