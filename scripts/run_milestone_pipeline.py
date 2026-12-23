#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.intervention_recommender_trial import build_history_path, extract_steps_from_history, load_problem_gt
from scripts.openai_compat_client import (
    DEFAULT_OPENAI_BASE_URL,
    OPENAI_API_KEY_ENV_VAR,
    make_openai_client,
    chat_json_once_with_usage,
)

AZURE_OPENAI_ENDPOINT_ENV_VAR = "AZURE_OPENAI_ENDPOINT"
OPENAI_BASE_URL_ENV_VAR = "OPENAI_BASE_URL"
DEFAULT_OPENAI_API_BASE = os.environ.get(OPENAI_BASE_URL_ENV_VAR) or os.environ.get(AZURE_OPENAI_ENDPOINT_ENV_VAR) or DEFAULT_OPENAI_BASE_URL
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_LIB_DIR = PROJECT_ROOT / "analysis" / "prompt_lib"
DEFAULT_EXTRACTOR_PROMPT_PATH = PROMPT_LIB_DIR / "gt_milestone_extractor.yaml"
DEFAULT_EVALUATOR_PROMPT_PATH = PROMPT_LIB_DIR / "milestone_evaluator.yaml"


def load_prompt_template(path: Path) -> Dict[str, Any]:
    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not isinstance(obj.get("system"), str):
        raise ValueError(f"invalid prompt template: {str(path)}")
    return obj


def parse_llm_json_relaxed(text: str) -> Optional[Dict[str, Any]]:
    s = (text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    if "```" in s:
        try:
            first = s.find("```")
            next_newline = s.find("\n", first + 3)
            if next_newline == -1:
                next_newline = first + 3
            last = s.rfind("```")
            if last != -1 and last > next_newline:
                inner = s[next_newline + 1:last].strip()
                obj = json.loads(inner)
                return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    try:
        l = s.find("{")
        r = s.rfind("}")
        if l != -1 and r != -1 and r > l:
            obj = json.loads(s[l : r + 1])
            return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    return None


def resolve_human_annotation_steps(inline_text: Optional[str], file_path: Optional[str]) -> str:
    if inline_text:
        return inline_text
    if file_path:
        return Path(file_path).read_text(encoding="utf-8").strip()
    raise ValueError("human annotation steps are required; pass --human-annotation-steps or --human-annotation-steps-file")


def safe_model_name(model: str) -> str:
    return model.replace("/", "_").replace("\\", "_").replace(":", "_")


def load_milestones_from_file(path: Path) -> List[Dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    milestones = obj.get("milestones")
    if not isinstance(milestones, list) or not milestones:
        result = obj.get("result")
        if isinstance(result, dict):
            milestones = result.get("milestones")
    if not isinstance(milestones, list) or not milestones:
        raise ValueError(f"no milestones found in milestone source file: {str(path)}")
    return milestones


def build_extraction_output_path(hist_path: Path, model: str) -> Path:
    scenario_id = infer_scenario_id(hist_path)
    return hist_path.parent / f"human_milestone_extraction_scenario_{scenario_id}_{safe_model_name(model)}.json"


def build_evaluation_output_path(hist_path: Path, model: str) -> Path:
    scenario_id = infer_scenario_id(hist_path)
    return hist_path.parent / f"human_milestone_evaluation_scenario_{scenario_id}_{safe_model_name(model)}.json"


def infer_scenario_id(hist_path: Path) -> str:
    for part in reversed(hist_path.parts):
        if part.startswith("scenario_"):
            return part.split("_")[-1]
    stem = hist_path.stem
    if stem.startswith("scenario_"):
        stem_parts = stem.split("_")
        if len(stem_parts) >= 2:
            return stem_parts[1]
    raise ValueError(f"failed to infer scenario id from history path: {str(hist_path)}")


def run_milestone_extraction(
    client: Any,
    model: str,
    max_tokens: int,
    extractor_prompt: Dict[str, Any],
    question: str,
    ground_truth_answer: str,
    human_annotation_steps: str,
) -> Tuple[Dict[str, Any], str, Dict[str, int]]:
    payload = {
        "question": question,
        "ground_truth_answer": ground_truth_answer,
        "human_annotation_steps": human_annotation_steps,
    }
    messages = [
        {"role": "system", "content": extractor_prompt["system"]},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    response = chat_json_once_with_usage(client, model=model, messages=messages, max_tokens=max_tokens)
    raw = response["content"]
    result = parse_llm_json_relaxed(raw)
    if result is None:
        raise ValueError("milestone extractor did not return valid JSON")
    milestones = result.get("milestones")
    if not isinstance(milestones, list) or not milestones:
        raise ValueError("milestone extractor returned no milestones")
    return result, raw, dict(response.get("usage") or {})


def run_milestone_evaluation(
    client: Any,
    model: str,
    max_tokens: int,
    evaluator_prompt: Dict[str, Any],
    question: str,
    ground_truth_answer: str,
    milestones: List[Dict[str, Any]],
    session_log: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str, Dict[str, int]]:
    payload = {
        "question": question,
        "ground_truth_answer": ground_truth_answer,
        "milestones": milestones,
        "session_log": session_log,
    }
    messages = [
        {"role": "system", "content": evaluator_prompt["system"]},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    response = chat_json_once_with_usage(client, model=model, messages=messages, max_tokens=max_tokens)
    raw = response["content"]
    result = parse_llm_json_relaxed(raw)
    if result is None:
        raise ValueError("milestone evaluator did not return valid JSON")
    return result, raw, dict(response.get("usage") or {})


def extract_quoted_phrases(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    phrases = re.findall(r"['\"“”‘’]([^'\"“”‘’]{2,80})['\"“”‘’]", text)
    normalized: List[str] = []
    seen = set()
    for phrase in phrases:
        value = phrase.strip().lower()
        if value and value not in seen:
            seen.add(value)
            normalized.append(value)
    return normalized


def normalize_milestone_status(status: Any) -> str:
    raw_status = str(status or "").strip().lower()
    if raw_status in {"achieved", "completed"}:
        return "achieved"
    if raw_status == "partial":
        return "partial"
    return "missed"


def milestone_requires_ground_truth_answer(milestone: Dict[str, Any], ground_truth_answer: str) -> bool:
    fields = [
        milestone.get("title"),
        milestone.get("action"),
        milestone.get("result"),
    ]
    haystack = " ".join(str(field or "") for field in fields).lower()
    answer = str(ground_truth_answer or "").strip().lower()
    if answer and answer in haystack:
        return True
    cues = [
        "final answer",
        "extract word",
        "record the last word",
        "last word",
        "answer is",
    ]
    return any(cue in haystack for cue in cues)


def enforce_milestone_consistency(
    evaluation_result: Dict[str, Any],
    milestones: List[Dict[str, Any]],
    ground_truth_answer: str,
) -> Dict[str, Any]:
    progress = evaluation_result.get("milestone_progress")
    if not isinstance(progress, list):
        return evaluation_result

    milestone_by_order = {
        item.get("order"): item
        for item in milestones
        if isinstance(item, dict) and item.get("order") is not None
    }
    answer = str(ground_truth_answer or "").strip().lower()

    normalized_progress: List[Dict[str, Any]] = []
    for item in progress:
        if not isinstance(item, dict):
            continue
        normalized_item = dict(item)
        normalized_item["status"] = normalize_milestone_status(normalized_item.get("status"))

        order = normalized_item.get("order")
        milestone = milestone_by_order.get(order)
        evidence = str(normalized_item.get("evidence") or "")
        evidence_lower = evidence.lower()

        if isinstance(milestone, dict) and normalized_item["status"] != "missed":
            milestone_text = " ".join(
                str(milestone.get(key) or "")
                for key in ("title", "action", "result")
            )
            required_phrases = extract_quoted_phrases(milestone_text)
            evidence_phrases = extract_quoted_phrases(evidence)

            if required_phrases and evidence_phrases:
                evidence_has_required = any(phrase in evidence_phrases for phrase in required_phrases)
                evidence_has_conflict = any(phrase not in required_phrases for phrase in evidence_phrases)
                if evidence_has_conflict and not evidence_has_required:
                    normalized_item["status"] = "missed"

            if answer and milestone_requires_ground_truth_answer(milestone, answer):
                if answer not in evidence_lower:
                    normalized_item["status"] = "missed"

        normalized_progress.append(normalized_item)

    evaluation_result["milestone_progress"] = normalized_progress

    new_path_assessment = evaluation_result.get("new_path_assessment")
    if isinstance(new_path_assessment, dict):
        success_evidence = str(new_path_assessment.get("success_evidence") or "").lower()
        is_successful = bool(new_path_assessment.get("is_successful"))
        if answer and is_successful and answer not in success_evidence:
            new_path_assessment["is_successful"] = False

    return evaluation_result


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run milestone extraction and milestone evaluation for a scenario history")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--round", default="1")
    ap.add_argument("--hist-path", default=None, help="Path to the history file. If omitted, it will be resolved from scenario and round.")
    ap.add_argument("--milestone-source-file", default=None, help="Path to a canonical milestone JSON file to reuse for evaluation.")
    ap.add_argument("--human-annotation-steps", default=None, help="Human annotation steps as a raw string.")
    ap.add_argument("--human-annotation-steps-file", default=None, help="Path to a UTF-8 text file containing human annotation steps.")
    ap.add_argument("--extractor-prompt-path", default=str(DEFAULT_EXTRACTOR_PROMPT_PATH))
    ap.add_argument("--evaluator-prompt-path", default=str(DEFAULT_EVALUATOR_PROMPT_PATH))
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--max-tokens", type=int, default=1500)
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

    scenario_id = str(args.scenario).strip()
    hist_path = Path(args.hist_path) if args.hist_path is not None else build_history_path(scenario_id, args.round)
    if not hist_path.exists():
        print(json.dumps({"error": f"history not found: {str(hist_path)}"}, ensure_ascii=False))
        return

    question, ground_truth_answer = load_problem_gt(scenario_id)
    session_log = extract_steps_from_history(scenario_id, hist_path)
    if not session_log:
        print(json.dumps({"error": "no steps extracted from history"}, ensure_ascii=False))
        return

    evaluator_prompt = load_prompt_template(Path(args.evaluator_prompt_path))
    client = make_openai_client(args.api_base, args.api_key, azure_endpoint=args.azure_endpoint)

    milestone_source_path: Optional[Path] = None
    milestone_source_type: str = "extraction_from_current_history"
    extraction_output: Optional[Dict[str, Any]] = None
    extraction_output_path: Optional[Path] = None

    if args.milestone_source_file:
        milestone_source_path = Path(args.milestone_source_file)
        if not milestone_source_path.exists():
            print(json.dumps({"error": f"milestone source file not found: {str(milestone_source_path)}"}, ensure_ascii=False))
            return
        milestones = load_milestones_from_file(milestone_source_path)
        extraction_raw = None
        milestone_source_type = "canonical_file_reuse"
    else:
        human_annotation_steps = resolve_human_annotation_steps(args.human_annotation_steps, args.human_annotation_steps_file)
        extractor_prompt = load_prompt_template(Path(args.extractor_prompt_path))
        extraction_result, extraction_raw, extraction_usage = run_milestone_extraction(
            client=client,
            model=args.model,
            max_tokens=args.max_tokens,
            extractor_prompt=extractor_prompt,
            question=question,
            ground_truth_answer=ground_truth_answer,
            human_annotation_steps=human_annotation_steps,
        )
        milestones = extraction_result.get("milestones", [])
        extraction_output = {
            "scenario": scenario_id,
            "round": str(args.round),
            "history_path": str(hist_path),
            "model": args.model,
            "prompt_path": str(Path(args.extractor_prompt_path)),
            "question": question,
            "ground_truth_answer": ground_truth_answer,
            "human_annotation_steps": human_annotation_steps,
            "usage": extraction_usage,
            "result": extraction_result,
            "raw_response": extraction_raw,
        }
        extraction_output_path = build_extraction_output_path(hist_path, args.model)

    evaluation_result, evaluation_raw, evaluation_usage = run_milestone_evaluation(
        client=client,
        model=args.model,
        max_tokens=args.max_tokens,
        evaluator_prompt=evaluator_prompt,
        question=question,
        ground_truth_answer=ground_truth_answer,
        milestones=milestones,
        session_log=session_log,
    )
    evaluation_result = enforce_milestone_consistency(
        evaluation_result=evaluation_result,
        milestones=milestones,
        ground_truth_answer=ground_truth_answer,
    )

    evaluation_output = {
        "scenario": scenario_id,
        "round": str(args.round),
        "history_path": str(hist_path),
        "model": args.model,
        "prompt_path": str(Path(args.evaluator_prompt_path)),
        "question": question,
        "ground_truth_answer": ground_truth_answer,
        "milestones": milestones,
        "milestone_source_type": milestone_source_type,
        "milestone_source_path": str(milestone_source_path) if milestone_source_path is not None else str(extraction_output_path) if extraction_output_path is not None else None,
        "total_steps": len(session_log),
        "usage": evaluation_usage,
        "result": evaluation_result,
        "raw_response": evaluation_raw,
    }

    evaluation_output_path = build_evaluation_output_path(hist_path, args.model)
    if extraction_output is not None and extraction_output_path is not None:
        write_json(extraction_output_path, extraction_output)
    write_json(evaluation_output_path, evaluation_output)

    print(
        json.dumps(
            {
                "scenario": scenario_id,
                "round": str(args.round),
                "history_path": str(hist_path),
                "extraction_output_path": str(extraction_output_path) if extraction_output_path is not None else None,
                "evaluation_output_path": str(evaluation_output_path),
                "milestone_source_path": str(milestone_source_path) if milestone_source_path is not None else str(extraction_output_path) if extraction_output_path is not None else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
