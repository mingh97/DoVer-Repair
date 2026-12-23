#!/usr/bin/env python3
import argparse
import copy
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_TEAM_MODULE = "scripts.m1_agdebugger_test:get_full_m1_team"
LOCAL_HTTP_OPENER = build_opener(ProxyHandler({}))
BASE_URL = "http://127.0.0.1:8081/api"
AGDEBUGGER_SRC_ROOT = PROJECT_ROOT / "src" / "agdebugger" / "src"


def _json_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, ensure_ascii=False) == json.dumps(right, sort_keys=True, ensure_ascii=False)


def http_get_json(path: str) -> Any:
    with LOCAL_HTTP_OPENER.open(Request(f"{BASE_URL}{path}"), timeout=20) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def http_post_json(path: str, payload: dict | None = None) -> Any:
    data = json.dumps(payload or {}).encode("utf-8")
    with LOCAL_HTTP_OPENER.open(
        Request(
            f"{BASE_URL}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        ),
        timeout=30,
    ) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def collect_logs_snapshot() -> list[dict[str, Any]]:
    try:
        logs = http_get_json("/logs")
    except Exception:
        return []
    if not isinstance(logs, list):
        return []
    return [item for item in logs if isinstance(item, dict)]


def merge_log_snapshots(*snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for snapshot in snapshots:
        for item in snapshot:
            marker = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if marker in seen:
                continue
            seen.add(marker)
            merged.append(item)
    return merged


def is_tcp_port_available(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def pick_available_port(preferred_port: str | int) -> str:
    preferred = int(preferred_port)
    if is_tcp_port_available(preferred):
        return str(preferred)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def wait_server(proc: subprocess.Popen, timeout: float = 90.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            return False
        try:
            http_get_json("/loop_status")
            return True
        except Exception:
            time.sleep(1.0)
    return False


def wait_until_idle(poll: float = 2.0, stable: int = 2, max_wait: float = 900.0) -> bool:
    start = time.time()
    ok = 0
    while time.time() - start < max_wait:
        try:
            num_tasks = http_get_json("/num_tasks")
            num_tasks = int(num_tasks if isinstance(num_tasks, int) else num_tasks.get("value", 0))
            queue = http_get_json("/getMessageQueue")
            queue_len = len(queue) if isinstance(queue, list) else int(queue or 0)
            if num_tasks == 0 and queue_len == 0:
                ok += 1
                if ok >= stable:
                    return True
            else:
                ok = 0
        except Exception:
            ok = 0
        time.sleep(poll)
    return False


def has_groupchat_termination() -> bool:
    try:
        session = http_get_json("/getSessionHistory")
        messages = get_session_messages(session)
        for item in reversed(messages):
            msg = item.get("message", {}) if isinstance(item, dict) else {}
            if msg.get("type") == "GroupChatTermination":
                return True
    except Exception:
        return False
    return False


def wait_until_terminated(poll_interval: float = 2.0, max_wait_sec: int = 900) -> bool:
    start = time.time()
    while time.time() - start < max_wait_sec:
        if has_groupchat_termination():
            return True
        time.sleep(poll_interval)
    return False


def _extract_messages_from_session_payload(payload: Any) -> list[dict]:
    if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
        if any("timestamp" in item for item in payload):
            return payload
    if isinstance(payload, dict):
        messages = payload.get("messages", [])
        if isinstance(messages, list):
            return messages
    return []


def _collect_message_lists(value: Any) -> list[list[dict]]:
    collected: list[list[dict]] = []

    direct_messages = _extract_messages_from_session_payload(value)
    if direct_messages:
        collected.append(direct_messages)

    if isinstance(value, dict):
        for nested in value.values():
            collected.extend(_collect_message_lists(nested))
    elif isinstance(value, list):
        for nested in value:
            collected.extend(_collect_message_lists(nested))

    unique: list[list[dict]] = []
    seen_ids: set[int] = set()
    for messages in collected:
        marker = id(messages)
        if marker in seen_ids:
            continue
        seen_ids.add(marker)
        unique.append(messages)
    return unique


def get_all_session_message_lists(session: dict) -> list[list[dict]]:
    history = session.get("message_history", {})
    all_message_lists = _collect_message_lists(history)
    if not all_message_lists:
        all_message_lists = _collect_message_lists(session)
    return all_message_lists


def get_session_messages(session: dict) -> list[dict]:
    history = session.get("message_history", {})
    all_message_lists = get_all_session_message_lists(session)
    if not all_message_lists:
        return []

    current_session = session.get("current_session")
    if isinstance(history, dict):
        for key in (current_session, str(current_session) if current_session is not None else None):
            if key in history:
                messages = _extract_messages_from_session_payload(history.get(key))
                if messages:
                    return messages

    if len(all_message_lists) == 1:
        return all_message_lists[0]

    current_groupchat_lists = [
        messages
        for messages in all_message_lists
        if any(
            isinstance(item, dict) and ((item.get("message") or {}).get("type") == "GroupChatAgentResponse")
            for item in messages
        )
    ]
    if current_groupchat_lists:
        return max(current_groupchat_lists, key=len)

    return max(all_message_lists, key=len)


def get_groupchat_steps(session: dict) -> list[dict]:
    messages = get_session_messages(session)
    steps: list[dict] = []
    for item in messages:
        msg = (item or {}).get("message", {})
        if msg.get("type") != "GroupChatAgentResponse":
            continue
        chat = msg.get("response", {}).get("chat_message", {})
        steps.append(
            {
                "timestamp": item.get("timestamp"),
                "name": msg.get("name") or chat.get("source"),
                "content": chat.get("content"),
                "type": chat.get("type"),
                "message": msg,
            }
        )
    return steps


def get_current_session_messages(session: dict) -> list[dict]:
    return get_session_messages(session)


def replay_contains_edit(session, expected_content):
    """Reinjected messages can receive a new timestamp. Inspect only the active branch."""
    current = session.get("current_session")
    history = session.get("message_history", {})
    if not isinstance(history, dict) or current is None or not expected_content:
        return False
    branch = history.get(str(current), history.get(current))
    for item in _extract_messages_from_session_payload(branch):
        response = (item.get("message") or {}).get("response") or {}
        chat = response.get("chat_message") or {}
        if _json_equal(chat.get("content"), expected_content):
            return True
    return False


def verify_edit_applied(timestamp: int, expected_content: Any) -> bool:
    try:
        session = http_get_json("/getSessionHistory")
        _, item = find_message_by_timestamp(session, timestamp)
        msg = (item or {}).get("message", {})
        chat = (msg.get("response", {}) or {}).get("chat_message", {})
        return _json_equal(chat.get("content"), expected_content)
    except Exception:
        return False
    return False


def build_edited_message(original_message: dict, repaired_step_content: Any) -> dict:
    if not isinstance(original_message, dict) or not original_message:
        raise ValueError("original target message is missing or invalid")

    edited_message = copy.deepcopy(original_message)
    response = edited_message.get("response")
    if not isinstance(response, dict):
        raise ValueError("original target message does not contain a response payload")

    chat_message = response.get("chat_message")
    if not isinstance(chat_message, dict):
        raise ValueError("original target message does not contain chat_message")

    chat_message["content"] = repaired_step_content

    inner_messages = response.get("inner_messages")
    if isinstance(inner_messages, list) and len(inner_messages) == 1:
        inner_message = inner_messages[0]
        if isinstance(inner_message, dict) and inner_message.get("source") == chat_message.get("source"):
            inner_message["content"] = repaired_step_content

    return edited_message


def wait_for_edit_application(timestamp: int, expected_content: Any, timeout: float = 3.0, poll: float = 0.25) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if verify_edit_applied(timestamp, expected_content):
            return True
        time.sleep(poll)
    return verify_edit_applied(timestamp, expected_content)


def wait_for_post_replay_settle(max_wait: float = 900.0, poll: float = 2.0, stable: int = 2) -> dict[str, bool]:
    terminated = False
    idle = False
    start = time.time()
    stable_count = 0

    while time.time() - start < max_wait:
        terminated = terminated or has_groupchat_termination()
        try:
            num_tasks = http_get_json("/num_tasks")
            num_tasks = int(num_tasks if isinstance(num_tasks, int) else num_tasks.get("value", 0))
            queue = http_get_json("/getMessageQueue")
            queue_len = len(queue) if isinstance(queue, list) else int(queue or 0)
            is_idle = num_tasks == 0 and queue_len == 0
        except Exception:
            is_idle = False

        if is_idle:
            stable_count += 1
            if stable_count >= stable:
                idle = True
                break
        else:
            stable_count = 0

        if terminated and is_idle:
            idle = True
            break

        time.sleep(poll)

    if not idle:
        idle = wait_until_idle(poll=poll, stable=stable, max_wait=max(1.0, max_wait - (time.time() - start)))

    return {"terminated": terminated, "idle": idle}


def wait_for_termination_then_idle_fallback(
    termination_wait: float = 900.0,
    idle_wait: float = 10.0,
    poll: float = 1.0,
    stable: int = 2,
) -> dict[str, Any]:
    terminated = wait_until_terminated(poll_interval=poll, max_wait_sec=int(max(1.0, termination_wait)))
    if terminated:
        idle = wait_until_idle(poll=0.5, stable=stable, max_wait=5.0)
        return {
            "terminated": True,
            "idle": idle,
            "stop_reason": "terminated",
        }

    try:
        http_post_json("/stop_loop")
    except Exception:
        pass

    idle = wait_until_idle(poll=poll, stable=stable, max_wait=idle_wait)
    return {
        "terminated": False,
        "idle": idle,
        "stop_reason": "idle_fallback" if idle else "timeout",
    }


def patch_matching_queue_message(edited_message: dict, original_message: dict, original_content: Any) -> bool:
    try:
        queue = http_get_json("/getMessageQueue") or []
        original_response = original_message.get("response", {}) or {}
        original_chat = original_response.get("chat_message", {}) or {}
        original_name = original_message.get("name") or original_chat.get("source")
        target_q = None
        for i, qmsg in enumerate(queue):
            if not isinstance(qmsg, dict):
                continue
            if qmsg.get("type") != edited_message.get("type"):
                continue
            if qmsg.get("name") != original_name:
                continue
            qchat = (qmsg.get("response", {}) or {}).get("chat_message", {})
            if _json_equal(qchat.get("content"), original_content):
                target_q = i
                break
        if target_q is None:
            return False
        result = http_post_json("/editQueue", {"idx": target_q, "body": edited_message})
        return not (isinstance(result, dict) and result.get("status") == "error")
    except Exception:
        return False


def save_outputs(output_history_pickle: Path, output_cache_pickle: Path) -> dict[str, Any]:
    payload = {"history_path": str(output_history_pickle), "cache_path": str(output_cache_pickle)}
    try:
        result = http_post_json("/save_to_file_custom", payload)
    except Exception:
        result = http_post_json(
            f"/save_to_file_custom?history={output_history_pickle}&cache={output_cache_pickle}"
        )
    if isinstance(result, dict) and result.get("status") == "error":
        raise RuntimeError(str(result.get("message")))
    return result


def stop_loader_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return

    try:
        proc.terminate()
        proc.wait(timeout=10)
        return
    except Exception:
        pass

    try:
        if os.name == "nt":
            proc.send_signal(signal.SIGTERM)
        else:
            proc.kill()
        proc.wait(timeout=5)
    except Exception:
        pass


def infer_target_timestamp(repair_payload: dict) -> int | None:
    direct_ts = repair_payload.get("critical_timestamp")
    if isinstance(direct_ts, int):
        return direct_ts
    try:
        if direct_ts is not None and str(direct_ts).strip() != "":
            return int(direct_ts)
    except (TypeError, ValueError):
        pass

    selected_candidate = repair_payload.get("selected_root_cause_candidate")
    if isinstance(selected_candidate, dict):
        candidate_ts = selected_candidate.get("critical_timestamp")
        if isinstance(candidate_ts, int):
            return candidate_ts
        try:
            if candidate_ts is not None and str(candidate_ts).strip() != "":
                return int(candidate_ts)
        except (TypeError, ValueError):
            pass

    repair_context = repair_payload.get("repair_context")
    if isinstance(repair_context, dict):
        context_ts = repair_context.get("critical_timestamp")
        if isinstance(context_ts, int):
            return context_ts
        try:
            if context_ts is not None and str(context_ts).strip() != "":
                return int(context_ts)
        except (TypeError, ValueError):
            pass

    return None


def find_message_by_timestamp(session: dict, timestamp: int) -> tuple[int, dict]:
    for messages in get_all_session_message_lists(session):
        for idx, item in enumerate(messages):
            if item.get("timestamp") == timestamp:
                return idx, item
    raise ValueError(f"timestamp {timestamp} not found in current session history")


def resolve_target_message(
    session: dict,
    repair_payload: dict,
    critical_step: int,
    critical_module: str | None,
) -> tuple[int | None, int, dict]:
    target_timestamp = infer_target_timestamp(repair_payload)
    if target_timestamp is not None:
        try:
            message_index, target_item = find_message_by_timestamp(session, target_timestamp)
            return message_index, target_timestamp, target_item
        except ValueError:
            pass

    steps = get_groupchat_steps(session)
    target_index, target_step = find_target_step(steps, critical_step, critical_module)
    timestamp = target_step.get("timestamp")
    if not isinstance(timestamp, int):
        raise ValueError(f"resolved step {critical_step} does not have a valid timestamp")

    message_index, target_item = find_message_by_timestamp(session, timestamp)
    return message_index, timestamp, target_item


def find_target_step(steps: list[dict], critical_step: int, critical_module: str | None = None) -> tuple[int, dict]:
    if critical_step < 1:
        raise ValueError("critical_step must be >= 1")
    target_index = critical_step - 1
    if not (0 <= target_index < len(steps)):
        raise ValueError(f"critical_step {critical_step} out of range for {len(steps)} GroupChatAgentResponse steps")
    step = steps[target_index]
    if critical_module:
        name = str(step.get("name") or "")
        if critical_module.lower() == "planning" and "orchestrator" not in name.lower():
            raise ValueError(
                f"critical_step {critical_step} does not appear to map to an orchestrator step: name={name}"
            )
    return target_index, step


def resolve_scenario_dir(scenario: str, round_id: str) -> Path:
    round_dir = LOGS_DIR / f"scenario_{scenario}" / round_id
    if round_dir.exists():
        return round_dir
    return LOGS_DIR / f"scenario_{scenario}"


def resolve_default_paths(base_dir: Path, scenario: str, output_dir_name: str) -> dict[str, Path]:
    output_dir = base_dir / output_dir_name
    return {
        "base_dir": base_dir,
        "history_pickle": base_dir / f"scenario_{scenario}_history.pickle",
        "cache_pickle": base_dir / f"scenario_{scenario}_cache.pickle",
        "output_dir": output_dir,
        "output_history_pickle": output_dir / f"scenario_{scenario}_manual_history.pickle",
        "output_cache_pickle": output_dir / f"scenario_{scenario}_manual_cache.pickle",
        "output_history_json": output_dir / f"scenario_{scenario}_manual_history.json",
        "output_logs_json": output_dir / f"scenario_{scenario}_manual_logs.json",
    }


def load_repair_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def infer_scenario_from_repair_payload(repair_payload: dict) -> str | None:
    scenario = repair_payload.get("scenario")
    if scenario is not None and str(scenario).strip() != "":
        return str(scenario).strip()
    return None


def select_repair(repair_payload: dict, repair_id: int) -> dict:
    repairs = repair_payload.get("repairs") or []
    if not isinstance(repairs, list) or not repairs:
        raise ValueError("repair payload has no repairs")
    for repair in repairs:
        if int(repair.get("repair_id", -1)) == repair_id:
            return repair
    raise ValueError(f"repair_id {repair_id} not found")


def start_state_loader(history_path: Path, cache_path: Path, port: str, scenario: str, run_dir: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = env.get("PYTHONIOENCODING", "utf-8")
    env["PYTHONUTF8"] = env.get("PYTHONUTF8", "1")
    env["AGDEBUGGER_UVICORN_ACCESS_LOG"] = "false"
    env["AGDEBUGGER_UVICORN_LOG_LEVEL"] = "warning"
    env["M1_SCENARIO_ID"] = scenario
    env["M1_SESSION_OUT_DIR"] = str(run_dir)
    python_paths: list[str] = []
    if AGDEBUGGER_SRC_ROOT.exists():
        python_paths.append(str(AGDEBUGGER_SRC_ROOT))
    python_paths.append(str(PROJECT_ROOT))
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        python_paths.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    return subprocess.Popen(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "state_loader.py"),
            "--history",
            str(history_path),
            "--cache",
            str(cache_path),
            "--port",
            str(port),
            "--module",
            DEFAULT_TEAM_MODULE,
            "--quiet",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
    )


def run_single_repair(
    scenario: str,
    round_id: str,
    repair_json_path: Path,
    history_pickle: Path,
    cache_pickle: Path,
    output_history_pickle: Path,
    output_cache_pickle: Path,
    output_history_json: Path,
    output_logs_json: Path,
    repair_id: int,
    port: str,
) -> dict[str, Any]:
    global BASE_URL
    port = pick_available_port(port)
    BASE_URL = f"http://127.0.0.1:{port}/api"

    repair_payload = load_repair_payload(repair_json_path)
    critical_step = int(repair_payload.get("critical_step"))
    critical_module = repair_payload.get("critical_module")
    repair = select_repair(repair_payload, repair_id)
    repaired_step_content = repair.get("repaired_step_content")
    if repaired_step_content is None:
        raise ValueError("selected repair missing repaired_step_content")

    output_history_pickle.parent.mkdir(parents=True, exist_ok=True)
    output_cache_pickle.parent.mkdir(parents=True, exist_ok=True)
    output_history_json.parent.mkdir(parents=True, exist_ok=True)
    output_logs_json.parent.mkdir(parents=True, exist_ok=True)

    proc = start_state_loader(history_pickle, cache_pickle, port=port, scenario=scenario, run_dir=output_history_pickle.parent)
    edit_applied = False
    queue_patch_applied = False
    initial_logs: list[dict[str, Any]] = []
    pre_stop_logs: list[dict[str, Any]] = []
    post_stop_logs: list[dict[str, Any]] = []
    post_save_logs: list[dict[str, Any]] = []
    try:
        if not wait_server(proc, 90):
            raise RuntimeError(f"Backend not reachable on port {port}; state_loader exited={proc.poll() is not None}")

        initial_logs = collect_logs_snapshot()

        session = http_get_json("/getSessionHistory")
        target_message_index, timestamp, target_item = resolve_target_message(
            session=session,
            repair_payload=repair_payload,
            critical_step=critical_step,
            critical_module=critical_module,
        )
        original_message = target_item.get("message") or {}
        original_response = original_message.get("response", {}) or {}
        original_chat = original_response.get("chat_message", {}) or {}
        original_content = original_chat.get("content")
        edited_message = build_edited_message(original_message, repaired_step_content)

        edit_result = http_post_json(
            "/editAndRevertHistoryMessage",
            {"timestamp": timestamp, "body": edited_message},
        )
        if isinstance(edit_result, dict) and edit_result.get("status") == "error":
            message = edit_result.get("message")
            if isinstance(message, (dict, list)):
                message_text = json.dumps(message, ensure_ascii=False)
            else:
                message_text = str(message).strip() if message is not None else ""
            if not message_text or message_text == "{}":
                message_text = json.dumps(edit_result, ensure_ascii=False)
            raise RuntimeError(f"editAndRevertHistoryMessage failed: {message_text}")

        edit_applied = wait_for_edit_application(timestamp, repaired_step_content)
        if not edit_applied:
            queue_patch_applied = patch_matching_queue_message(edited_message, original_message, original_content)
            if queue_patch_applied:
                edit_applied = wait_for_edit_application(timestamp, repaired_step_content, timeout=8.0, poll=0.5)

        start_result = http_post_json("/start_loop")
        if isinstance(start_result, dict) and start_result.get("status") == "error":
            raise RuntimeError(str(start_result.get("message")))

        settle_state = wait_for_termination_then_idle_fallback(
            termination_wait=900.0,
            idle_wait=10.0,
            poll=1.0,
            stable=2,
        )
        terminated = settle_state["terminated"]
        idle = settle_state["idle"]
        stop_reason = settle_state["stop_reason"]

        pre_stop_logs = collect_logs_snapshot()

        try:
            http_post_json("/stop_loop")
        except Exception:
            pass

        time.sleep(1.0)
        post_stop_logs = collect_logs_snapshot()

        if not idle:
            wait_until_idle(poll=2.0, stable=2, max_wait=30.0)

        save_result = save_outputs(output_history_pickle, output_cache_pickle)

        time.sleep(1.0)
        post_save_logs = collect_logs_snapshot()

        session_after = http_get_json("/getSessionHistory")
        output_history_json.write_text(json.dumps(session_after, ensure_ascii=False, indent=2), encoding="utf-8")

        logs = merge_log_snapshots(initial_logs, pre_stop_logs, post_stop_logs, post_save_logs, collect_logs_snapshot())
        output_logs_json.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")

        edit_applied = replay_contains_edit(session_after, repaired_step_content)
        if not edit_applied:
            raise RuntimeError("Repair absent from active replay branch. Inspect saved logs before scoring.")
        return {
            "status": "ok",
            "scenario": scenario,
            "round": round_id,
            "critical_step": critical_step,
            "critical_timestamp": timestamp,
            "critical_module": critical_module,
            "target_message_index": target_message_index,
            "timestamp": timestamp,
            "selected_repair_id": repair_id,
            "repair_target": repair.get("repair_target"),
            "repair_json_path": str(repair_json_path),
            "port": port,
            "output_history_pickle": str(output_history_pickle),
            "output_cache_pickle": str(output_cache_pickle),
            "output_history_json": str(output_history_json),
            "output_logs_json": str(output_logs_json),
            "terminated": terminated,
            "idle_before_save": idle,
            "stop_reason": stop_reason,
            "edit_applied_in_history": edit_applied,
            "queue_patch_applied": queue_patch_applied,
            "save_result": save_result,
        }
    finally:
        try:
            http_post_json("/stop_loop")
        except Exception:
            pass
        stop_loader_process(proc)


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply one local repair suggestion by edit-and-revert and save corrected state")
    ap.add_argument("--scenario", default=None, help="Scenario id. Optional if present in repair JSON.")
    ap.add_argument("--round", default=None, help="Optional round id under logs/scenario_{id}/ when inferring defaults without --repair-json.")
    ap.add_argument("--repair-json", required=True, help="Path to local repair generation JSON")
    ap.add_argument("--history-pickle", default=None, help="Path to original scenario history pickle")
    ap.add_argument("--cache-pickle", default=None, help="Path to original scenario cache pickle")
    ap.add_argument("--output-dir-name", default="manual_edit_1", help="Subdirectory name for corrected outputs")
    ap.add_argument("--output-history-pickle", default=None, help="Output history pickle path")
    ap.add_argument("--output-cache-pickle", default=None, help="Output cache pickle path")
    ap.add_argument("--output-history-json", default=None, help="Output session history json path")
    ap.add_argument("--output-logs-json", default=None, help="Optional output logs json path")
    ap.add_argument("--repair-id", type=int, default=1, help="Repair id to apply from repairs[]")
    ap.add_argument("--port", default="8081", help="Port for temporary agdebugger server")
    args = ap.parse_args()

    repair_json_path = Path(args.repair_json)
    if not repair_json_path.exists():
        raise SystemExit(f"repair json not found: {repair_json_path}")

    repair_payload = load_repair_payload(repair_json_path)
    scenario = str(args.scenario).strip() if args.scenario is not None else infer_scenario_from_repair_payload(repair_payload)
    if not scenario:
        raise SystemExit("scenario missing. Provide --scenario or include scenario in repair JSON.")

    base_dir = repair_json_path.parent
    if args.round is not None:
        candidate_dir = resolve_scenario_dir(scenario, str(args.round))
        if candidate_dir.exists():
            base_dir = candidate_dir

    defaults = resolve_default_paths(base_dir, scenario, args.output_dir_name)
    history_pickle = Path(args.history_pickle) if args.history_pickle else defaults["history_pickle"]
    cache_pickle = Path(args.cache_pickle) if args.cache_pickle else defaults["cache_pickle"]
    output_history_pickle = Path(args.output_history_pickle) if args.output_history_pickle else defaults["output_history_pickle"]
    output_cache_pickle = Path(args.output_cache_pickle) if args.output_cache_pickle else defaults["output_cache_pickle"]
    output_history_json = Path(args.output_history_json) if args.output_history_json else defaults["output_history_json"]
    output_logs_json = Path(args.output_logs_json) if args.output_logs_json else defaults["output_logs_json"]

    if not history_pickle.exists():
        raise SystemExit(f"history pickle not found: {history_pickle}")
    if not cache_pickle.exists():
        raise SystemExit(f"cache pickle not found: {cache_pickle}")

    result = run_single_repair(
        scenario=scenario,
        round_id=str(args.round) if args.round is not None else "",
        repair_json_path=repair_json_path,
        history_pickle=history_pickle,
        cache_pickle=cache_pickle,
        output_history_pickle=output_history_pickle,
        output_cache_pickle=output_cache_pickle,
        output_history_json=output_history_json,
        output_logs_json=output_logs_json,
        repair_id=int(args.repair_id),
        port=str(args.port),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))



if __name__ == "__main__":
    main()
