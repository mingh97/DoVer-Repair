#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MEANINGFUL_MESSAGE_TYPES = {
    "GroupChatStart",
    "GroupChatMessage",
    "GroupChatAgentResponse",
    "GroupChatTermination",
}

MESSAGE_TYPE_PRIORITY = {
    "GroupChatTermination": 0,
    "GroupChatAgentResponse": 0,
    "GroupChatMessage": 1,
    "GroupChatStart": 2,
}

ENVELOPE_TYPE_PRIORITY = {
    "PublishMessageEnvelope": 0,
    "SendMessageEnvelope": 1,
    "ResponseMessageEnvelope": 2,
}


def _coerce_content(content: Any) -> str:
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content).strip()


def _normalize_envelope(envelope: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    message = envelope.get("message")
    if not isinstance(message, dict):
        return None

    message_type = message.get("type")
    if message_type not in MEANINGFUL_MESSAGE_TYPES:
        return None

    base: Dict[str, Any] = {
        "timestamp": envelope.get("timestamp"),
        "envelope_type": envelope.get("type"),
        "message_type": message_type,
        "sender": envelope.get("sender"),
        "recipient": envelope.get("recipient"),
        "id": envelope.get("id"),
    }

    if message_type == "GroupChatStart":
        messages = message.get("messages", [])
        normalized_messages: List[Dict[str, Any]] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            content = _coerce_content(item.get("content"))
            if not content:
                continue
            normalized_messages.append(
                {
                    "source": item.get("source"),
                    "type": item.get("type"),
                    "created_at": item.get("created_at"),
                    "content": content,
                }
            )
        if not normalized_messages:
            return None
        base["content"] = normalized_messages
        base["source"] = normalized_messages[0].get("source")
        base["created_at"] = normalized_messages[0].get("created_at")
        return base

    if message_type == "GroupChatMessage":
        inner = message.get("message", {})
        if not isinstance(inner, dict):
            return None
        content = _coerce_content(inner.get("content"))
        if not content:
            return None
        base["source"] = inner.get("source")
        base["content_type"] = inner.get("type")
        base["created_at"] = inner.get("created_at")
        base["content"] = content
        return base

    if message_type == "GroupChatAgentResponse":
        response = message.get("response", {})
        if not isinstance(response, dict):
            return None
        chat_message = response.get("chat_message", {})
        if not isinstance(chat_message, dict):
            return None
        content = _coerce_content(chat_message.get("content"))
        if not content:
            return None
        base["name"] = message.get("name")
        base["source"] = chat_message.get("source")
        base["content_type"] = chat_message.get("type")
        base["created_at"] = chat_message.get("created_at")
        base["content"] = content
        return base

    if message_type == "GroupChatTermination":
        inner = message.get("message", {})
        if not isinstance(inner, dict):
            return None
        content = _coerce_content(inner.get("content"))
        if not content:
            return None
        base["source"] = inner.get("source")
        base["content_type"] = inner.get("type")
        base["created_at"] = inner.get("created_at")
        base["content"] = content
        return base

    return None


def _iter_session_entries(history_obj: Any, all_sessions: bool) -> List[Dict[str, Any]]:
    sessions: List[Dict[str, Any]] = []

    if isinstance(history_obj, dict) and isinstance(history_obj.get("message_history"), dict):
        message_history = history_obj["message_history"]
        if all_sessions:
            for session_id, session_obj in message_history.items():
                if isinstance(session_obj, dict):
                    sessions.append({"session_id": str(session_id), "session": session_obj})
        else:
            current_session = str(history_obj.get("current_session", 0))
            session_obj = message_history.get(current_session, {})
            if isinstance(session_obj, dict):
                sessions.append({"session_id": current_session, "session": session_obj})
        return sessions

    if isinstance(history_obj, list):
        return [{"session_id": None, "session": {"messages": history_obj}}]

    if isinstance(history_obj, dict):
        return [{"session_id": None, "session": history_obj}]

    return []


def _content_signature(content: Any) -> str:
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _dedupe_key(item: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        item.get("session_id"),
        item.get("source"),
        item.get("created_at"),
        item.get("content_type"),
        _content_signature(item.get("content")),
    )


def _item_priority(item: Dict[str, Any]) -> Tuple[int, int, int]:
    message_type = str(item.get("message_type"))
    envelope_type = str(item.get("envelope_type"))
    timestamp = item.get("timestamp")
    timestamp_value = timestamp if isinstance(timestamp, int) else 10**18
    return (
        MESSAGE_TYPE_PRIORITY.get(message_type, 99),
        ENVELOPE_TYPE_PRIORITY.get(envelope_type, 99),
        timestamp_value,
    )


def _dedupe_entries(extracted: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    for item in extracted:
        key = _dedupe_key(item)
        existing = best_by_key.get(key)
        if existing is None or _item_priority(item) < _item_priority(existing):
            best_by_key[key] = item

    deduped = list(best_by_key.values())
    deduped.sort(
        key=lambda item: (
            item.get("session_id") is None,
            str(item.get("session_id")),
            item.get("timestamp") if isinstance(item.get("timestamp"), int) else -1,
        )
    )
    return deduped


def extract_meaningful_entries(history_obj: Any, all_sessions: bool = False, dedupe: bool = True) -> List[Dict[str, Any]]:
    extracted: List[Dict[str, Any]] = []

    for session_entry in _iter_session_entries(history_obj, all_sessions=all_sessions):
        session_id = session_entry["session_id"]
        session = session_entry["session"]
        messages = session.get("messages", []) if isinstance(session, dict) else []

        for index, envelope in enumerate(messages):
            if not isinstance(envelope, dict):
                continue
            normalized = _normalize_envelope(envelope)
            if normalized is None:
                continue
            extracted.append(
                {
                    "session_id": session_id,
                    "message_index": index,
                    **normalized,
                }
            )

    extracted.sort(key=lambda item: (item.get("session_id") is None, str(item.get("session_id")), item.get("timestamp") if isinstance(item.get("timestamp"), int) else -1))
    if dedupe:
        return _dedupe_entries(extracted)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract meaningful entries from a history JSON file")
    parser.add_argument("input", help="Path to history JSON file")
    parser.add_argument("-o", "--output", help="Path to output JSON file")
    parser.add_argument("--all-sessions", action="store_true", help="Extract from all sessions in message_history")
    parser.add_argument("--keep-duplicates", action="store_true", help="Keep duplicated send/publish/response entries")
    parser.add_argument("--stdout", action="store_true", help="Print JSON to stdout instead of writing a file")
    args = parser.parse_args()

    input_path = Path(args.input)
    history_obj = json.loads(input_path.read_text(encoding="utf-8"))
    extracted = extract_meaningful_entries(
        history_obj,
        all_sessions=args.all_sessions,
        dedupe=not args.keep_duplicates,
    )
    output_text = json.dumps(extracted, ensure_ascii=False, indent=2)

    if args.stdout:
        print(output_text)
        return

    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_meaningful.json")
    output_path.write_text(output_text, encoding="utf-8")
    print(str(output_path))


if __name__ == "__main__":
    main()
