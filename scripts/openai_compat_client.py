import os
from typing import Any, Dict, List, Optional
from openai import OpenAI

OPENAI_API_KEY_ENV_VAR = "OPENAI_API_KEY"
OPENAI_BASE_URL_ENV_VAR = "OPENAI_BASE_URL"
DEFAULT_OPENAI_BASE_URL = os.environ.get(OPENAI_BASE_URL_ENV_VAR, "https://api.openai.com/v1")


def _extract_usage(resp: Any) -> Dict[str, int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def resolve_api_base(api_base: Optional[str], azure_endpoint: Optional[str]) -> str:
    return api_base or azure_endpoint or os.environ.get(OPENAI_BASE_URL_ENV_VAR) or DEFAULT_OPENAI_BASE_URL


def resolve_api_key(api_key: Optional[str]) -> str:
    resolved = api_key or os.environ.get(OPENAI_API_KEY_ENV_VAR)
    if not resolved:
        raise RuntimeError("OpenAI API key is required. Set OPENAI_API_KEY or pass --api-key.")
    return resolved


def _format_model_request_error(exc: Exception, model: str) -> RuntimeError:
    message = str(exc)
    lowered = message.lower()
    if "no available channels" in lowered or "无可用渠道" in message:
        return RuntimeError(
            f"Model '{model}' is not currently available on the configured relay/base_url. "
            "The relay reports no available channels/distributors for this model. "
            "Please switch to a model that the relay actually exposes, or configure the relay to enable this model. "
            f"Original error: {message}"
        )
    return RuntimeError(f"Model request failed for '{model}': {message}")


def make_openai_client(api_base: Optional[str], api_key: Optional[str], azure_endpoint: Optional[str] = None) -> OpenAI:
    client_kwargs: Dict[str, Any] = {
        "api_key": resolve_api_key(api_key),
        "base_url": resolve_api_base(api_base, azure_endpoint),
    }
    return OpenAI(**client_kwargs)


def chat_once_with_usage(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    try:
        resp = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens)
    except Exception as exc:
        raise _format_model_request_error(exc, model) from exc
    return {
        "content": (resp.choices[0].message.content or "").strip(),
        "usage": _extract_usage(resp),
    }


def chat_once(client: OpenAI, model: str, messages: List[Dict[str, str]], max_tokens: int = 1024) -> str:
    return chat_once_with_usage(client, model=model, messages=messages, max_tokens=max_tokens)["content"]


def chat_json_once_with_usage(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except Exception:
        try:
            resp = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens)
        except Exception as exc:
            raise _format_model_request_error(exc, model) from exc
    return {
        "content": (resp.choices[0].message.content or "").strip(),
        "usage": _extract_usage(resp),
    }


def chat_json_once(client: OpenAI, model: str, messages: List[Dict[str, str]], max_tokens: int = 1024) -> str:
    return chat_json_once_with_usage(client, model=model, messages=messages, max_tokens=max_tokens)["content"]
