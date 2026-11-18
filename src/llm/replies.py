"""Read fields out of a model's JSON reply."""

import json
import re
from typing import Optional

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
TRUNCATED_STOP_REASONS = {"length", "max_tokens"}  # OpenAI, Anthropic


def parse_json(text: str) -> Optional[dict]:
    """Return the reply as a dict, or None if it isn't a JSON object.

    Structured outputs should always give clean JSON; this also accepts a reply wrapped
    in a code fence or with text around the object, for models that only had the prompt.
    """
    if not text:
        return None
    cleaned = _FENCE.sub("", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def read_field(text: str, field: str) -> Optional[str]:
    """Return a string field of the reply, stripped, or None if it is missing or empty."""
    reply = parse_json(text)
    if reply is None:
        return None
    value = reply.get(field)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def read_final_answer(text: str) -> Optional[str]:
    return read_field(text, "final_answer")


def is_usable(text: str, stop_reason: str, schema: dict) -> bool:
    """Whether a reply is complete and has the fields `schema` requires.

    An empty field is still usable: it is the model's answer. A cut-off, empty or malformed
    reply is not, so the cache asks the model again instead of reusing it.
    """
    if stop_reason in TRUNCATED_STOP_REASONS:
        return False
    reply = parse_json(text)
    if reply is None:
        return False
    properties = schema.get("properties", {})
    for field in schema.get("required", []):
        if field not in reply:
            return False
        allowed = properties.get(field, {}).get("enum")
        if allowed is not None and reply[field] not in allowed:
            return False
    return True
