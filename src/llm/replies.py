"""Read fields out of a model's JSON reply."""

import json
import re
from typing import Optional

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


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
