"""Model clients behind one small interface, plus a cache in front of them.

Every client has `model`, `settings()` and `complete(system, messages, schema, max_tokens)`.
`messages` is a list of {"role": "user" | "assistant", "content": str}; `schema` is the
JSON schema the reply must follow. Wrap a client in CachedClient so a repeated request is
answered from SQLite instead of the API.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Reply:
    text: str
    input_tokens: int = 0       # uncached input
    output_tokens: int = 0      # includes thinking
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str = ""
    from_cache: bool = False


class AnthropicClient:
    """Claude through the Anthropic SDK, with the reply constrained to `schema`."""

    def __init__(self, model: str, effort: Optional[str] = None):
        import anthropic  # imported here so tests and --fake runs don't need a key

        self.model = model
        self.effort = effort
        self._client = anthropic.Anthropic()

    def settings(self) -> dict:
        return {"provider": "anthropic", "effort": self.effort}

    def complete(self, system: str, messages: list, schema: dict, max_tokens: int) -> Reply:
        output_config = {"format": {"type": "json_schema", "schema": schema}}
        if self.effort:
            output_config["effort"] = self.effort
        response = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config=output_config,
        )
        # Thinking blocks come first; the JSON reply is in the text blocks. A refusal
        # (stop_reason "refusal") may have no text, which later reads as no answer.
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        return Reply(
            text=text,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
            stop_reason=response.stop_reason or "",
        )


class OpenAIClient:
    """An OpenAI chat model, with the reply constrained to `schema`."""

    def __init__(self, model: str, temperature: Optional[float] = None):
        import openai

        self.model = model
        self.temperature = temperature  # None leaves the model's default
        self._client = openai.OpenAI()

    def settings(self) -> dict:
        return {"provider": "openai", "temperature": self.temperature}

    def complete(self, system: str, messages: list, schema: dict, max_tokens: int) -> Reply:
        kwargs = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema, "strict": True},
            },
            max_completion_tokens=max_tokens,
            **kwargs,
        )
        choice = response.choices[0]
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        return Reply(
            text=choice.message.content or "",  # None on a refusal
            input_tokens=(usage.prompt_tokens or 0) - cached,
            output_tokens=usage.completion_tokens or 0,
            cache_read_tokens=cached,
            stop_reason=choice.finish_reason or "",
        )


class FakeClient:
    """A stand-in model for tests and --fake runs. `respond(system, messages, schema)` returns the reply text."""

    def __init__(self, respond: Callable[[str, list, dict], str], model: str = "fake"):
        self.model = model
        self.respond = respond
        self.calls = 0

    def settings(self) -> dict:
        return {"provider": "fake"}

    def complete(self, system: str, messages: list, schema: dict, max_tokens: int) -> Reply:
        self.calls += 1
        text = self.respond(system, messages, schema)
        return Reply(text=text, input_tokens=len(system + str(messages)) // 4,
                     output_tokens=len(text) // 4, stop_reason="end_turn")


def make_client(model: str, effort: Optional[str] = None):
    """Pick the provider from the model name."""
    if model.startswith("claude"):
        return AnthropicClient(model, effort=effort)
    return OpenAIClient(model)


class CachedClient:
    """Answers repeated requests from the `responses` table and records token usage.

    The cache key covers the model, its settings, the prompt, the messages, the schema
    and max_tokens, so editing a prompt or changing a setting makes fresh calls.
    """

    def __init__(self, inner, store):
        self.inner = inner
        self.store = store
        self.model = inner.model

    def request(self, system: str, messages: list, schema: dict, max_tokens: int) -> dict:
        return {
            "model": self.inner.model,
            "settings": self.inner.settings(),
            "system": system,
            "messages": messages,
            "schema": schema,
            "max_tokens": max_tokens,
        }

    def complete(self, system: str, messages: list, schema: dict, max_tokens: int,
                 *, role: str, problem_id: Optional[str] = None) -> Reply:
        request = self.request(system, messages, schema, max_tokens)
        key = hashlib.sha256(
            json.dumps(request, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        cached = self.store.get_response(key)
        if cached:
            return Reply(
                text=cached["response_text"],
                input_tokens=cached["input_tokens"],
                output_tokens=cached["output_tokens"],
                cache_read_tokens=cached["cache_read_tokens"],
                cache_write_tokens=cached["cache_write_tokens"],
                stop_reason=cached["stop_reason"] or "",
                from_cache=True,
            )
        reply = self.inner.complete(system, messages, schema, max_tokens)
        self.store.put_response(key, self.inner.model, role, problem_id, request, reply)
        return reply
