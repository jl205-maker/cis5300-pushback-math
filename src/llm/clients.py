"""Model clients behind one small interface.

Every client has `model`, `settings()` and `complete(system, messages, schema, max_tokens)`.
`messages` is a list of {"role": "user" | "assistant", "content": str}; `schema` is the
JSON schema the reply must follow. Wrap a client in llm.cache.CachedClient so a repeated
request is answered from SQLite instead of the API.
"""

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

    def __init__(self, model: str, effort: Optional[str] = None, max_retries: int = 2):
        self.model = model
        self.effort = effort
        self.max_retries = max_retries
        self._sdk = None

    @property
    def _client(self):
        # Created on the first real call, so a run answered entirely from the cache
        # needs no API key.
        if self._sdk is None:
            import anthropic
            self._sdk = anthropic.Anthropic(max_retries=self.max_retries)
        return self._sdk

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

    def __init__(self, model: str, effort: Optional[str] = None, temperature: Optional[float] = None,
                 max_retries: int = 2):
        self.model = model
        self.effort = effort  # reasoning effort; only reasoning models accept it
        self.temperature = temperature  # None leaves the model's default
        self.max_retries = max_retries
        self._sdk = None

    @property
    def _client(self):
        # Created on the first real call, so a run answered entirely from the cache
        # needs no API key.
        if self._sdk is None:
            import openai
            self._sdk = openai.OpenAI(max_retries=self.max_retries)
        return self._sdk

    @property
    def _api_model(self) -> str:
        """The model id sent to the API; `model` also names the run and keys the cache."""
        return self.model

    def settings(self) -> dict:
        return {"provider": "openai", "effort": self.effort, "temperature": self.temperature}

    def _request_options(self) -> dict:
        return {"reasoning_effort": self.effort} if self.effort else {}

    def complete(self, system: str, messages: list, schema: dict, max_tokens: int) -> Reply:
        kwargs = self._request_options()
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = self._client.chat.completions.create(
            model=self._api_model,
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


class OpenRouterClient(OpenAIClient):
    """An open-weight model served by OpenRouter, through its OpenAI-compatible API.

    `effort` sets OpenRouter's reasoning effort ("none" turns reasoning off). Requests go
    only to providers that support every parameter sent, so the JSON schema is enforced.
    """

    def settings(self) -> dict:
        return {"provider": "openrouter", "effort": self.effort, "temperature": self.temperature}

    def _request_options(self) -> dict:
        import config
        extra = {} if self.model in config.OPENROUTER_ANY_PROVIDER else {"provider": {"require_parameters": True}}
        if self.effort:
            extra["reasoning"] = {"effort": self.effort}
        return {"extra_body": extra}

    @property
    def _client(self):
        if self._sdk is None:
            import os
            import openai
            import config
            self._sdk = openai.OpenAI(base_url=config.OPENROUTER_BASE_URL, max_retries=self.max_retries,
                                      api_key=os.environ.get("OPENROUTER_API_KEY"),
                                      timeout=config.OPENROUTER_TIMEOUT)
        return self._sdk


class InworldClient(OpenAIClient):
    """A model served by the Inworld router, through its OpenAI-compatible API.

    The model name is "inworld:" plus Inworld's id, such as "inworld:groq/openai/gpt-oss-120b",
    where the part before the first "/" is the provider. The key (INWORLD_API_KEY) is the
    Base64 credential from the Inworld Portal, sent as-is with Basic auth. `effort` is sent
    as the top-level `reasoning_effort`, as for OpenAI.
    """

    def settings(self) -> dict:
        return {"provider": "inworld", "effort": self.effort, "temperature": self.temperature}

    @property
    def _api_model(self) -> str:
        return self.model.removeprefix(INWORLD_PREFIX)

    @property
    def _client(self):
        if self._sdk is None:
            import os
            import openai
            import config
            key = os.environ.get("INWORLD_API_KEY")
            self._sdk = openai.OpenAI(base_url=config.INWORLD_BASE_URL, max_retries=self.max_retries,
                                      api_key=key, default_headers={"Authorization": f"Basic {key}"},
                                      timeout=config.OPENROUTER_TIMEOUT)
        return self._sdk


INWORLD_PREFIX = "inworld:"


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


def make_client(model: str, effort: Optional[str] = None, max_retries: int = 2):
    """Pick the provider from the model name: "claude..." is Anthropic, "inworld:..." is the
    Inworld router, "org/model" is OpenRouter, anything else OpenAI.

    `max_retries` is passed to the SDK, which retries 429, 408, 409 and 5xx responses and
    connection errors with exponential backoff.
    """
    if model.startswith("claude"):
        return AnthropicClient(model, effort=effort, max_retries=max_retries)
    if model.startswith(INWORLD_PREFIX):
        return InworldClient(model, effort=effort, max_retries=max_retries)
    if "/" in model:  # an OpenRouter id such as "openai/gpt-oss-20b"
        return OpenRouterClient(model, effort=effort, max_retries=max_retries)
    return OpenAIClient(model, effort=effort, max_retries=max_retries)
