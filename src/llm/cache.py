"""A cache in front of any model client, stored in the `responses` table."""

import hashlib
import json
from typing import Optional

from llm.clients import Reply
from llm.replies import is_usable


class CachedClient:
    """Answers repeated requests from the `responses` table and records token usage.

    The cache key covers the model, its settings, the prompt, the messages, the schema
    and max_tokens, so editing a prompt or changing a setting makes fresh calls.

    Every reply is saved, but only a usable one is reused: a cut-off or malformed reply
    is requested again on the next run and replaced. With a `run_id`, each request is
    also linked to that run, so a run's cost can be reported on its own.
    """

    def __init__(self, inner, store, run_id: Optional[str] = None):
        self.inner = inner
        self.store = store
        self.model = inner.model
        self.run_id = run_id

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
        if cached and is_usable(cached["response_text"], cached["stop_reason"], schema):
            self._link_to_run(problem_id, key)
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
        self._link_to_run(problem_id, key)
        return reply

    def _link_to_run(self, problem_id: Optional[str], key: str) -> None:
        if self.run_id and problem_id:
            self.store.link_run_request(self.run_id, problem_id, key)
