"""A live OpenAI-compatible transport for the specification advisor.

The advisor contract is one method, ``complete(prompt, schema) -> JSON object``,
and :class:`~fogbus6_core.intelligence.llm_advisor.LLMSpecAdvisorPlugin` is
written against it. This module supplies the network side for an
OpenAI-compatible chat-completions endpoint (DeepSeek's ``/chat/completions`` is
the one the campaign uses), leaving the advisor, the certificate and the replay
path untouched.

Three properties matter more than speed here:

* **Determinism through temperature.** ``temperature=0`` plus a recorded
  exchange is what makes a model run reproducible at all; the recording, not
  the model, is the artefact a paper can replay.
* **JSON mode, validated.** The endpoint is asked for a JSON object and the
  reply is parsed and checked to be one. A model that answers prose raises
  :class:`LiveTransportError` rather than reaching the advisor's parser.
* **No key in code or logs.** The key is passed in and never written; the
  request object is not logged.

The transport is deliberately thin: retries on transient status codes, a timeout,
and nothing else.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["DeepSeekTransport", "LiveTransportError"]


class LiveTransportError(RuntimeError):
    """The endpoint could not be reached, or its reply was not a usable object.

    ``retryable`` records whether the fault is the kind a second attempt can
    cure. Until this flag existed, the class documented the campaign's real
    failure — a reasoning model spending the whole ``max_tokens`` budget on
    ``reasoning_content`` and returning ``finish_reason="length"`` with empty
    content — and then gave that failure zero retries, because the empty-reply
    guard raised *inside* the ``try`` whose handlers only caught HTTP and socket
    errors. It also incremented ``calls`` before validating, so a reply the
    transport rejected was still counted as one of the session's calls.
    """

    def __init__(self, message: str, *, retryable: bool = False,
                 finish_reason: str | None = None) -> None:
        super().__init__(message)
        self.retryable = bool(retryable)
        self.finish_reason = finish_reason


@dataclass
class DeepSeekTransport:
    """``complete(prompt, schema)`` against an OpenAI-compatible endpoint.

    Args:
        api_key: the bearer token. Required; an empty key raises.
        model: the model name the endpoint expects.
        base_url: the API root, without a trailing slash.
        timeout_s: per-request timeout.
        max_retries: retries on 429 and 5xx, with linear backoff.
        temperature: sampling temperature; zero for a reproducible session.
        max_tokens: reply cap. The campaign's model is a reasoning model: it
            emits ``reasoning_content`` before ``content``, and on a 1200-token
            budget the reasoning consumed all of it and every reply came back
            empty (finish_reason "length"). The cap therefore has to cover the
            reasoning as well as the few hundred tokens of the reply.
    """

    api_key: str
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    timeout_s: float = 90.0
    max_retries: int = 3
    temperature: float = 0.0
    max_tokens: int = 8192
    #: Validated replies returned to the caller. A call is counted only after
    #: its reply has been parsed into a JSON object, so ``calls`` is the number
    #: of calls the session actually got answers from.
    calls: int = field(default=0, init=False)
    #: Attempts that failed, by category (``http``, ``network``, ``truncated``,
    #: ``empty``, ``choice_less``, ``malformed``). A transient failure is
    #: retained here even when the next attempt succeeds.
    failed_calls: int = field(default=0, init=False)
    #: ``failed_calls`` split by kind, so a campaign can report *why* a session
    #: lost calls instead of only how many.
    failure_kinds: dict[str, int] = field(default_factory=dict, init=False)
    usage: list[dict[str, Any]] = field(default_factory=list, init=False)

    #: Status codes that are worth retrying. 429 and 5xx are transient by
    #: contract; a 4xx is the caller's fault and must not be retried.
    RETRYABLE_STATUS: tuple[int, ...] = (429, 500, 502, 503, 504)

    def _failed(self, kind: str) -> None:
        self.failed_calls += 1
        self.failure_kinds[kind] = self.failure_kinds.get(kind, 0) + 1

    def __post_init__(self) -> None:
        if not self.api_key:
            raise LiveTransportError("api_key is empty")
        if not self.base_url.startswith("http"):
            raise LiveTransportError(f"base_url must be http(s), got {self.base_url!r}")

    def _system_message(self, schema: Mapping[str, Any]) -> str:
        return (
            "You configure a computing-continuum scheduler. Reply with a single "
            "JSON object and nothing else, conforming to this schema: "
            + json.dumps(schema)
            + ". Physical weights must be non-negative and at least one positive; "
            "shaping weights are optional and are audited against the physical "
            "objective; epsilon_load and epsilon_sec are ratios in [0, 1]."
        )

    def complete(self, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._system_message(schema)},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        payload = json.dumps(body).encode()
        trimmed = self.base_url.rstrip("/")
        url = (
            trimmed
            if trimmed.endswith("/chat/completions")
            else trimmed + "/chat/completions"
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                url, data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + self.api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                    raw = resp.read()
                try:
                    document = json.loads(raw)
                except ValueError as exc:
                    raise _TransientReply(
                        "the provider response was not JSON", "malformed_response"
                    ) from exc
                return self._validate_reply(document)
            except urllib.error.HTTPError as exc:
                last_error = exc
                self._failed("http")
                if exc.code in self.RETRYABLE_STATUS and attempt < self.max_retries:
                    time.sleep(1.0 + attempt)
                    continue
                raise LiveTransportError(
                    f"HTTP {exc.code} from {url}",
                    retryable=exc.code in self.RETRYABLE_STATUS,
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
                self._failed("network")
                if attempt < self.max_retries:
                    time.sleep(1.0 + attempt)
                    continue
                raise LiveTransportError(
                    f"cannot reach {url}: {exc}", retryable=True
                ) from exc
            except _TransientReply as exc:
                last_error = exc
                self._failed(exc.kind)
                if attempt < self.max_retries:
                    time.sleep(1.0 + attempt)
                    continue
                raise LiveTransportError(
                    str(exc), retryable=True, finish_reason=exc.finish_reason
                ) from exc
            except _PermanentReply as exc:
                last_error = exc
                self._failed(exc.kind)
                raise LiveTransportError(
                    str(exc), retryable=False, finish_reason=exc.finish_reason
                ) from exc
        raise LiveTransportError(f"all attempts failed: {last_error}", retryable=True)

    # -- reply validation -------------------------------------------------

    def _validate_reply(self, document: Any) -> Mapping[str, Any]:
        """Parse the provider document, counting the call only once it is usable.

        Raises ``_TransientReply`` for a reply the transport declares temporary
        (empty content, a length-truncated reply, a choice-less document) and
        ``_PermanentReply`` for a reply that is structurally wrong in a way a
        retry will not fix. Only a usable JSON object increments ``calls``.
        """
        if not isinstance(document, dict):
            raise _PermanentReply(
                "the provider returned a JSON value that is not an object", "malformed"
            )
        choices = document.get("choices")
        if not isinstance(choices, list) or not choices:
            raise _TransientReply(
                "the reply carried no choices", "choice_less"
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise _PermanentReply(
                "the first choice is not a JSON object", "malformed"
            )
        finish_reason = choice.get("finish_reason")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        content = content or ""
        if not isinstance(content, str):
            raise _PermanentReply(
                "the reply content is not a string", "malformed",
                finish_reason=finish_reason,
            )
        if not content.strip():
            raise _TransientReply(
                f"the reply carried no content (finish_reason {finish_reason!r}); a "
                "reasoning model can spend the whole token budget on "
                "reasoning_content",
                "truncated" if finish_reason == "length" else "empty",
                finish_reason=finish_reason,
            )
        cleaned = content.strip()
        if cleaned.startswith("```") and cleaned.endswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```json"):
                cleaned = "\n".join(lines[1:-1]).strip()
        try:
            reply = json.loads(cleaned)
        except ValueError as exc:
            if finish_reason == "length":
                raise _TransientReply(
                    f"the reply was truncated mid-JSON (finish_reason 'length'); "
                    f"raise max_tokens above {self.max_tokens}",
                    "truncated",
                    finish_reason=finish_reason,
                ) from exc
            raise _PermanentReply(
                "the reply content was not JSON", "prose",
                finish_reason=finish_reason,
            ) from exc
        if not isinstance(reply, dict):
            raise _PermanentReply(
                "the model replied with a JSON value that is not an object",
                "malformed",
                finish_reason=finish_reason,
            )
        self.calls += 1
        if isinstance(document.get("usage"), dict):
            self.usage.append(document["usage"])
        return reply


class _ReplyFault(Exception):
    """Internal: a reply the transport rejects, classified by retryability."""

    kind = "malformed"

    def __init__(self, message: str, kind: str, finish_reason: str | None = None):
        super().__init__(message)
        self.kind = kind
        self.finish_reason = finish_reason


class _TransientReply(_ReplyFault):
    """A reply fault declared temporary: empty, truncated or choice-less."""


class _PermanentReply(_ReplyFault):
    """A reply fault a retry cannot fix: prose, or a non-object JSON value."""
