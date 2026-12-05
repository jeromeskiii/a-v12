"""MartLLM provider for Architect V12 - the v0.5 live-model requirement.

``A-V12.md`` left "Live model reliability" BLOCKED because Ollama was unavailable, so every
proposal in that report came from a deterministic fixture. This module is the hosted
replacement: one OpenAI-compatible endpoint (``https://api.martllm.com/v1``) in front of
Claude, GPT, Gemini, DeepSeek and Qwen, with the controls the report claims and none it does not.

What it enforces
- **Fixed roster.** A model id absent from ``configs/martllm-models.json`` is refused before a
  request is built, so the host selects the model and the model never selects itself.
- **One action per request.** No tool loop lives here; the V12 runtime owns dispatch.
- **Hard money ceiling.** The worst case (every prompt token plus every ``max_tokens`` at the
  roster's ceiling price) is checked against the run budget before the request is sent, and
  ``provider.max_price`` caps what the provider may bill per 1M tokens. Understated ceilings
  weaken that bound: the roster's numbers are the operator's claim, not the provider's.
- **Hard wall-clock bound.** The socket timeout is the kill switch; urllib has no other one.
- **Schema check on the proposal.** A reply that fails it is an *uncertain effect*: the tokens
  were billed, the action is unusable. It is never retried here.
- **Cost from the provider.** ``usage.cost_usd`` (else the ``X-MartLLM-Cost-USD`` header), never
  an estimate unless neither is present, and then the proposal is flagged.

What it does not do (deliberate, matching the report's residual risks)
- no streaming, so cancellation is cooperative at request boundaries, not mid-token;
- no metering beyond the per-call usage the provider returns;
- no OS isolation: this is a network client, not a sandbox.

ponytail: prompt tokens are estimated at 3 characters per token, an upper bound for English and
code. Ceiling: a pathological prompt (dense CJK, base64) can under-estimate the worst case by
~2x. Upgrade path: count with the model's tokenizer before dispatch.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://api.martllm.com/v1"
ROSTER_SCHEMA = "architect.v12.martllm_roster/v1"
ROSTER_PATH = Path(__file__).resolve().parent / "configs" / "martllm-models.json"
KEY_ENV = "MARTLLM_API_KEY"
KEY_FILE = Path.home() / ".uberllm" / "key"
_CHARS_PER_TOKEN = 3
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class MartLLMError(RuntimeError):
    """Base error. ``uncertain`` marks effects a human has to reconcile against the world."""

    uncertain = False


class UnknownModel(MartLLMError):
    """The requested model is not on the host roster."""


class BudgetExceeded(MartLLMError):
    """The run budget would be passed. Raised before sending, and again after a charge."""


class Cancelled(MartLLMError):
    """The caller's cancel predicate was true at a request boundary. Nothing was sent."""


class Refused(MartLLMError):
    """400/401/402/403: a bad request or a money refusal. Answered at once, nothing billed."""


class ProviderUnavailable(MartLLMError):
    """429/5xx or a connection that failed before an answer. Nothing billed; safe to re-dispatch."""


class DeadlineExceeded(MartLLMError):
    """No answer inside the deadline. The request may have reached the provider: reconcile it."""

    uncertain = True


class InvalidOutput(MartLLMError):
    """A reply that does not satisfy the action schema. Tokens billed, action unusable."""

    uncertain = True


@dataclass(frozen=True)
class Proposal:
    """One model reply, priced the way the provider billed it."""

    model: str
    answered_by: str
    text: str
    action: Mapping[str, Any] | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: Decimal
    billed_estimate: bool
    duration_s: float


def read_key() -> str | None:
    """``$MARTLLM_API_KEY`` if set, else ``~/.uberllm/key``. Never logged, never echoed."""
    from_env = os.environ.get(KEY_ENV, "").strip()
    if from_env:
        return from_env
    if KEY_FILE.is_file():
        return KEY_FILE.read_text(encoding="utf-8").strip() or None
    return None


def load_roster(path: Path = ROSTER_PATH) -> dict[str, dict[str, Any]]:
    """The host's model roster. A malformed or empty file fails here, not mid-run."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != ROSTER_SCHEMA:
        raise MartLLMError(f"{path}: expected schema {ROSTER_SCHEMA!r}, got {data.get('schema')!r}")
    models = data.get("models") or {}
    if not models:
        raise MartLLMError(f"{path}: roster is empty")
    return models


def estimate_tokens(text: str) -> int:
    return -(-len(text) // _CHARS_PER_TOKEN)


def _decimal_or_none(value: object) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (ArithmeticError, ValueError):
        return None


def _error_code(payload: str) -> str:
    try:
        body = json.loads(payload)
    except ValueError:
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("code") or error.get("type") or "")
    return str(error or "")


def _matches(value: object, expected: type) -> bool:
    if expected is float:
        return isinstance(value, int | float) and not isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, expected)


def _snippet(text: str, limit: int = 120) -> str:
    """First ``limit`` characters, for an operator reading a failure. One line, no newlines."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else f"{flat[:limit]}..."


_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*(.*?)\s*```$", re.DOTALL)


def _strip_fence(text: str) -> str:
    """Drop one surrounding code fence. Models add it; it carries no meaning.

    Nothing else is forgiven: prose around the object, a second object, or a wrong field type
    still fails the schema, because those are the model breaking the contract rather than a
    formatting habit the runner can normalise away.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    match = _FENCE.match(stripped)
    if match:
        return match.group(1).strip()
    body = stripped[3:]
    return body.split("\n", 1)[1].strip() if "\n" in body else body.strip()


def _check_action(text: str, schema: Mapping[str, type]) -> dict[str, Any]:
    """Structural check of the proposal: a flat mapping of key -> Python type.

    ponytail: hand-rolled instead of jsonschema. Ceiling: no $ref, no oneOf, no patterns.
    Upgrade path: the Draft 2020-12 validator V12 already depends on, once an action schema
    needs more than flat typed keys.
    """
    try:
        action = json.loads(_strip_fence(text))
    except ValueError:
        raise InvalidOutput(f"reply is not JSON: {_snippet(text)!r}; effect uncertain") from None
    if not isinstance(action, dict):
        raise InvalidOutput(
            f"reply is {type(action).__name__}, not an object: {_snippet(text)!r}; effect uncertain"
        )
    for key, expected in schema.items():
        if key not in action:
            raise InvalidOutput(f"reply is missing {key!r}: {_snippet(text)!r}; effect uncertain")
        if not _matches(action[key], expected):
            found = type(action[key]).__name__
            raise InvalidOutput(
                f"{key!r} is {found}, expected {expected.__name__}: {_snippet(text)!r}; effect uncertain"
            )
    return action


def _read_reply(payload: Mapping[str, Any]) -> tuple[str, int, int, Decimal | None]:
    try:
        text = payload["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise InvalidOutput(f"reply carries no choices[0].message.content: {exc!r}") from exc
    usage = payload.get("usage") or {}
    return (
        str(text),
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        _decimal_or_none(usage.get("cost_usd")),
    )


class MartLLMProvider:
    """One host-selected model behind MartLLM's OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        roster: Mapping[str, Mapping[str, Any]] | None = None,
        max_tokens: int = 512,
        timeout_s: float = 120.0,
        budget_usd: Decimal = Decimal("0.25"),
        project: str = "architect-v12",
    ) -> None:
        entries = dict(roster) if roster is not None else load_roster()
        if model not in entries:
            raise UnknownModel(
                f"{model!r} is not on the host roster ({len(entries)} entries); "
                "the host selects the model, never the model itself"
            )
        self._spec = entries[model]
        self._model = model
        self._key = api_key if api_key is not None else read_key()
        if not self._key:
            raise MartLLMError(f"no MartLLM key: set ${KEY_ENV} or write {KEY_FILE}")
        self._base_url = base_url.rstrip("/")
        self._max_tokens = int(max_tokens)
        self._timeout_s = float(timeout_s)
        self._budget = Decimal(budget_usd)
        self._spent = Decimal("0")
        self._project = project

    @property
    def model(self) -> str:
        return self._model

    @property
    def adapter_id(self) -> str:
        return f"martllm:{self._model}"

    @property
    def spent_usd(self) -> Decimal:
        return self._spent

    @property
    def remaining_usd(self) -> Decimal:
        return self._budget - self._spent

    @property
    def context_length(self) -> int:
        return int(self._spec.get("context_length", 0))

    def worst_case_usd(self, prompt_text: str) -> Decimal:
        """Every prompt token and every ``max_tokens`` at the roster's ceiling price."""
        price = self._spec["max_price"]
        return (
            Decimal(estimate_tokens(prompt_text)) * Decimal(str(price["prompt"]))
            + Decimal(self._max_tokens) * Decimal(str(price["completion"]))
        ) / Decimal(1_000_000)

    def invoke(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        actions_schema: Mapping[str, type] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> Proposal:
        """Send one proposal request. Raises a ``MartLLMError`` subclass; never retries.

        ``cancel`` is checked once, before the request: urllib cannot be interrupted mid-read,
        so the socket timeout is the only hard stop and a cancel during a call surfaces as
        ``DeadlineExceeded`` (uncertain) rather than as ``Cancelled``.
        """
        if cancel is not None and cancel():
            raise Cancelled("cancelled at the request boundary; nothing was sent")
        prompt_text = "\n".join(str(message.get("content", "")) for message in messages)
        worst = self.worst_case_usd(prompt_text)
        if self._spent + worst > self._budget:
            raise BudgetExceeded(
                f"worst case {worst:.6f} + spent {self._spent:.6f} exceeds budget {self._budget:.6f}"
            )
        body = {
            "model": self._model,
            "messages": [dict(message) for message in messages],
            "max_tokens": self._max_tokens,
            "temperature": 0,
            "provider": {"max_price": {k: float(v) for k, v in self._spec["max_price"].items()}},
            "metadata": {"project": self._project},
        }
        started = time.monotonic()
        headers, payload = self._post(body)
        duration_s = time.monotonic() - started
        text, prompt_tokens, completion_tokens, usage_cost = _read_reply(payload)
        cost = usage_cost
        if cost is None:
            cost = _decimal_or_none(headers.get("X-MartLLM-Cost-USD"))
        billed_estimate = cost is None
        if cost is None:
            cost = worst
        self._spent += cost
        if self._spent > self._budget:
            raise BudgetExceeded(
                f"charged {cost:.6f}; run total {self._spent:.6f} is past budget {self._budget:.6f}"
            )
        action = _check_action(text, actions_schema) if actions_schema is not None else None
        return Proposal(
            model=self._model,
            answered_by=str(payload.get("model") or ""),
            text=text,
            action=action,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            billed_estimate=billed_estimate,
            duration_s=duration_s,
        )

    def _post(self, body: Mapping[str, Any]) -> tuple[Any, Mapping[str, Any]]:
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self._key}",
                "content-type": "application/json",
                "accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                return response.headers, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = f"HTTP {exc.code}"
            code = _error_code(exc.read().decode("utf-8", "replace"))
            if code:
                detail = f"{detail} {code}"
            if exc.code in _RETRYABLE_STATUS:
                raise ProviderUnavailable(detail) from exc
            raise Refused(detail) from exc
        except TimeoutError as exc:
            raise DeadlineExceeded(f"no answer within {self._timeout_s}s: {exc}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise DeadlineExceeded(f"no answer within {self._timeout_s}s: {exc.reason}") from exc
            raise ProviderUnavailable(f"connection failed before an answer: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise InvalidOutput(f"answer is not JSON: {exc}; effect uncertain") from exc
        except OSError as exc:
            raise ProviderUnavailable(f"transport failed: {exc}") from exc
