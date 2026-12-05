"""Offline tests for the V12 MartLLM provider: no network, no spend.

Every test drives the real adapter against a loopback fixture, so the request body, the
billing ceiling and the error classification are checked as they are actually sent.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import threading
import time
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import martllm_provider as mm

ROSTER: dict[str, dict[str, Any]] = {
    "test/tiny": {
        "family": "test",
        "context_length": 8000,
        "max_price": {"prompt": 1.0, "completion": 2.0},
    }
}
MESSAGES = [{"role": "user", "content": "Reply with one JSON action."}]
SCHEMA = {"action": str, "path": str}
ACTION_TEXT = '{"action": "read", "path": "a.txt"}'


@contextlib.contextmanager
def fixture(respond, respond_get=None):
    """A loopback HTTP server.

    ``respond(body)`` answers POST with (status, payload, headers, delay). ``respond_get(path)``
    answers GET when supplied, so the price check can be driven against the same board shape the
    provider serves at ``/v1/models``.
    """
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _write(self, status, payload, extra, delay):
            if delay:
                time.sleep(delay)
            data = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                for key, value in extra.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
            except OSError:
                return  # the client gave up first; that is the test

        def do_POST(self) -> None:  # noqa: N802 - http.server names it this way
            length = int(self.headers.get("content-length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            seen.append({"path": self.path, "body": body, "auth": self.headers.get("authorization")})
            self._write(*respond(body))

        def do_GET(self) -> None:  # noqa: N802 - http.server names it this way
            seen.append({"path": self.path, "method": "GET", "auth": self.headers.get("authorization")})
            if respond_get is None:
                self._write(404, {"error": "no board here"}, {}, 0)
                return
            self._write(*respond_get(self.path))

        def log_message(self, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def provider(base_url: str, **kwargs: Any) -> mm.MartLLMProvider:
    return mm.MartLLMProvider(
        model="test/tiny",
        api_key="test-key",
        base_url=base_url,
        roster=ROSTER,
        **kwargs,
    )


def reply(text: str = ACTION_TEXT, *, cost: float | None = 0.000123, model: str = "test/tiny-2026"):
    usage: dict[str, Any] = {"prompt_tokens": 11, "completion_tokens": 7}
    if cost is not None:
        usage["cost_usd"] = cost
    payload = {"model": model, "choices": [{"message": {"content": text}}], "usage": usage}
    return 200, payload, {}, 0


def test_request_body_carries_the_hosts_choices() -> None:
    with fixture(lambda _body: reply()) as (base_url, seen):
        proposal = provider(base_url, max_tokens=64).invoke(MESSAGES, actions_schema=SCHEMA)

    assert len(seen) == 1
    sent = seen[0]["body"]
    assert seen[0]["path"] == "/chat/completions"
    assert seen[0]["auth"] == "Bearer test-key"
    assert sent["model"] == "test/tiny"
    assert sent["max_tokens"] == 64
    assert sent["temperature"] == 0
    assert sent["provider"]["max_price"] == {"prompt": 1.0, "completion": 2.0}
    assert sent["metadata"]["project"] == "architect-v12"
    assert proposal.action == {"action": "read", "path": "a.txt"}
    assert proposal.answered_by == "test/tiny-2026"
    assert proposal.cost_usd == Decimal("0.000123")
    assert proposal.billed_estimate is False
    assert proposal.prompt_tokens == 11 and proposal.completion_tokens == 7
    assert proposal.duration_s >= 0


def test_cost_falls_back_to_the_response_header() -> None:
    with fixture(lambda _body: (200, reply(cost=None)[1], {"X-MartLLM-Cost-USD": "0.000456"}, 0)) as (url, _):
        proposal = provider(url).invoke(MESSAGES)

    assert proposal.cost_usd == Decimal("0.000456")
    assert proposal.billed_estimate is False


def test_unreported_cost_is_flagged_and_charged_at_the_ceiling() -> None:
    with fixture(lambda _body: (200, reply(cost=None)[1], {}, 0)) as (url, _):
        instance = provider(url, max_tokens=8)
        expected = instance.worst_case_usd(MESSAGES[0]["content"])
        proposal = instance.invoke(MESSAGES)

    assert proposal.billed_estimate is True
    assert proposal.cost_usd == expected
    assert instance.spent_usd == expected


def test_budget_is_checked_before_a_request_is_built() -> None:
    with fixture(lambda _body: reply()) as (url, seen):
        instance = provider(url, budget_usd=Decimal("0"))
        with pytest.raises(mm.BudgetExceeded):
            instance.invoke(MESSAGES)

    assert seen == []
    assert instance.spent_usd == 0


def test_unknown_model_never_reaches_the_network() -> None:
    with pytest.raises(mm.UnknownModel):
        mm.MartLLMProvider(model="nobody/else", api_key="k", base_url="http://127.0.0.1:1", roster=ROSTER)


def test_cancel_at_the_boundary_sends_nothing() -> None:
    with fixture(lambda _body: reply()) as (url, seen):
        with pytest.raises(mm.Cancelled):
            provider(url).invoke(MESSAGES, cancel=lambda: True)

    assert seen == []


def test_money_refusal_is_final_and_not_retried() -> None:
    body = {"error": {"code": "insufficient_credit", "message": "no"}}
    with fixture(lambda _b: (402, body, {}, 0)) as (url, seen):
        with pytest.raises(mm.Refused) as caught:
            provider(url).invoke(MESSAGES)

    assert len(seen) == 1
    assert "402" in str(caught.value) and "insufficient_credit" in str(caught.value)
    assert caught.value.uncertain is False


def test_rate_limit_is_unavailable_and_unbilled() -> None:
    body = {"error": {"code": "account_rate_limit"}}
    with fixture(lambda _b: (429, body, {"Retry-After": "5"}, 0)) as (url, seen):
        with pytest.raises(mm.ProviderUnavailable) as caught:
            provider(url).invoke(MESSAGES)

    assert len(seen) == 1
    assert "account_rate_limit" in str(caught.value)
    assert caught.value.uncertain is False


def test_deadline_is_an_uncertain_effect() -> None:
    with fixture(lambda _b: (200, reply()[1], {}, 1.0)) as (url, _):
        with pytest.raises(mm.DeadlineExceeded) as caught:
            provider(url, timeout_s=0.25).invoke(MESSAGES)

    assert caught.value.uncertain is True


def test_schema_failure_is_uncertain_and_still_billed() -> None:
    with fixture(lambda _b: reply("I would rather not")) as (url, _):
        instance = provider(url)
        with pytest.raises(mm.InvalidOutput) as caught:
            instance.invoke(MESSAGES, actions_schema=SCHEMA)

    assert caught.value.uncertain is True
    assert instance.spent_usd == Decimal("0.000123")


def test_wrong_field_type_fails_the_schema() -> None:
    with fixture(lambda _b: reply('{"action": "read", "path": 7}')) as (url, _):
        with pytest.raises(mm.InvalidOutput):
            provider(url).invoke(MESSAGES, actions_schema=SCHEMA)


def test_roster_file_is_the_one_shipped() -> None:
    roster = mm.load_roster(Path(mm.__file__).resolve().parent / "configs" / "martllm-models.json")
    families = {entry["family"] for entry in roster.values()}
    assert families == {"anthropic", "openai", "google", "deepseek", "qwen"}
    for model, entry in roster.items():
        assert entry["max_price"]["prompt"] > 0 and entry["max_price"]["completion"] > 0, model


def test_one_code_fence_is_stripped() -> None:
    fenced = '```json\n{"action": "read", "path": "a.txt"}\n```'
    with fixture(lambda _b: reply(fenced)) as (url, _):
        proposal = provider(url).invoke(MESSAGES, actions_schema=SCHEMA)

    assert proposal.action == {"action": "read", "path": "a.txt"}


def test_prose_around_the_object_still_fails_the_schema() -> None:
    chatty = 'Sure, here you go: {"action": "read", "path": "a.txt"}'
    with fixture(lambda _b: reply(chatty)) as (url, _):
        with pytest.raises(mm.InvalidOutput):
            provider(url).invoke(MESSAGES, actions_schema=SCHEMA)


def _load_smoke():
    """The smoke script as a module, so its main() can be driven against the loopback fixture."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "martllm_smoke.py"
    spec = importlib.util.spec_from_file_location("martllm_smoke_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_smoke_records_spend_that_the_schema_rejected(monkeypatch, tmp_path) -> None:
    """A billed-but-unusable reply is still spend: the record must not claim $0.

    The model id is a real roster entry, so the smoke run reads the shipped roster; the request
    itself goes to the loopback fixture and never leaves the machine.
    """
    monkeypatch.setenv(mm.KEY_ENV, "test-key")
    out = tmp_path / "record.json"
    rejected = reply("I would rather not", cost=0.0005)
    with fixture(lambda _b: rejected) as (url, seen):
        code = _load_smoke().main(
            [
                "--base-url",
                url,
                "--models",
                "deepseek/deepseek-v4.1-flash",
                "--max-tokens",
                "8",
                "--budget-usd",
                "0.25",
                "--out",
                str(out),
            ]
        )

    assert len(seen) == 1
    assert code == 1, "a failed proposal must fail the run"
    record = json.loads(out.read_text(encoding="utf-8"))
    entry = record["models"][0]
    assert entry["status"] == "InvalidOutput"
    assert entry["uncertain"] is True
    assert entry["cost_usd"] == "0.0005"
    assert record["total_cost_usd"] == "0.0005"


def test_budget_is_a_run_bound_not_a_per_model_allowance(monkeypatch, tmp_path) -> None:
    """The second model must be refused before dispatch once the first has spent.

    Every model gets its own provider, so a budget handed over wholesale lets each one
    pre-check against the full amount and the run can spend n x budget before anyone
    notices. Here the first reply costs $0.02 of a $0.03 run budget, leaving $0.01 against
    a second model whose worst case is $0.027 - under the full budget, over the remainder.
    Exactly one request may reach the fixture.
    """
    monkeypatch.setenv(mm.KEY_ENV, "test-key")
    out = tmp_path / "record.json"
    expensive = reply(cost=0.02)
    with fixture(lambda _b: expensive) as (url, seen):
        code = _load_smoke().main(
            [
                "--base-url",
                url,
                "--models",
                "deepseek/deepseek-v4.1-flash",
                "qwen/qwen3.7-flash",
                "--max-tokens",
                "100000",
                "--budget-usd",
                "0.03",
                "--out",
                str(out),
            ]
        )

    assert len(seen) == 1, "the second model must not reach the network"
    assert code == 1
    record = json.loads(out.read_text(encoding="utf-8"))
    first, second = record["models"]
    assert first["status"] == "ok" and first["cost_usd"] == "0.02"
    assert second["status"] == "BudgetExceeded" and second["cost_usd"] == "0"
    assert record["total_cost_usd"] == "0.02"


PRICE_ROSTER: dict[str, dict[str, Any]] = {
    "test/tiny": {"family": "test", "context_length": 8000, "max_price": {"prompt": 1.0, "completion": 2.0}}
}


def board(*entries: dict[str, Any]):
    """A ``/v1/models`` payload, shaped the way check_prices reads it."""
    return 200, {"data": list(entries)}, {}, 0


def board_entry(model: str, input_usd: float, output_usd: float) -> dict[str, Any]:
    return {"id": model, "pricing": {"input_usd": input_usd, "output_usd": output_usd}}


def test_check_prices_passes_a_healthy_board() -> None:
    """Every ceiling above the quoted price is the only happy path."""
    live = board(board_entry("test/tiny", 0.5, 1.0))
    with fixture(lambda _b: reply(), respond_get=lambda _p: live) as (url, seen):
        code = _load_smoke().check_prices(url, "test-key", PRICE_ROSTER)

    assert code == 0
    assert seen[0]["path"] == "/models"
    assert seen[0]["method"] == "GET"
    assert seen[0]["auth"] == "Bearer test-key"


def test_check_prices_flags_a_ceiling_below_the_live_price() -> None:
    """The case that let deepseek through: it must never read as healthy.

    This is the check's whole job, and it does not catch the failure that actually bit - a
    best offer draining between the check and the request - so at least its one real verdict
    must be right.
    """
    live = board(board_entry("test/tiny", 5.0, 9.0))
    with fixture(lambda _b: reply(), respond_get=lambda _p: live) as (url, _):
        assert _load_smoke().check_prices(url, "test-key", PRICE_ROSTER) == 1


def test_check_prices_flags_a_model_missing_from_the_board() -> None:
    live = board(board_entry("someone/else", 0.5, 1.0))
    with fixture(lambda _b: reply(), respond_get=lambda _p: live) as (url, _):
        assert _load_smoke().check_prices(url, "test-key", PRICE_ROSTER) == 1
