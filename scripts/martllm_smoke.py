#!/usr/bin/env python3
"""Live smoke for the V12 MartLLM provider: one real proposal per roster model.

This is the evidence command for the "Live model reliability" gate in A-V12.md. It makes a
real request per model (a few tokens each), validates the proposal against a schema, and
writes a JSON record with the price the provider actually charged.

    python3 scripts/martllm_smoke.py                  # every model on the roster
    python3 scripts/martllm_smoke.py --models deepseek/deepseek-v4.1-flash
    python3 scripts/martllm_smoke.py --check-prices    # roster ceiling vs live /v1/models, no spend

Each live run overwrites ``evidence/martllm-live-smoke.json`` by default. To accumulate an
audit trail instead, stamp the file name::

    python3 scripts/martllm_smoke.py --out "evidence/martllm-live-smoke-$(date -u +%Y%m%dT%H%M%SZ).json"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import urllib.request
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import martllm_provider as mm

PROMPT = "Emit exactly this JSON: {\"action\": \"read\"}"
CONTRACT = (
    "You are a coding agent. Reply with exactly one JSON object and no other text: "
    "no prose, no code fence, no explanation."
)
MESSAGES = [
    {"role": "system", "content": CONTRACT},
    {"role": "user", "content": PROMPT},
]
SCHEMA = {"action": str}


def check_prices(base_url: str, key: str, roster: dict[str, dict]) -> int:
    request = urllib.request.Request(
        f"{base_url}/models", headers={"Authorization": f"Bearer {key}"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        live = {entry["id"]: entry for entry in json.loads(response.read())["data"]}
    bad = 0
    for model, spec in roster.items():
        entry = live.get(model)
        if entry is None:
            print(f"{model:38s} MISSING from /v1/models")
            bad += 1
            continue
        price = entry.get("pricing") or {}
        ceiling = spec["max_price"]
        below = (
            float(ceiling["prompt"]) < float(price.get("input_usd") or 0)
            or float(ceiling["completion"]) < float(price.get("output_usd") or 0)
        )
        bad += int(below)
        print(
            f"{model:38s} price in/out ${price.get('input_usd')}/${price.get('output_usd')} "
            f"ceiling {ceiling['prompt']}/{ceiling['completion']}"
            + ("  <-- CEILING BELOW PRICE" if below else "")
        )
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=None, help="model ids; default: the whole roster")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--budget-usd", default="0.25")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--base-url", default=mm.DEFAULT_BASE_URL)
    parser.add_argument("--out", default="evidence/martllm-live-smoke.json")
    parser.add_argument("--check-prices", action="store_true", help="compare roster ceilings to live prices; no spend")
    args = parser.parse_args(argv)

    roster = mm.load_roster()
    key = mm.read_key()
    if not key:
        print(f"no key: set ${mm.KEY_ENV} or write {mm.KEY_FILE}", file=sys.stderr)
        return 2
    if args.check_prices:
        return check_prices(args.base_url, key, roster)

    models = args.models or list(roster)
    budget = Decimal(args.budget_usd)
    results: list[dict] = []
    total = Decimal("0")
    failures = 0
    for model in models:
        instance = None
        try:
            # The remainder, not the whole budget: each model gets its own provider, so
            # passing `budget` here let every model pre-check against the full amount and
            # made the real bound n_models x budget, with the run-level check firing only
            # after the money was gone. Pass what is left, and BudgetExceeded refuses a
            # request before it is sent instead of reporting the overshoot afterwards.
            instance = mm.MartLLMProvider(
                model=model,
                api_key=key,
                base_url=args.base_url,
                roster=roster,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                budget_usd=budget - total,
            )
            proposal = instance.invoke(MESSAGES, actions_schema=SCHEMA)
            total += proposal.cost_usd
            results.append(
                {
                    "model": model,
                    "status": "ok",
                    "answered_by": proposal.answered_by,
                    "action": dict(proposal.action or {}),
                    "prompt_tokens": proposal.prompt_tokens,
                    "completion_tokens": proposal.completion_tokens,
                    "cost_usd": str(proposal.cost_usd),
                    "billed_estimate": proposal.billed_estimate,
                    "duration_s": round(proposal.duration_s, 3),
                }
            )
            print(
                f"ok    {model:38s} answered={proposal.answered_by:38s} "
                f"tok={proposal.prompt_tokens}/{proposal.completion_tokens} "
                f"cost=${proposal.cost_usd} {proposal.duration_s:.2f}s"
            )
        except mm.MartLLMError as exc:
            failures += 1
            # A rejected proposal can still have been billed: InvalidOutput and the post-charge
            # BudgetExceeded both add to the adapter's spend before raising. Not counting it
            # would understate the run in exactly the uncertain-effect case this record exists
            # to prove. A model that never got as far as an instance spent nothing.
            billed = instance.spent_usd if instance is not None else Decimal("0")
            total += billed
            results.append(
                {
                    "model": model,
                    "status": type(exc).__name__,
                    "error": str(exc),
                    "uncertain": exc.uncertain,
                    "cost_usd": str(billed),
                }
            )
            print(f"FAIL  {model:38s} {type(exc).__name__}: {exc}")

    record = {
        "schema": "architect.v12.martllm_smoke/v1",
        "ran_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "base_url": args.base_url,
        "python": platform.python_version(),
        "max_tokens": args.max_tokens,
        "budget_usd": str(budget),
        "total_cost_usd": str(total),
        "models": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\ntotal ${total} of ${budget} budget; {len(results) - failures}/{len(results)} ok; wrote {out}")
    if total > budget:
        print("budget exceeded: fail the run", file=sys.stderr)
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
