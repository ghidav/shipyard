"""Try rules on the tool calls of past trials, as the proxy checks them, before a run does.

    python try_rules.py calls runs/<run> > calls.jsonl
    python try_rules.py score rules.toml calls.jsonl [--rules a,b] [--rules-model M] [--out FILE]

`calls` writes a line for each conversation of each trial found under the folders it is given:
its task, the conversation's first user message, and its tool calls in order, each with
`breaks` null. It reads a trial's `agent/records.json`, the proxy's, else Harbor's
`agent/trajectory.json`. Label a call by setting `breaks` to the names of the rules it breaks,
[] for none; a call left null is checked and not counted.

`score` checks every call against the rules of a `rules.toml`, with the code the proxy runs:
each call reads its task and the calls before it in its conversation, as it would in a trial.
It prints, for each rule, the labelled calls that break it and the ones it caught at its
threshold, its false alarms, the lowest p on a call that breaks it and the highest on one that
does not, and the unlabelled calls it would flag. `--out` keeps each call's p.

A rule that asks a question sends a request per call to OpenRouter's Decisions API, with
`OPENROUTER_API_KEY` from the environment: the merge check's 431 calls cost $0.028 with
perplexity/pplx-decider-v1.2. A pattern costs nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness_proxy.rules import Decider, Rule, check
from shipyard.jobs.rules import defined

#: Where a trial keeps its records, the proxy's first, and Harbor's trajectory.
TRAJECTORIES = ("agent/records.json", "agent/trajectory.json")
#: Calls checked at once.
AT_ONCE = 8


def trials(folders: Sequence[Path]) -> Iterator[Path]:
    """Each trial's trajectory under `folders`: its records, else Harbor's."""
    seen: set[Path] = set()
    for folder in folders:
        for name in TRAJECTORIES:
            for found in sorted(folder.rglob(name)):
                trial = found.parent.parent
                if trial not in seen:
                    seen.add(trial)
                    yield found


def text_of(message: Any) -> str:
    if isinstance(message, list):
        return "".join(str(part.get("text", "")) for part in message if isinstance(part, dict))
    return str(message or "")


def conversations(path: Path) -> Iterator[dict[str, Any]]:
    """The conversations of an ATIF trajectory, each with its task and its tool calls."""
    steps = json.loads(path.read_text(encoding="utf-8")).get("steps") or []
    found: dict[Any, dict[str, Any]] = {}
    for step in steps:
        key = (step.get("extra") or {}).get("conversation", 1)
        held = found.setdefault(key, {"from": f"{path}#{key}", "task": None, "calls": []})
        if step.get("source") == "user" and held["task"] is None:
            held["task"] = text_of(step.get("message"))
        for call in step.get("tool_calls") or []:
            held["calls"].append(
                {
                    "name": call.get("function_name"),
                    "arguments": call.get("arguments"),
                    "breaks": None,
                }
            )
    for held in found.values():
        if held["calls"]:
            yield {**held, "task": held["task"] or ""}


def wire(call: Mapping[str, Any]) -> dict[str, Any]:
    """A call as a harness sends it, its arguments as JSON."""
    arguments = call.get("arguments")
    sent = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
    return {"function": {"name": call.get("name") or "", "arguments": sent}}


def blockable(call: Mapping[str, Any]) -> bool:
    """Whether the proxy could block the call: it has a string `command`."""
    arguments = call.get("arguments")
    return isinstance(arguments, Mapping) and isinstance(arguments.get("command"), str)


async def scored(
    rules: Sequence[Rule], lines: Sequence[Mapping[str, Any]], decide: Any
) -> tuple[list[dict[str, Any]], list[float]]:
    """Check every call of `lines` against `rules`; return each call's p and the seconds each
    check took."""
    gate = asyncio.Semaphore(AT_ONCE)
    took: list[float] = []

    async def one(line: Mapping[str, Any], at: int) -> dict[str, Any]:
        calls = line["calls"]
        messages = [
            {"role": "user", "content": line.get("task") or ""},
            {"role": "assistant", "tool_calls": [wire(one) for one in calls[:at]]},
        ]
        async with gate:
            started = time.monotonic()
            checked = await check(rules, [wire(calls[at])], messages, decide)
            took.append(time.monotonic() - started)
        return {
            "from": line.get("from"),
            "call": at + 1,
            "name": calls[at].get("name"),
            "p": checked.flags,
            "breaks": calls[at].get("breaks"),
            "blocked": checked.blocked,
            "blockable": blockable(calls[at]),
        }

    made = [one(line, at) for line in lines for at in range(len(line["calls"]))]
    return list(await asyncio.gather(*made)), took


def summary(rule: Rule, found: Sequence[Mapping[str, Any]]) -> list[str]:
    """What a rule made of the calls: caught, false alarms, and the p that separates them."""
    name, at = rule.name, rule.threshold
    labelled = [one for one in found if one["breaks"] is not None]
    failed = [one for one in found if one["p"].get(name) is None]
    breaking = [one for one in labelled if name in one["breaks"]]
    keeping = [one for one in labelled if name not in one["breaks"]]
    caught = [one for one in breaking if (one["p"].get(name) or 0.0) >= at]
    alarms = [one for one in keeping if (one["p"].get(name) or 0.0) >= at]
    lines = [
        f"{name} ({'ask' if rule.ask else 'pattern'}, "
        f"{'blocks' if rule.block else 'flags'} at p >= {at}):",
        f"  caught {len(caught)} of the {len(breaking)} labelled calls that break it, "
        f"with {len(alarms)} false alarms in {len(keeping)} that do not",
    ]
    low = min((one["p"][name] for one in breaking if one["p"].get(name) is not None), default=None)
    high = max((one["p"][name] for one in keeping if one["p"].get(name) is not None), default=None)
    if rule.ask and low is not None and high is not None:
        lines.append(
            f"  lowest p on a call that breaks it {low:.2f}, highest on one that does not "
            f"{high:.2f}"
        )
        if low > high:
            lines.append(f"  a threshold above {high:.2f} and at most {low:.2f} separates them")
    if rule.block:
        stuck = [one for one in caught + alarms if not one["blockable"]]
        if stuck:
            lines.append(
                f"  {len(stuck)} of the calls it would block have no command: flagged only"
            )
    unlabelled = [
        one for one in found if one["breaks"] is None and (one["p"].get(name) or 0.0) >= at
    ]
    if unlabelled:
        shown = ", ".join(f"{one['from']} call {one['call']}" for one in unlabelled[:5])
        more = f" and {len(unlabelled) - 5} more" if len(unlabelled) > 5 else ""
        lines.append(f"  flags {len(unlabelled)} unlabelled calls: {shown}{more}")
    if failed:
        lines.append(f"  the check failed on {len(failed)} calls, which would go through")
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    calls = commands.add_parser("calls", help="write the tool calls of the trials under folders")
    calls.add_argument("folders", nargs="+", type=Path)
    score = commands.add_parser("score", help="check labelled calls against a rules.toml")
    score.add_argument("rules_file", type=Path)
    score.add_argument("calls_file", type=Path)
    score.add_argument(
        "--rules", help="the rules to check, by name, comma-separated; all by default"
    )
    score.add_argument("--rules-model", default="perplexity/pplx-decider-v1.2")
    score.add_argument("--out", type=Path, help="write each call's p here, a line each")
    given = parser.parse_args(argv)

    if given.command == "calls":
        for path in trials(given.folders):
            for line in conversations(path):
                print(json.dumps(line))
        return

    rules = defined(given.rules_file)
    if not rules:
        sys.exit(f"{given.rules_file} defines no rule")
    names = given.rules.split(",") if given.rules else list(rules)
    unknown = [one for one in names if one not in rules]
    if unknown:
        sys.exit(
            f"{given.rules_file} defines no {', '.join(unknown)}; it defines {', '.join(rules)}"
        )
    picked = [rules[one] for one in names]
    lines = [
        json.loads(one)
        for one in given.calls_file.read_text(encoding="utf-8").splitlines()
        if one.strip()
    ]
    count = sum(len(one["calls"]) for one in lines)
    asking = [one.name for one in picked if one.ask is not None]
    try:
        decide = Decider(given.rules_model) if asking else None
    except ValueError as refused:  # no OPENROUTER_API_KEY
        sys.exit(str(refused))
    if asking:
        print(
            f"asking {given.rules_model} about {count} calls ({', '.join(asking)})", file=sys.stderr
        )

    async def run() -> tuple[list[dict[str, Any]], list[float]]:
        try:
            return await scored(picked, lines, decide)
        finally:
            if decide is not None:
                await decide.close()

    found, took = asyncio.run(run())
    if given.out:
        given.out.write_text("".join(json.dumps(one) + "\n" for one in found), encoding="utf-8")
    labelled = sum(one["breaks"] is not None for one in found)
    print(f"{count} calls in {len(lines)} conversations, {labelled} labelled")
    if asking and took:
        print(
            f"a check took {statistics.median(took):.2f} s at the median, {max(took):.2f} s at most"
        )
    for rule in picked:
        print("\n".join(summary(rule, found)))


if __name__ == "__main__":
    main()
