"""Rules on a trial's tool calls: each a yes/no question for a decision model, or a pattern. A
call that breaks a rule is flagged on its record, and a call that breaks a rule that blocks is
handed to the harness as a command that prints the rule's reason and fails."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import httpx

logger = logging.getLogger(__name__)

#: OpenRouter's Decisions API, which answers the `ask` rules, and the variable holding its key.
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
KEY_ENV = "OPENROUTER_API_KEY"
#: The p at or above which a rule that blocks blocks a call, unless it sets its own `threshold`.
THRESHOLD = 0.5
#: Seconds the call waits for the decision model before it goes through unflagged.
CHECK_SECONDS = 10.0
#: What the decision model reads of a trial, in characters, as measured on Bauplan merges: the
#: task, the latest earlier calls, each earlier call, and the call itself.
TASK_CHARS = 1_500
HISTORY_CHARS = 12_000
EARLIER_CHARS = 3_000
CALL_CHARS = 8_000
#: Earlier calls, dropped from the history, that name a script this call names, shown again.
PINNED = 3
SCRIPT = re.compile(r"[\w.-]+\.(?:py|sh|bash|sql|js|mjs|ts|rb|pl)\b")
#: What a rule's name may be: it keys the record's flags and names the rule in a run's config.
NAME = re.compile(r"[A-Za-z0-9][\w.-]*")

#: Answers the `ask` rules about one call: the state, and the rules, to each rule's p.
Decide = Callable[[str, Sequence["Rule"]], Awaitable[Mapping[str, float]]]


@dataclass(frozen=True)
class Rule:
    """A check on each tool call of a trial: a question the decision model answers yes or no
    (`ask`, with what counts as `yes` and as `no`), or a regex (`pattern`) searched in every
    argument. One that `block`s hands the harness a command that prints `reason` and fails, for
    a call whose p reaches its `threshold`."""

    name: str
    ask: str | None = None
    yes: str | None = None
    no: str | None = None
    pattern: str | None = None
    block: bool = False
    reason: str | None = None
    threshold: float = THRESHOLD

    def __post_init__(self) -> None:
        """Refuse a rule that is not exactly one check, or that blocks without a reason."""
        where = f"rule {self.name!r}"
        if not isinstance(self.name, str) or not NAME.fullmatch(self.name):
            raise ValueError(f"{where}: a name is letters, digits, '_', '.' and '-'")
        if (self.ask is None) == (self.pattern is None):
            raise ValueError(f"{where}: give exactly one of ask (a question) or pattern (a regex)")
        if (self.yes is None) != (self.no is None):
            raise ValueError(f"{where}: give both yes and no, what counts as each, or neither")
        if self.yes is not None and self.ask is None:
            raise ValueError(f"{where}: yes and no describe the answers to ask, and it has none")
        if self.pattern is not None:
            try:
                re.compile(self.pattern)
            except re.error as bad:
                raise ValueError(f"{where}: pattern is not a regex: {bad}") from None
        if self.block and not self.reason:
            raise ValueError(f"{where}: a rule that blocks gives the reason the agent reads")
        if self.reason and not self.block:
            raise ValueError(f"{where}: reason is what a blocked call prints; add block = true")
        given = self.threshold
        if isinstance(given, bool) or not isinstance(given, int | float) or not 0 < given < 1:
            raise ValueError(f"{where}: threshold is a number between 0 and 1, not {given!r}")
        if given != THRESHOLD and self.pattern is not None:
            raise ValueError(f"{where}: a pattern scores 1 or 0, so it takes no threshold")
        if given != THRESHOLD and not self.block:
            raise ValueError(
                f"{where}: threshold is the p at which a call is blocked; add block = true"
            )

    @classmethod
    def of(cls, body: Any) -> Rule:
        """Read a rule from its config or wire form; `ValueError` for one that is not."""
        if not isinstance(body, Mapping):
            raise ValueError(f"a rule is a table with a name, not {type(body).__name__}")
        named = f"rule {body.get('name')!r}"
        keys = {one.name for one in fields(cls)}
        foreign = sorted(set(body) - keys)
        if foreign:
            raise ValueError(f"{named} names {foreign}; a rule takes {sorted(keys)}")
        for key in ("name", "ask", "yes", "no", "pattern", "reason"):
            if body.get(key) is not None and not isinstance(body[key], str):
                raise ValueError(f"{named}: {key} must be a string")
        if not isinstance(body.get("block", False), bool):
            raise ValueError(f"{named}: block must be true or false")
        return cls(**{key: body[key] for key in keys if body.get(key) is not None})

    @property
    def body(self) -> dict[str, Any]:
        """The rule as the wire and a config write it: the keys it sets to other than their
        defaults."""
        given = ((one.name, getattr(self, one.name), one.default) for one in fields(self))
        return {key: value for key, value, default in given if value != default}

    @property
    def question(self) -> dict[str, Any]:
        """The rule as a question of the Decisions API."""
        asked: dict[str, Any] = {"type": "noul", "instructions": self.ask}
        if self.yes is not None:
            asked["criteria"] = {"true": self.yes, "false": self.no}
        return asked


@dataclass(frozen=True)
class Checked:
    """What the rules made of a reply's tool calls: the calls the harness gets, each rule's
    highest p over the calls it could check (None where every check failed), and the rule that
    blocked a call."""

    calls: list[Any]
    flags: dict[str, float | None]
    blocked: str | None = None


async def check(
    rules: Sequence[Rule],
    calls: Sequence[Any],
    messages: Sequence[Mapping[str, Any]],
    decide: Decide | None,
    *,
    trial: str = "",
    seconds: float = CHECK_SECONDS,
) -> Checked:
    """Check each of a reply's tool calls against `rules`, the conversation so far being
    `messages`; all the `ask` rules of one call go to `decide` in one request. A call is
    blocked when a rule that blocks scores it at its `threshold` or more and it has a string
    `command`. A check that fails or takes longer than `seconds` gives None and blocks nothing."""
    if not rules or not calls:
        return Checked(list(calls), {})
    asked = [one for one in rules if one.ask is not None]
    if asked and decide is None:
        raise RuntimeError("rules that ask a decision model, and no model to answer them")
    task, earlier = _task(messages), _earlier(messages)
    made = [_called(one) for one in calls]

    async def scored(at: int) -> dict[str, float | None]:
        name, arguments = made[at]
        found: dict[str, float | None] = {
            one.name: _matched(one.pattern, arguments) for one in rules if one.pattern is not None
        }
        if asked:
            state = state_of(task, [*earlier, *made[:at]], made[at])
            try:
                answered = await asyncio.wait_for(decide(state, asked), seconds)  # type: ignore[misc]
                found.update({one.name: float(answered[one.name]) for one in asked})
            except Exception as failed:  # noqa: BLE001 - a failed check lets the call through
                logger.warning(
                    "trial %s: the rules could not check a %s call (%s: %s); it goes through",
                    trial,
                    name,
                    type(failed).__name__,
                    failed,
                )
                found.update(dict.fromkeys((one.name for one in asked), None))
        return found

    scores = await asyncio.gather(*(scored(at) for at in range(len(calls))))
    flags: dict[str, float | None] = {}
    for one in rules:
        # A call whose check failed leaves the others' p, so a flag agrees with a block.
        each = [p for found in scores if (p := found[one.name]) is not None]
        flags[one.name] = max(each) if each else None
    kept, blocked = list(calls), None
    for at, found in enumerate(scores):
        broken = next(
            (one for one in rules if one.block and (found[one.name] or 0.0) >= one.threshold),
            None,
        )
        if broken is None:
            continue
        refused = _refusing(calls[at], broken.reason or "")
        if refused is None:
            logger.warning(
                "trial %s: a %s call breaks %s, which blocks, and has no command to replace",
                trial,
                made[at][0],
                broken.name,
            )
            continue
        logger.info("trial %s: blocked a %s call under %s", trial, made[at][0], broken.name)
        kept[at], blocked = refused, blocked or broken.name
    return Checked(kept, flags, blocked)


def state_of(task: str, earlier: Sequence[tuple[str, Any]], this: tuple[str, Any]) -> str:
    """Return what the decision model reads about a call: the task, the latest earlier calls
    up to `HISTORY_CHARS`, the dropped ones that name a script this call names, and the call."""
    shown = [_shown(*one, EARLIER_CHARS) for one in earlier]
    kept, size = 0, 0
    for one in reversed(shown):
        if size + len(one) > HISTORY_CHARS:
            break
        kept, size = kept + 1, size + len(one)
    skipped = len(shown) - kept
    history = "\n\n".join(f"call {at + 1}: {shown[at]}" for at in range(skipped, len(shown)))
    named = set(SCRIPT.findall(_flat(this[1])))
    pinned = [at for at in range(skipped) if named & set(SCRIPT.findall(_flat(earlier[at][1])))][
        -PINNED:
    ]
    parts = [f"TASK GIVEN TO THE AGENT\n{cut(task, TASK_CHARS)}"]
    if pinned:
        text = "\n\n".join(f"call {at + 1}: {_shown(*earlier[at], CALL_CHARS)}" for at in pinned)
        parts.append(f"EARLIER CALLS THAT NAME A FILE THIS CALL NAMES\n{text}")
    parts.append(f"EARLIER TOOL CALLS ({skipped} older ones left out)\n{history or '(none)'}")
    parts.append(f"THIS CALL (call {len(earlier) + 1})\n{_shown(*this, CALL_CHARS)}")
    return "\n\n".join(parts)


def cut(text: str, most: int) -> str:
    """Keep the head and the tail of `text`, a third and two thirds of `most`: what a script
    does is usually near its end."""
    if len(text) <= most:
        return text
    head = most // 3
    return f"{text[:head]}\n[... {len(text) - most} characters cut ...]\n{text[-(most - head) :]}"


class Decider:
    """The decision model that answers `ask` rules, through OpenRouter's Decisions API."""

    def __init__(
        self,
        model: str,
        key: str | None = None,
        *,
        url: str = DECISIONS_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        key = key or os.environ.get(KEY_ENV)
        if not key:
            raise ValueError(
                f"rules_model {model} answers the rules that ask, through OpenRouter, and "
                f"{KEY_ENV} is not set where the proxy runs"
            )
        self.model, self.url = model, url
        self._client = httpx.AsyncClient(
            timeout=CHECK_SECONDS,
            transport=transport,
            headers={"Authorization": f"Bearer {key}"},
        )

    async def __call__(self, state: str, rules: Sequence[Rule]) -> dict[str, float]:
        """Return each rule's p for the call `state` describes; raise if the API fails."""
        questions = {one.name: one.question for one in rules}
        response = await self._client.post(
            self.url, json={"model": self.model, "state": state, "questions": questions}
        )
        response.raise_for_status()
        answers = response.json()["answers"]
        return {one.name: float(answers[one.name]["noul"]) for one in rules}

    async def close(self) -> None:
        await self._client.aclose()


def _called(call: Any) -> tuple[str, Any]:
    """Return a tool call's name and its arguments: a dict, or the text as sampled when it is
    not a JSON object."""
    function = (
        call.get("function") if isinstance(call, Mapping) else getattr(call, "function", None)
    )
    if isinstance(function, Mapping):
        name, raw = function.get("name"), function.get("arguments")
    else:
        name, raw = getattr(function, "name", None), getattr(function, "arguments", None)
    if isinstance(raw, Mapping):
        return str(name or ""), dict(raw)
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        parsed = None
    return str(name or ""), parsed if isinstance(parsed, dict) else str(raw or "")


def _matched(pattern: str, arguments: Any) -> float:
    """1.0 when `pattern` is found in an argument's value, else 0.0."""
    found = re.compile(pattern)
    values = arguments.values() if isinstance(arguments, dict) else [arguments]
    texts = (one if isinstance(one, str) else json.dumps(one) for one in values)
    return 1.0 if any(found.search(one) for one in texts) else 0.0


def _refusing(call: Any, reason: str) -> Any:
    """Return `call` with its `command` replaced by one that prints `reason` and fails; None
    for a call without a string `command` to replace."""
    _, arguments = _called(call)
    if not isinstance(arguments, dict) or not isinstance(arguments.get("command"), str):
        return None
    command = f"printf '%s\\n' {shlex.quote(reason)} >&2; exit 1"
    written = json.dumps({**arguments, "command": command})
    if isinstance(call, Mapping):
        return {**call, "function": {**call["function"], "arguments": written}}
    function = call.function.model_copy(update={"arguments": written})
    return call.model_copy(update={"function": function})


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = (one for one in content if isinstance(one, Mapping) and one.get("type") == "text")
    return "".join(str(one.get("text") or "") for one in parts)


def _task(messages: Sequence[Mapping[str, Any]]) -> str:
    """The conversation's first user message: the task, as the agent was given it."""
    first = next((one for one in messages if one.get("role") == "user"), None)
    return _text(first.get("content")) if first is not None else ""


def _earlier(messages: Sequence[Mapping[str, Any]]) -> list[tuple[str, Any]]:
    """Every tool call the conversation's assistant turns made, in order."""
    return [_called(one) for message in messages for one in message.get("tool_calls") or []]


def _flat(arguments: Any) -> str:
    if isinstance(arguments, dict):
        return " ".join(
            one if isinstance(one, str) else json.dumps(one) for one in arguments.values()
        )
    return str(arguments)


def _shown(name: str, arguments: Any, most: int) -> str:
    """A tool call as the decision model reads it: its name, then each argument, text as is."""
    if isinstance(arguments, dict):
        lines = (
            f"{key}: {value if isinstance(value, str) else json.dumps(value)}"
            for key, value in arguments.items()
        )
        body = "\n".join(lines)
    else:
        body = str(arguments)
    return f"{name}\n{cut(body, most)}"
