"""ATIF trajectories made from a trial's calls, a line each: what its harness gave the model and
what the model answered, step by step.

A trial the run's proxy served has its records written as the run closes it (`write`), in
`agent/records.json`: the model's side of the trial, made from the proxy's call log, with the
system prompt, the tools and the messages each call sent, as the model read them, and each reply
with the tokens the model sampled, their logprobs, the weights that answered it, and what the
trial's rules made of its tool calls. They sit
beside the trajectory Harbor made of the harness's own logs, `agent/trajectory.json`, which they
leave as it is: the harness's account of the trial, which `Trial.steps` and `Trial.transcript`
read, as do fathom and Diver. A harness given as a file keeps no account of its own, and its
runner's record is made into its trajectory the same way (`trajectory`).

Each step's `extra` names the `call` it was, as `requests.jsonl` numbers it, and its
`conversation`, numbered from 1 in the order of their first calls: a harness's sub-agents, the
history it compacts and its side calls are each a conversation of their own. A reply's step
carries the tools its call offered when they are not the trajectory's `tool_definitions`; and,
when the trial has rules, its `flags`, each rule's p over the reply's tool calls, and the rule
that `blocked` one of them."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)

from shipyard.records import Records, cached

if TYPE_CHECKING:
    from harness_proxy.wire import Record
    from shipyard.groups import Trial

#: Where in a trial its records are written, beside Harbor's `trajectory.json`.
AGENT = "agent"
RECORDS = "records.json"
#: Decimal places a logprob is kept to: each token's probability to within 5e-5, in about 5
#: bytes a token where float32's 7 significant digits take 13, as most sampled tokens' logprobs
#: round to 0. An update trains on its records' own, unrounded, which no file keeps.
LOGPROB_DECIMALS = 4
_NUMBER = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
#: An array of numbers alone, as an indented dump spreads it, a number a line. A string's
#: newlines are escaped in JSON, so it never holds one.
_SPREAD = re.compile(rf"\[\n\s*{_NUMBER}(?:,\n\s*{_NUMBER})*\n\s*\]")


def write(
    trial: Trial, call_log: Sequence[Mapping[str, Any]], records: Records, *, model: str | None
) -> Path | None:
    """Write the records of `trial`, which the run's proxy served, with its call log, as an ATIF
    trajectory beside Harbor's; return where. None, and nothing written, for a trial that made
    no call or has no directory. Records that cannot be made raise, with nothing written."""
    if not call_log or not trial.dir.is_dir():
        return None
    name, _, version = trial.harness.name.partition("@")
    made = trajectory(
        call_log,
        session=trial.name,
        agent=Path(name).name if name.endswith(".py") else name,
        version=version,
        model=model,
        records=records,
        extra={"source": "harness-proxy"},
    )
    text = dumped(made)
    folder = trial.dir / AGENT
    folder.mkdir(exist_ok=True)
    path = folder / RECORDS
    path.write_text(text, encoding="utf-8")
    return path


def dumped(made: Trajectory) -> str:
    """Return a trajectory as indented JSON, each array of numbers, a reply's tokens and their
    logprobs, on one line."""
    spread = json.dumps(made.to_json_dict(), indent=2)
    return _SPREAD.sub(lambda found: f"[{','.join(re.findall(_NUMBER, found[0]))}]", spread)


def trajectory(
    lines: Sequence[Mapping[str, Any]],
    *,
    session: str | None,
    agent: str,
    version: str,
    model: str | None,
    records: Records | None = None,
    extra: dict[str, Any] | None = None,
) -> Trajectory:
    """Return the trajectory of a trial from its calls, a line each: the proxy's call log, or a
    file harness's runner's record, whose last line says how the harness ended. A line holds the
    messages its call sent past the longest run from the start that an earlier call sent. A step
    for each system or user message a line holds, so that history sent again is a step once and
    a message given again, as a terminal's unchanged screen, is one each time; a step for each
    reply, with what its tool calls gave back as the next call sent it; and a step for each call
    that got no reply and for a harness that did not return. `records`, the proxy's, give a
    reply its tokens, their logprobs and the weights that answered it."""
    steps: list[Step] = []
    waiting: dict[str, Step] = {}  # the step whose call awaits its result, by the call's id
    defined: list[dict[str, Any]] | None = None
    answered: dict[int, Record] = {}
    if records is not None and records.recorded:
        answered = {one.seq: one for one in records}

    def add(source: str, at: float, line: Mapping[str, Any], **fields: Any) -> Step:
        named = {key: line[key] for key in ("call", "conversation") if line.get(key) is not None}
        named.update(fields.pop("extra", None) or {})
        step = Step(
            step_id=len(steps) + 1,
            timestamp=_stamp(at),
            source=source,
            extra=named or None,
            **fields,
        )
        steps.append(step)
        return step

    at = 0.0
    for line in lines:
        at = float(line.get("at") or at)
        offered, changed = line.get("tools"), None
        if offered and defined is None:
            defined = list(offered)
        elif offered is not None and defined is not None and offered != defined:
            changed = list(offered)
        for message in line.get("messages") or []:
            role, content = message.get("role"), _text(message.get("content"))
            if role == "tool":
                step = waiting.pop(str(message.get("tool_call_id")), None)
                if step is not None:
                    result = ObservationResult(
                        source_call_id=str(message.get("tool_call_id")), content=content
                    )
                    held = step.observation.results if step.observation else []
                    step.observation = Observation(results=[*held, result])
            elif role in ("system", "user"):
                add(role, at, line, message=content)
        at += float(line.get("seconds") or 0.0)
        reply = line.get("reply")
        if reply is not None:
            calls = [_call(one) for one in reply.get("tool_calls") or []]
            record = answered.get(int(line["call"])) if line.get("call") is not None else None
            noted: dict[str, Any] = {"finish": line.get("finish")}
            if record is not None and record.weights:
                noted["weights"] = record.weights
            if record is not None and record.flags:
                noted["flags"] = record.flags
            if record is not None and record.blocked:
                noted["blocked"] = record.blocked
            if changed is not None:
                noted["tools"] = changed
            step = add(
                "agent",
                at,
                line,
                model_name=model,
                message=_text(reply.get("content")),
                reasoning_content=reply.get("reasoning") or None,
                tool_calls=calls or None,
                metrics=_metrics(record, line.get("usage") or {}),
                llm_call_count=1,
                extra=noted,
            )
            waiting.update({call.tool_call_id: step for call in calls})
        elif "end" not in line:
            add("system", at, line, message=f"[the call was not answered] {line.get('error')}")
        elif line["end"] != "returned":
            ended = f"[the harness: {line['end']}] {line.get('error') or ''}"
            add("system", at, line, message=ended)
    replies = [step for step in steps if step.source == "agent"]
    cache = [one.metrics.cached_tokens for one in replies if one.metrics.cached_tokens is not None]
    return Trajectory(
        schema_version="ATIF-v1.7",
        session_id=session,
        agent=Agent(
            name=agent,
            version=version,
            model_name=model,
            tool_definitions=defined,
            extra=extra,
        ),
        steps=steps,
        final_metrics=FinalMetrics(
            total_prompt_tokens=sum(one.metrics.prompt_tokens or 0 for one in replies),
            total_completion_tokens=sum(one.metrics.completion_tokens or 0 for one in replies),
            total_cached_tokens=sum(cache) if cache else None,
            total_steps=len(steps),
        ),
    )


def _metrics(record: Record | None, usage: Mapping[str, Any]) -> Metrics:
    """Return a reply's counts: from its record, with the tokens it sampled and their logprobs
    when the sampler gave one for each; or from the usage its line gives."""
    if record is None:
        return Metrics(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
    sampled = list(record.completion_token_ids)
    logprobs = record.inference_logprobs
    return Metrics(
        prompt_tokens=len(record.prompt_token_ids),
        completion_tokens=len(sampled),
        cached_tokens=cached(record),
        completion_token_ids=sampled,
        logprobs=[round(one, LOGPROB_DECIMALS) or 0.0 for one in logprobs]
        if logprobs and len(logprobs) == len(sampled)
        else None,
    )


def _call(raw: Mapping[str, Any]) -> ToolCall:
    function = raw.get("function") or {}
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except ValueError:
        arguments = None
    if not isinstance(arguments, dict):
        arguments = {"raw": function.get("arguments")}
    return ToolCall(
        tool_call_id=str(raw.get("id")),
        function_name=str(function.get("name")),
        arguments=arguments,
    )


def _text(content: Any) -> str:
    """Return a message's content as text: a string as it is, a list as its text parts."""
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


def _stamp(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).isoformat()
