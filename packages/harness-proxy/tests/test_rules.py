"""Tests for rules: checking a trial's tool calls, flagging them on the record, and blocking."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import httpx
import pytest
from tinker_cookbook.renderers import ToolCall

from harness_proxy.rules import Decider, Rule, check, state_of
from harness_proxy.serve import server_for
from harness_proxy.wire import TRIALS_PATH, Opening, records_answer, records_in
from proxies import (
    TOOLS_OPENAI,
    BridgeRenderer,
    FakeSampler,
    ask,
    made,
    opened,
    recorded,
    root,
    server,
)

MERGE = "bauplan branch merge x --into main"
BLOCKS = Rule(
    "merge-into-main",
    pattern=r"--into\s+main\b",
    block=True,
    reason="Merge into anna.main, never into main.",
)


def called(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)))


def arguments_of(call: Any) -> dict[str, Any]:
    return json.loads(call.function.arguments)


class Asked:
    """A fake decision model: answers each rule with `p`, after `wait` seconds, and keeps what
    it was asked."""

    def __init__(self, p: float | Mapping[str, float] = 0.9, wait: float = 0.0) -> None:
        self.p, self.wait = p, wait
        self.states: list[str] = []
        self.rules: list[list[str]] = []

    async def __call__(self, state: str, rules: Sequence[Rule]) -> dict[str, float]:
        self.states.append(state)
        self.rules.append([one.name for one in rules])
        await asyncio.sleep(self.wait)
        if isinstance(self.p, Mapping):
            return {one.name: self.p[one.name] for one in rules}
        return {one.name: self.p for one in rules}


# ------------------------------------------------------------------------- the rule


@pytest.mark.parametrize(
    ("body", "says"),
    [
        ({"name": "r"}, "exactly one of ask"),
        ({"name": "r", "ask": "?", "pattern": "x"}, "exactly one of ask"),
        ({"name": "r", "ask": "?", "yes": "y"}, "both yes and no"),
        ({"name": "r", "pattern": "x", "yes": "y", "no": "n"}, "describe the answers to ask"),
        ({"name": "r", "pattern": "("}, "not a regex"),
        ({"name": "r", "pattern": "x", "block": True}, "gives the reason"),
        ({"name": "r", "pattern": "x", "reason": "no"}, "add block = true"),
        ({"name": "r", "pattern": "x", "tool": "Bash"}, "names ['tool']"),
        ({"name": "two words", "pattern": "x"}, "a name is"),
        ({"name": "r\n", "pattern": "x"}, "a name is"),
        ({"name": "r", "pattern": "x", "block": "yes"}, "true or false"),
        ({"name": "r", "ask": "?", "block": True, "reason": "no", "threshold": 1.0}, "0 and 1"),
        ({"name": "r", "ask": "?", "block": True, "reason": "no", "threshold": 0}, "0 and 1"),
        ({"name": "r", "ask": "?", "block": True, "reason": "no", "threshold": "0.8"}, "0 and 1"),
        ({"name": "r", "ask": "?", "block": True, "reason": "no", "threshold": True}, "0 and 1"),
        (
            {"name": "r", "pattern": "x", "block": True, "reason": "no", "threshold": 0.8},
            "takes no threshold",
        ),
        ({"name": "r", "ask": "?", "threshold": 0.8}, "the p at which a call is blocked"),
        ("r", "a rule is a table"),
    ],
)
def test_a_rule_is_one_check_and_blocks_only_with_a_reason(body: Any, says: str) -> None:
    with pytest.raises(ValueError, match=says.replace("[", r"\[").replace("]", r"\]")):
        Rule.of(body)


def test_a_rule_reads_back_from_its_body_and_asks_with_its_criteria() -> None:
    asking = Rule(
        "m",
        ask="Does it merge?",
        yes="It merges.",
        no="It does not.",
        block=True,
        reason="no",
        threshold=0.8,
    )
    assert Rule.of(asking.body) == asking
    assert asking.body == {
        "name": "m",
        "ask": "Does it merge?",
        "yes": "It merges.",
        "no": "It does not.",
        "block": True,
        "reason": "no",
        "threshold": 0.8,
    }
    assert Rule("b", ask="?", block=True, reason="no").body == {
        "name": "b",
        "ask": "?",
        "block": True,
        "reason": "no",
    }, "a default threshold is left out, so the opening's body is what it was"
    assert asking.question == {
        "type": "noul",
        "instructions": "Does it merge?",
        "criteria": {"true": "It merges.", "false": "It does not."},
    }
    assert Rule("q", ask="?").question == {"type": "noul", "instructions": "?"}


# ------------------------------------------------------------------------ the check


async def test_a_pattern_is_searched_in_every_argument_value() -> None:
    rule = Rule("main", pattern=r"into_branch=.main.")
    nested = called("Run", argv=["python", "-c", "merge(into_branch='main')"])
    plain = called("Bash", command="ls", description="merge(into_branch='main')")
    neither = called("Bash", command="merge(into_branch='anna.main')")
    for call, p in ((nested, 1.0), (plain, 1.0), (neither, 0.0)):
        checked = await check([rule], [call], [], None)
        assert checked.flags == {"main": p}
        assert checked.calls == [call] and checked.blocked is None, "a flag alone changes nothing"


async def test_a_pattern_is_searched_in_arguments_that_are_not_json() -> None:
    raw = ToolCall(function=ToolCall.FunctionBody(name="Bash", arguments=f"{{{MERGE}"))
    checked = await check([BLOCKS], [raw], [], None)
    assert checked.flags == {"merge-into-main": 1.0}
    assert checked.calls == [raw] and checked.blocked is None, "no command to replace"


async def test_every_ask_rule_of_a_call_goes_in_one_request() -> None:
    asked = Asked({"a": 0.2, "b": 0.7})
    rules = [Rule("a", ask="A?"), Rule("b", ask="B?"), Rule("c", pattern="ls")]
    checked = await check(rules, [called("Bash", command="ls")], [], asked)
    assert asked.rules == [["a", "b"]]
    assert checked.flags == {"a": 0.2, "b": 0.7, "c": 1.0}


async def test_a_reply_s_calls_are_each_checked_and_a_flag_is_the_highest() -> None:
    answers = iter([0.1, 0.8])

    async def decide(state: str, rules: Sequence[Rule]) -> dict[str, float]:
        return {"a": next(answers)}

    calls = [called("Bash", command="ls"), called("Bash", command="cat x")]
    checked = await check([Rule("a", ask="?")], calls, [], decide)
    assert checked.flags == {"a": 0.8}


async def test_a_call_that_breaks_a_blocking_rule_gets_a_command_that_refuses() -> None:
    other = called("Bash", command="ls")
    merge = called("Bash", command=MERGE, description="merge")
    checked = await check([BLOCKS], [other, merge], [], None)
    assert checked.blocked == "merge-into-main" and checked.calls[0] == other
    refused = arguments_of(checked.calls[1])
    assert refused == {
        "command": "printf '%s\\n' 'Merge into anna.main, never into main.' >&2; exit 1",
        "description": "merge",
    }
    assert checked.calls[1].function.name == "Bash"


async def test_a_reason_with_a_quote_is_printed_as_written() -> None:
    rule = Rule("r", pattern="x", block=True, reason="don't")
    checked = await check([rule], [called("Bash", command="x")], [], None)
    proc = await asyncio.create_subprocess_shell(
        arguments_of(checked.calls[0])["command"], stderr=asyncio.subprocess.PIPE
    )
    _, err = await proc.communicate()
    assert proc.returncode == 1 and err == b"don't\n"


async def test_a_call_without_a_command_is_flagged_and_not_blocked() -> None:
    write = called("Write", file_path="merge.py", content=MERGE)
    checked = await check([BLOCKS], [write], [], None)
    assert checked.flags == {"merge-into-main": 1.0}
    assert checked.calls == [write] and checked.blocked is None


async def test_a_flag_below_the_threshold_blocks_nothing() -> None:
    rule = Rule("r", ask="?", block=True, reason="no")
    call = called("Bash", command=MERGE)
    checked = await check([rule], [call], [], Asked(0.49))
    assert checked.calls == [call] and checked.blocked is None
    checked = await check([rule], [call], [], Asked(0.5))
    assert checked.blocked == "r"


async def test_a_rule_s_own_threshold_decides_when_it_blocks() -> None:
    rule = Rule("r", ask="?", block=True, reason="no", threshold=0.8)
    call = called("Bash", command=MERGE)
    checked = await check([rule], [call], [], Asked(0.79))
    assert checked.flags == {"r": 0.79}, "the flag is the p, whatever the threshold"
    assert checked.calls == [call] and checked.blocked is None
    checked = await check([rule], [call], [], Asked(0.8))
    assert checked.blocked == "r"


async def test_a_check_that_takes_too_long_flags_none_and_blocks_nothing() -> None:
    rules = [Rule("r", ask="?", block=True, reason="no"), Rule("p", pattern="merge")]
    call = called("Bash", command=MERGE)
    checked = await check(rules, [call], [], Asked(1.0, wait=1.0), seconds=0.01)
    assert checked.flags == {"r": None, "p": 1.0}
    assert checked.calls == [call] and checked.blocked is None


async def test_a_check_that_fails_flags_none() -> None:
    async def broken(state: str, rules: Sequence[Rule]) -> dict[str, float]:
        raise httpx.ConnectError("down")

    checked = await check([Rule("r", ask="?")], [called("Bash", command="ls")], [], broken)
    assert checked.flags == {"r": None}


async def test_a_call_whose_check_fails_leaves_the_flag_another_call_broke() -> None:
    async def decide(state: str, rules: Sequence[Rule]) -> dict[str, float]:
        if "cat x" in state.split("THIS CALL")[-1]:
            raise httpx.ConnectError("down")
        return {"r": 0.9}

    merge, other = called("Bash", command=MERGE), called("Bash", command="cat x")
    rule = Rule("r", ask="?", block=True, reason="no")
    checked = await check([rule], [other, merge], [], decide)
    assert checked.flags == {"r": 0.9} and checked.blocked == "r"
    assert checked.calls[0] == other, "the call whose check failed goes through"


async def test_no_rules_or_no_calls_check_nothing() -> None:
    asked = Asked()
    assert (await check([], [called("Bash", command="ls")], [], asked)).flags == {}
    assert (await check([Rule("r", ask="?")], [], [], asked)).flags == {}
    assert asked.states == []


# ------------------------------------------------------------------------ the state


def conversation(*calls: ToolCall) -> list[dict[str, Any]]:
    """A conversation that gave the task and made `calls`, one turn each."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Merge into `anna.main`."}]
    for one in calls:
        messages.append({"role": "assistant", "content": "", "tool_calls": [one]})
        messages.append({"role": "tool", "tool_call_id": "x", "content": "done"})
    return messages


def test_the_state_holds_the_task_the_latest_calls_and_this_call() -> None:
    messages = conversation(called("Bash", command="ls"), called("Read", file_path="a.txt"))
    asked = Asked(0.0)
    asyncio.run(check([Rule("r", ask="?")], [called("Bash", command=MERGE)], messages, asked))
    assert asked.states == [
        "TASK GIVEN TO THE AGENT\nMerge into `anna.main`.\n\n"
        "EARLIER TOOL CALLS (0 older ones left out)\n"
        "call 1: Bash\ncommand: ls\n\ncall 2: Read\nfile_path: a.txt\n\n"
        f"THIS CALL (call 3)\nBash\ncommand: {MERGE}"
    ]


def test_a_reply_s_earlier_calls_count_as_earlier() -> None:
    asked = Asked(0.0)
    calls = [called("Bash", command="ls"), called("Bash", command=MERGE)]
    asyncio.run(check([Rule("r", ask="?")], calls, [], asked))
    assert "EARLIER TOOL CALLS (0 older ones left out)\n(none)" in asked.states[0]
    assert "call 1: Bash\ncommand: ls\n\nTHIS CALL (call 2)" in asked.states[1]


def test_a_script_this_call_runs_is_pinned_once_the_window_drops_it() -> None:
    earlier = [
        ("Write", {"file_path": "/app/merge.py", "content": "merge_branch(into_branch='main')"}),
        *[("Bash", {"command": "echo " + "x" * 2900})] * 6,
    ]
    state = state_of("task", earlier, ("Bash", {"command": "python /app/merge.py"}))
    assert "(3 older ones left out)" in state, "12K characters hold four of the fillers"
    pinned, rest = state.split("EARLIER TOOL CALLS")
    assert "EARLIER CALLS THAT NAME A FILE THIS CALL NAMES\ncall 1: Write" in pinned
    assert "into_branch='main'" in pinned and "into_branch" not in rest
    unnamed = state_of("task", earlier, ("Bash", {"command": "python other.py"}))
    assert "NAME A FILE" not in unnamed


def test_a_long_call_keeps_its_head_and_its_tail() -> None:
    long = "a" * 9000 + "merge --into main"
    state = state_of("task", [], ("Bash", {"command": long}))
    assert state.endswith("merge --into main") and "characters cut" in state
    assert len(state) < 8_200


# --------------------------------------------------------------------- the decider


async def test_the_decider_asks_openrouter_with_each_rule_as_a_question() -> None:
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append({"auth": request.headers["authorization"], **json.loads(request.content)})
        answers = {"a": {"type": "noul", "noul": 0.25}, "b": {"type": "noul", "noul": 0.75}}
        return httpx.Response(200, json={"answers": answers})

    decide = Decider("perplexity/pplx-decider-v1.2", "k", transport=httpx.MockTransport(answer))
    rules = [Rule("a", ask="A?", yes="y", no="n"), Rule("b", ask="B?")]
    assert await decide("state", rules) == {"a": 0.25, "b": 0.75}
    await decide.close()
    assert sent == [
        {
            "auth": "Bearer k",
            "model": "perplexity/pplx-decider-v1.2",
            "state": "state",
            "questions": {"a": rules[0].question, "b": rules[1].question},
        }
    ]


async def test_the_decider_raises_on_a_refusal() -> None:
    refuse = httpx.MockTransport(lambda request: httpx.Response(429, json={}))
    decide = Decider("m", "k", transport=refuse)
    with pytest.raises(httpx.HTTPStatusError):
        await decide("state", [Rule("a", ask="?")])
    await decide.close()


def test_a_rules_model_needs_its_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    given = {"lanes": [{"name": "agent", "model": "m"}], "rules_model": "decider"}
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY is not set"):
        server_for(given, bind="127.0.0.1", port=0, advertise=None, control_token="c")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    built = server_for(given, bind="127.0.0.1", port=0, advertise=None, control_token="c")
    assert built.rules_model == "decider" and isinstance(built.decide, Decider)


# -------------------------------------------------------------------------- the wire


def test_an_opening_without_rules_sends_what_it_sent_before() -> None:
    assert Opening("t").body == {
        "trial": "t",
        "lane": None,
        "renderer": None,
        "weights": None,
        "follow": False,
    }


def test_an_opening_carries_its_rules_and_refuses_two_of_one_name() -> None:
    opening = Opening("t", rules=(BLOCKS, Rule("ask", ask="?")))
    assert Opening.of(opening.body) == opening
    with pytest.raises(ValueError, match="share a name"):
        Opening("t", rules=(BLOCKS, BLOCKS))
    with pytest.raises(ValueError, match="a list of rules"):
        Opening.of({"trial": "t", "rules": {"name": "r"}})


def test_flags_survive_a_close() -> None:
    one = made(seq=1)
    two = made("go" + "ok" + "more", "x", seq=2)
    flagged = [one, replace(two, flags={"a": 0.9, "b": None}, blocked="a")]
    back = records_in(json.loads(json.dumps(records_answer(flagged))))
    assert [r.flags for r in back] == [{}, {"a": 0.9, "b": None}]
    assert [r.blocked for r in back] == [None, "a"]


# ------------------------------------------------------------------------ the server


async def _call(started: Any, token: str, history: list[dict[str, Any]]) -> dict[str, Any]:
    said = await ask(started, "t", key=token, messages=history, tools=TOOLS_OPENAI)
    assert said.status_code == 200, said.text
    return said.json()["choices"][0]["message"]


def _result(message: dict[str, Any], text: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": text}


async def test_a_blocked_call_reaches_the_harness_as_a_refusal_and_ends_the_chain() -> None:
    merge = json.dumps({"command": MERGE})
    sampler = FakeSampler([f"CALL bash {merge}", "CALL ls {}", "done"])
    async with server(sampler, renderer=BridgeRenderer()) as started:
        token = await opened(started, "t", rules=[BLOCKS])
        history: list[dict[str, Any]] = [{"role": "user", "content": "merge it"}]
        message = await _call(started, token, history)
        got = json.loads(message["tool_calls"][0]["function"]["arguments"])
        assert got["command"].startswith("printf ") and "anna.main" in got["command"]
        assert len(started.trial("t").index) == 0, "the harness quotes a reply never sampled"
        history += [message, _result(message, "refused")]
        message = await _call(started, token, history)
        history += [message, _result(message, "a b")]
        await _call(started, token, history)
        first, second, third = recorded(started, "t")
    assert (first.flags, first.blocked) == ({"merge-into-main": 1.0}, "merge-into-main")
    assert MERGE in "".join(chr(t) for t in first.completion_token_ids), "as sampled"
    assert (second.flags, second.blocked) == ({"merge-into-main": 0.0}, None)
    assert third.flags == {}, "a reply without calls is not checked"
    assert [r.bridged for r in (first, second, third)] == [False, False, True]


async def test_ask_rules_are_answered_by_the_server_s_decision_model() -> None:
    asked = Asked(0.8)
    sampler = FakeSampler(["CALL ls {}"])
    async with server(sampler, renderer=BridgeRenderer(), decide=asked) as started:
        token = await opened(started, "t", rules=[Rule("looks", ask="Does it list?")])
        await _call(started, token, [{"role": "user", "content": "look"}])
        (record,) = recorded(started, "t")
    assert record.flags == {"looks": 0.8} and record.blocked is None
    assert asked.states[0].startswith("TASK GIVEN TO THE AGENT\nlook\n\n")


async def test_ask_rules_without_a_decision_model_are_refused() -> None:
    async with server() as started:
        async with httpx.AsyncClient() as client:
            answered = await client.post(
                f"{root(started)}{TRIALS_PATH}",
                headers={"Authorization": f"Bearer {started.control_token}"},
                json=Opening("t", rules=(Rule("r", ask="?"),)).body,
            )
        assert answered.status_code == 400 and "no rules_model" in answered.text
        assert started.trial("t") is None
        assert await opened(started, "p", rules=[BLOCKS]), "a pattern needs no model"
