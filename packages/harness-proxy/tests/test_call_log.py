"""Tests for the call log: each call as the harness made it, which closing a trial hands back
beside its records."""

from __future__ import annotations

from typing import Any

from harness_proxy.calllog import CallLog
from harness_proxy.chat import Call, Reply
from harness_proxy.client import Proxy
from proxies import (
    TOOLS_OPENAI,
    BridgeRenderer,
    FakeSampler,
    ask,
    ask_anthropic,
    close,
    ids,
    root,
    server,
)


def user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def assistant(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


async def logged(served: Any, trial: str) -> list[dict[str, Any]]:
    """Close `trial` and return its call log."""
    answered = await close(served, trial)
    assert answered.status_code == 200, answered.text
    return list(answered.json()["call_log"])


async def test_an_entry_holds_what_its_call_sent_past_an_earlier_one_and_the_reply() -> None:
    sampler = FakeSampler(["{look}CALL ls {}", "done"])
    system = {"role": "system", "content": "Be brief."}
    async with server(sampler, renderer=BridgeRenderer()) as served:
        first = await ask(served, "t", messages=[system, user("list")], tools=TOOLS_OPENAI)
        said = first.json()["choices"][0]["message"]
        (called,) = said["tool_calls"]
        result = {"role": "tool", "tool_call_id": called["id"], "content": "a.txt"}
        history = [system, user("list"), said, result]
        assert (await ask(served, "t", messages=history, tools=TOOLS_OPENAI)).status_code == 200
        one, two = await logged(served, "t")
    assert (one["call"], one["conversation"], one["after"], one["kept"]) == (1, 1, None, 0)
    assert one["messages"] == [system, user("list")], "a system prompt is the first message"
    assert one["tools"] == TOOLS_OPENAI
    assert one["reply"]["reasoning"] == "look" and one["finish"] == "tool_calls"
    (call,) = one["reply"]["tool_calls"]
    assert (call["id"], call["function"]) == (called["id"], {"name": "ls", "arguments": "{}"})
    assert (two["call"], two["conversation"], two["after"], two["kept"]) == (2, 1, 1, 2)
    echoed, answered = two["messages"]
    assert echoed["role"] == "assistant" and echoed["tool_calls"] == [call]
    assert answered == {**result, "name": "ls"}
    assert "tools" not in two, "the same tools as the call it follows"
    assert (two["reply"], two["finish"]) == ({"role": "assistant", "content": "done"}, "stop")
    assert two["seconds"] >= 0 and two["at"] >= one["at"]


async def test_sub_agents_and_a_compacted_history_are_conversations_of_their_own() -> None:
    sub = {"role": "system", "content": "You are a sub-agent."}
    sent = [
        [user("task")],
        [sub, user("find x")],
        [user("task"), assistant("ok"), user("more")],
        [sub, user("find x"), assistant("ok"), user("again")],
        [user("summary of the task so far")],
        [user("summary of the task so far"), assistant("ok"), user("go on")],
    ]
    async with server(FakeSampler("ok")) as served:
        for messages in sent:
            assert (await ask(served, "t", messages=messages)).status_code == 200
        entries = await logged(served, "t")
    assert [one["conversation"] for one in entries] == [1, 2, 1, 2, 3, 3]
    assert [(one["after"], one["kept"]) for one in entries] == [
        (None, 0),
        (None, 0),
        (1, 1),
        (2, 2),
        (None, 0),
        (5, 1),
    ]
    assert entries[2]["messages"] == [assistant("ok"), user("more")], "only what is new"


async def test_a_call_turned_away_is_logged_and_sent_again_stays_in_its_conversation() -> None:
    messages = [user("hi"), assistant("ok"), user("and now")]
    async with server(FakeSampler("ok"), max_context=20) as served:
        assert (await ask(served, "t", messages=[user("hi")], max_tokens=2)).status_code == 200
        turned = await ask(served, "t", messages=messages, max_tokens=15)
        assert turned.status_code == 400
        assert (await ask(served, "t", messages=messages, max_tokens=2)).status_code == 200
        first, refused, again = await logged(served, "t")
    assert refused["error"] == "context" and "reply" not in refused
    assert [one["conversation"] for one in (first, refused, again)] == [1, 1, 1]
    assert (again["after"], again["kept"], again["messages"]) == (2, 3, [])
    assert again["reply"]["content"] == "ok"


async def test_a_retry_the_proxy_replays_makes_no_entry() -> None:
    async with server(FakeSampler("ok")) as served:
        await ask(served, "t")
        await ask(served, "t", headers={"x-stainless-retry-count": "1"})
        entries = await logged(served, "t")
    assert [one["call"] for one in entries] == [1]


async def test_an_anthropic_system_prompt_is_the_first_message() -> None:
    async with server(FakeSampler("ok")) as served:
        assert (await ask_anthropic(served, "t", system="Be brief.")).status_code == 200
        (entry,) = await logged(served, "t")
    assert entry["messages"] == [{"role": "system", "content": "Be brief."}, user("go")]


def test_an_image_is_logged_as_a_placeholder_and_tools_only_when_they_change() -> None:
    log = CallLog()
    picture = [{"type": "text", "text": "see"}, {"type": "image", "image": object()}]
    tools = [{"name": "ls", "description": "list", "parameters": {"type": "object"}}]
    log.asked(1, 10.0, Call(messages=[{"role": "user", "content": picture}], tools=tools))
    log.replied(1, Reply("seen", "", [], 1, 1, "stop"))
    shown = [{"role": "user", "content": picture}, assistant("seen"), user("and?")]
    log.asked(2, 11.0, Call(messages=shown, tools=tools))
    log.asked(3, 12.0, Call(messages=[*shown, assistant("x"), user("y")]))
    one, two, three = log.entries
    assert one["messages"][0]["content"] == [{"type": "text", "text": "see"}, {"type": "image"}]
    assert "tools" in one and "tools" not in two
    assert three["tools"] == [], "a call that offers no tools, after one that did"


async def test_the_client_hands_back_the_records_and_the_call_log_of_a_trial() -> None:
    async with server(FakeSampler("ok")) as served:
        proxy = Proxy(origin=root(served), control_token=served.control_token)
        await proxy.open("t")
        await ask(served, "t", messages=[user("one")])
        await ask(served, "t", messages=[user("one"), assistant("ok"), user("two")])
        closed = await proxy.close_with_log("t")
        again = await proxy.close_with_log("t")
    assert [record.prompt_token_ids for record in closed.records] == [ids("one"), ids("oneoktwo")]
    assert [(one["call"], one["conversation"]) for one in closed.call_log] == [(1, 1), (2, 1)]
    assert again == closed, "a close asked again is answered as the first"


def test_a_message_the_harness_rewrote_is_logged_as_rewritten() -> None:
    """The bridge takes a tool call's arguments as the same call however a harness rewrites
    them; the log keeps what the model read."""
    log = CallLog()
    sent = {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": '{"a": 1}'}}
    rewritten = {**sent, "function": {"name": "ls", "arguments": '{"a": 2}'}}
    result = {"role": "tool", "tool_call_id": "c1", "content": "x"}
    log.asked(1, 1.0, Call(messages=[user("go")]))
    log.replied(1, Reply("", "", [], 1, 1, "stop"))
    called = {"role": "assistant", "content": "", "tool_calls": [sent]}
    log.asked(2, 2.0, Call(messages=[user("go"), called, result]))
    log.replied(2, Reply("ok", "", [], 1, 1, "stop"))
    again = [user("go"), {**called, "tool_calls": [rewritten]}, result, assistant("ok"), user("y")]
    log.asked(3, 3.0, Call(messages=again))
    third = log.entries[-1]
    assert (third["after"], third["kept"], third["conversation"]) == (2, 1, 1)
    assert third["messages"][0]["tool_calls"] == [rewritten]
