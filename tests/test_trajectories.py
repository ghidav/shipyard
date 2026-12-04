"""Tests for a trial's records, made from the proxy's call log into ATIF beside Harbor's
trajectory."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from harness_proxy.calllog import CallLog
from harness_proxy.chat import Call, Reply
from shipyard.groups import Trial
from shipyard.jobs.harnesses import Harness
from shipyard.records import Records
from shipyard.trajectories import dumped, write
from shipyard.trajectories import trajectory as made_from
from tests.fakes import FakeProxy, made
from tests.test_endpoints import agent, served

TOOLS = [{"type": "function", "function": {"name": "ls", "description": "", "parameters": {}}}]
CALL = {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
SYSTEM = {"role": "system", "content": "You are in a shell."}
SUB = {"role": "system", "content": "You are a sub-agent."}
USER = {"role": "user", "content": "Fix the bug."}
#: A terminal's screen, unchanged by a command.
SCREEN = "$ (no output)"
#: Two conversations, the agent's and a sub-agent's between its calls, and a call turned away.
LOG: list[dict[str, Any]] = [
    {
        "call": 1,
        "at": 100.0,
        "conversation": 1,
        "after": None,
        "kept": 0,
        "messages": [SYSTEM, USER],
        "tools": TOOLS,
        "reply": {"role": "assistant", "content": "", "reasoning": "Look.", "tool_calls": [CALL]},
        "finish": "tool_calls",
        "seconds": 2.0,
    },
    {
        "call": 2,
        "at": 101.0,
        "conversation": 2,
        "after": None,
        "kept": 0,
        "messages": [SUB, {"role": "user", "content": "Find x."}],
        "tools": [],
        "reply": {"role": "assistant", "content": "x is in a.txt"},
        "finish": "stop",
        "seconds": 1.0,
    },
    {
        "call": 3,
        "at": 103.0,
        "conversation": 1,
        "after": 1,
        "kept": 2,
        "messages": [
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt", "name": "ls"},
        ],
        "reply": {"role": "assistant", "content": "Done."},
        "finish": "stop",
        "seconds": 1.0,
    },
    {
        "call": 4,
        "at": 105.0,
        "conversation": 1,
        "after": 3,
        "kept": 4,
        "messages": [{"role": "assistant", "content": "Done."}, USER],
        "error": "budget",
    },
]


def records() -> Records:
    """The proxy's records of `LOG`'s calls: the tokens, logprobs and weights of each."""
    first = made("You are in a shell.Fix the bug.", "CALL ls", seq=1, weights="w/1", cached=4)
    first = replace(first, inference_logprobs=(-0.123456789,) * 6 + (-0.00001,))
    return Records(
        [
            first,
            made("Find x.", "x is in a.txt", seq=2, weights="w/1"),
            made("Fix the bug.CALL lsa.txt", "Done.", seq=3, weights="w/2"),
            made("again", seq=4, error="budget"),
        ]
    )


def test_each_reply_is_a_step_with_the_tokens_logprobs_and_weights_of_its_call() -> None:
    found = made_from(LOG, session="s", agent="pi", version="0.85.1", model="m", records=records())
    assert [(step.source, (step.extra or {}).get("conversation")) for step in found.steps] == [
        ("system", 1),
        ("user", 1),
        ("agent", 1),
        ("system", 2),
        ("user", 2),
        ("agent", 2),
        ("agent", 1),
        ("user", 1),
        ("system", 1),
    ], "a step per message a call sent past an earlier one: the user's again in call 4"
    system, _, called, _, _, sub, done, again, turned = found.steps
    assert again.message == "Fix the bug." and again.extra == {"call": 4, "conversation": 1}
    assert system.message == "You are in a shell." and called.reasoning_content == "Look."
    assert called.extra == {"call": 1, "conversation": 1, "finish": "tool_calls", "weights": "w/1"}
    metrics = called.metrics
    assert metrics.completion_token_ids == [ord(one) for one in "CALL ls"]
    assert metrics.logprobs == [-0.1235] * 6 + [0.0], "to 4 decimals, a sure token's 0 unsigned"
    assert str(metrics.logprobs[-1]) == "0.0"
    assert (metrics.prompt_tokens, metrics.completion_tokens, metrics.cached_tokens) == (31, 7, 4)
    (result,) = called.observation.results
    assert (result.source_call_id, result.content) == ("c1", "a.txt")
    assert sub.extra["tools"] == [] and "tools" not in done.extra, "only where they change"
    assert done.extra["weights"] == "w/2" and done.metrics.logprobs == [-0.5] * 5
    assert turned.message == "[the call was not answered] budget"
    assert turned.extra == {"call": 4, "conversation": 1}
    assert found.agent.tool_definitions == TOOLS
    totals = found.final_metrics
    assert (totals.total_completion_tokens, totals.total_cached_tokens) == (7 + 13 + 5, 4)


def test_a_reply_s_step_carries_what_the_rules_made_of_its_calls() -> None:
    given = records()
    checked = [
        replace(
            one, flags={"merge-into-main": 0.93, "reads-tests": None}, blocked="merge-into-main"
        )
        if one.seq == 1
        else replace(one, flags={"merge-into-main": 0.0})
        if one.seq == 3
        else one
        for one in given
    ]
    found = made_from(
        LOG, session="s", agent="pi", version="0.85.1", model="m", records=Records(checked)
    )
    called, sub, done = [step for step in found.steps if step.source == "agent"]
    assert called.extra["flags"] == {"merge-into-main": 0.93, "reads-tests": None}
    assert called.extra["blocked"] == "merge-into-main"
    assert done.extra["flags"] == {"merge-into-main": 0.0} and "blocked" not in done.extra
    assert "flags" not in sub.extra, "a reply no rule checked carries none"


def test_a_message_sent_again_is_a_step_each_time_and_history_sent_again_is_not() -> None:
    """A terminal harness gives back its output as a user message, the same text whenever the
    screen did not change; each is one the model read. A sub-agent's call between leaves the
    agent's history, which its next call sends again, a step once."""
    log = CallLog()
    sent: list[Any] = [SYSTEM, {"role": "user", "content": "Run ls."}]
    for seq, said in [(1, "ls"), (3, "ls"), (4, "Done.")]:
        log.asked(seq, 100.0 + seq, Call(messages=list(sent)))
        log.replied(seq, Reply(said, "", [], 1, 1, "stop"))
        sent += [{"role": "assistant", "content": said}, {"role": "user", "content": SCREEN}]
        if seq == 1:
            log.asked(2, 102.0, Call(messages=[SUB, {"role": "user", "content": "Find x."}]))
            log.replied(2, Reply("x is in a.txt", "", [], 1, 1, "stop"))
    found = made_from(log.entries, session="s", agent="pi", version="", model="m")
    assert [(step.source, step.message) for step in found.steps] == [
        ("system", "You are in a shell."),
        ("user", "Run ls."),
        ("agent", "ls"),
        ("system", "You are a sub-agent."),
        ("user", "Find x."),
        ("agent", "x is in a.txt"),
        ("user", SCREEN),
        ("agent", "ls"),
        ("user", SCREEN),
        ("agent", "Done."),
    ]


def test_a_reply_with_no_logprob_for_each_token_keeps_its_tokens_and_none() -> None:
    short = Records([replace(made("go", "ok", seq=1), inference_logprobs=(-0.5,))])
    line = {**LOG[0], "conversation": 1}
    found = made_from([line], session="s", agent="pi", version="", model="m", records=short)
    reply = found.steps[-1]
    assert reply.metrics.completion_token_ids == [ord("o"), ord("k")]
    assert reply.metrics.logprobs is None


def trial(tmp_path: Path, task: str = "alpha", harness: str = "pi@0.85.1") -> Trial:
    folder = tmp_path / "jobs" / "j" / f"{task}__0000000"
    (folder / "agent").mkdir(parents=True)
    return Trial("j", Path(task), Harness(name=harness), folder)


def harbors(at: Trial) -> dict[str, Any]:
    """Write Harbor's trajectory of the trial, as its harness left it, and return it."""
    kept = {"schema_version": "ATIF-v1.6", "agent": {"name": "pi"}, "steps": [{"step_id": 1}]}
    (at.dir / "agent" / "trajectory.json").write_text(json.dumps(kept), encoding="utf-8")
    return kept


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_proxys_records_are_written_beside_harbors_trajectory(tmp_path: Path) -> None:
    ran = trial(tmp_path)
    kept = harbors(ran)
    path = write(ran, LOG, records(), model="m")
    assert path == ran.dir / "agent" / "records.json"
    ours = read(path)
    assert ours["agent"]["name"] == "pi" and ours["agent"]["version"] == "0.85.1"
    assert ours["agent"]["extra"] == {"source": "harness-proxy"}
    assert read(ran.dir / "agent" / "trajectory.json") == kept, "Harbor's as it was"
    assert ran.steps == kept["steps"], "the harness's account is what a trial reads"
    write(ran, LOG[:1], records(), model="m")
    assert len(read(path)["steps"]) == 3, "written again, over its own"


def test_records_that_cannot_be_made_write_nothing(tmp_path: Path) -> None:
    ran = trial(tmp_path)
    kept = harbors(ran)
    with pytest.raises(ValueError):
        write(ran, [{**LOG[0], "call": "first"}], records(), model="m")
    assert [one.name for one in (ran.dir / "agent").iterdir()] == ["trajectory.json"]
    assert read(ran.dir / "agent" / "trajectory.json") == kept


def test_a_replys_tokens_and_logprobs_are_written_a_line_each_and_read_back_whole(
    tmp_path: Path,
) -> None:
    ran = trial(tmp_path)
    log = [{**LOG[0], "reply": {"role": "assistant", "content": "[1,\n2] stays as written"}}]
    found = made_from(log, session="s", agent="pi", version="", model="m", records=records())
    text = dumped(found)
    assert '"logprobs": [-0.1235,-0.1235,' in text
    assert json.loads(text) == found.to_json_dict(), "and the message's text untouched"
    assert not [line for line in text.splitlines() if re.fullmatch(r"\s*-?[\d.]+,?", line)]
    assert write(ran, log, records(), model="m") is not None


def test_no_call_log_writes_no_records(tmp_path: Path) -> None:
    ran = trial(tmp_path)
    harbors(ran)
    assert write(ran, [], records(), model="m") is None
    assert [one.name for one in (ran.dir / "agent").iterdir()] == ["trajectory.json"]


def test_a_file_harness_is_named_by_its_file(tmp_path: Path) -> None:
    ran = trial(tmp_path, harness=str(tmp_path / "experiments" / "rlm.py"))
    assert read(write(ran, LOG, records(), model="m"))["agent"]["name"] == "rlm.py"


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeProxy:
    proxy = FakeProxy()
    monkeypatch.setattr("shipyard.models.endpoints.Proxy", proxy)
    return proxy


async def test_closing_a_trial_writes_its_records_and_never_fails_for_them(
    fake: FakeProxy, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake.answers = {"alpha": list(records()), "beta": list(records())}
    fake.logs = {"alpha": LOG, "beta": LOG}
    held = agent(served(), tmp_path)
    await held.proxy.open()
    alpha, beta = trial(tmp_path, "alpha"), trial(tmp_path, "beta")
    harbors(alpha)
    (beta.dir / "agent").rmdir()
    (beta.dir / "agent").write_text("not a folder", encoding="utf-8")
    for one in (alpha, beta):
        await held.open(one)
    assert len(await held.close(alpha)) == 4
    assert read(alpha.dir / "agent" / "records.json")["agent"]["extra"]["source"]
    assert len(await held.close(beta)) == 4, "its records, though none could be written"
    assert "no records.json could be made" in caplog.text
