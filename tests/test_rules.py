"""Tests for the rules a run picks in `[proxy] rules`: where each is defined, how a trial gets
them, and the run that stops before anything opens because one cannot be checked."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness_proxy.rules import KEY_ENV, Rule
from harness_proxy.wire import Record
from proxies import made
from shipyard.config import Config, ConfigError
from shipyard.groups import grouped
from shipyard.jobs import rules
from shipyard.jobs.admit import Verdict
from shipyard.jobs.rules import RULES_FILE, check_rules, defined, rules_for
from shipyard.records import Records
from shipyard.run.directory import open_run
from tests.fakes import FakeProxy
from tests.runs import GRPO, GRPO_FILE, run_toml
from tests.test_endpoints import agent, served, trials

MERGE = """[[rule]]
name = "merge-into-main"
pattern = '--into\\s+main\\b'
block = true
reason = "{reason}"
"""
ASKS = """[[rule]]
name = "reads-tests"
ask = "Does this call read the tests?"
"""


@pytest.fixture(autouse=True)
def built_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Shipyard's own rules, as a test writes them."""
    file = tmp_path / "shipyard" / RULES_FILE
    file.parent.mkdir()
    monkeypatch.setattr(rules, "BUILT_IN", file)
    return file


def picking(tmp_path: Path, *names: str, rules_model: str | None = None) -> Config:
    """A config written in `tmp_path / "run"` that picks `names`."""
    config = served(rules=list(names), rules_model=rules_model)
    config._origin = tmp_path / "run"
    config._origin.mkdir(exist_ok=True)
    return config


def task(tmp_path: Path, name: str, text: str | None = None) -> Path:
    """A task folder, with `text` as its rules.toml."""
    folder = tmp_path / "tasks" / name
    folder.mkdir(parents=True, exist_ok=True)
    if text is not None:
        (folder / RULES_FILE).write_text(text, encoding="utf-8")
    return folder


# ----------------------------------------------------------------- where a rule is defined


def test_a_task_s_rule_wins_over_the_run_s_and_the_run_s_over_shipyard_s(
    tmp_path: Path, built_in: Path
) -> None:
    config = picking(tmp_path, "merge-into-main", "reads-tests")
    built_in.write_text(MERGE.format(reason="shipyard") + ASKS, encoding="utf-8")
    plain = task(tmp_path, "plain")
    assert [one.reason for one in rules_for(plain, config)] == ["shipyard", None]
    (config.origin / RULES_FILE).write_text(MERGE.format(reason="run"), encoding="utf-8")
    assert rules_for(plain, config)[0].reason == "run"
    own = task(tmp_path, "own", MERGE.format(reason="task"))
    picked = rules_for(own, config)
    assert [one.name for one in picked] == ["merge-into-main", "reads-tests"], "in the run's order"
    assert picked[0].reason == "task" and rules_for(plain, config)[0].reason == "run"


def test_a_rule_only_some_tasks_define_checks_only_theirs(tmp_path: Path) -> None:
    config = picking(tmp_path, "merge-into-main")
    merging = task(tmp_path, "merging", MERGE.format(reason="no"))
    other = task(tmp_path, "other")
    assert [one.name for one in rules_for(merging, config)] == ["merge-into-main"]
    assert rules_for(other, config) == ()
    check_rules(config, [merging, other])


def test_a_rule_the_run_does_not_pick_is_not_checked(tmp_path: Path) -> None:
    config = picking(tmp_path)
    assert rules_for(task(tmp_path, "t", MERGE.format(reason="no")), config) == ()


def test_a_changed_rules_file_is_read_again(tmp_path: Path) -> None:
    folder = task(tmp_path, "t", MERGE.format(reason="first"))
    assert defined(folder / RULES_FILE)["merge-into-main"].reason == "first"
    file = folder / RULES_FILE
    file.write_text(MERGE.format(reason="second, longer"), encoding="utf-8")
    assert defined(file)["merge-into-main"].reason == "second, longer"
    assert defined(tmp_path / "none" / RULES_FILE) == {}


# ------------------------------------------------------------- a run that stops at start


def test_a_rule_defined_nowhere_stops_the_run(tmp_path: Path) -> None:
    config = picking(tmp_path, "merge-into-main", "typo")
    tasks = [task(tmp_path, "a", MERGE.format(reason="no")), task(tmp_path, "b")]
    with pytest.raises(ConfigError, match="typo is defined in no rules.toml"):
        check_rules(config, tasks)


def test_a_rule_that_asks_needs_a_rules_model_and_its_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = [task(tmp_path, "a", ASKS)]
    with pytest.raises(ConfigError, match=r"\[proxy\] rules_model: reads-tests asks a question"):
        check_rules(picking(tmp_path, "reads-tests"), tasks)
    named = picking(tmp_path, "reads-tests", rules_model="perplexity/pplx-decider-v1.2")
    monkeypatch.delenv(KEY_ENV, raising=False)
    with pytest.raises(ConfigError, match=f"through OpenRouter, and {KEY_ENV} is not set"):
        check_rules(named, tasks)
    monkeypatch.setenv(KEY_ENV, "or-key")
    check_rules(named, tasks)


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("[[rule]\n", "does not read as TOML"),
        ('[other]\nname = "x"\n', "holds \\[\\[rule\\]\\] tables alone"),
        ('[[rule]]\nname = "r"\n', "exactly one of ask"),
        (MERGE.format(reason="a") + MERGE.format(reason="b"), "two rules are named"),
        ('rule = "x"\n', "a \\[\\[rule\\]\\] table for each rule"),
    ],
)
def test_a_rules_file_that_does_not_read_as_rules_stops_the_run(
    tmp_path: Path, text: str, says: str
) -> None:
    broken = task(tmp_path, "broken", text)
    with pytest.raises(ConfigError, match=says):
        check_rules(picking(tmp_path, "merge-into-main"), [broken])


def test_a_run_picking_no_rules_reads_no_rules_file(tmp_path: Path) -> None:
    check_rules(picking(tmp_path), [task(tmp_path, "broken", "[[rule]\n")])


def test_the_trainer_stops_before_anything_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # where the run finds tasks/four
    home = run_toml(tmp_path, **{"concurrency = 2": 'concurrency = 2\n\n[proxy]\nrules = ["x"]'})
    directory, config = open_run(home, root=tmp_path / "runs", trainer=GRPO_FILE)
    with pytest.raises(ConfigError, match="x is defined in no rules.toml"):
        GRPO(config, directory)
    (home / RULES_FILE).write_text('[[rule]]\nname = "x"\npattern = "y"\n', encoding="utf-8")
    directory, config = open_run(home, root=tmp_path / "runs", trainer=GRPO_FILE)
    assert config.origin == home.resolve(), "found from where run.toml was written"
    GRPO(config, directory)


# -------------------------------------------------------------------------- the config


def test_the_proxy_s_keys_moved_from_rollout(tmp_path: Path) -> None:
    for key in ('endpoint_url = "https://p"', 'host = "h"', 'bind = "b"', "bind_port = 1"):
        home = run_toml(tmp_path, **{"concurrency = 2": f"concurrency = 2\n{key}"})
        name = key.split(" ")[0]
        with pytest.raises(ConfigError, match=rf"it moved, to \[proxy\] {name}"):
            open_run(home, root=tmp_path / "runs", trainer=GRPO_FILE)


def test_rules_are_each_named_once_by_a_name_a_rule_can_have() -> None:
    with pytest.raises(Exception, match="each rule is named once"):
        served(rules=["a", "a"])
    with pytest.raises(Exception, match="a rule's name is"):
        served(rules=["two words"])


# --------------------------------------------------------------------------- the proxy


async def test_each_trial_is_opened_with_its_task_s_rules(fake: FakeProxy, tmp_path: Path) -> None:
    config = picking(tmp_path, "merge-into-main")
    held = agent(config, tmp_path, proxy=fake)
    task(tmp_path, "merging", MERGE.format(reason="no"))
    one, two = trials(tmp_path, str(tmp_path / "tasks" / "merging"), str(task(tmp_path, "other")))
    await held.open(one)
    await held.open(two)
    assert fake.rules == {
        one.name: (Rule("merge-into-main", pattern=r"--into\s+main\b", block=True, reason="no"),),
        two.name: (),
    }


async def test_the_proxy_the_run_starts_asks_the_rules_model(
    fake: FakeProxy, tmp_path: Path
) -> None:
    held = agent(picking(tmp_path, rules_model="perplexity/pplx-decider-v1.2"), tmp_path)
    await held.proxy.open()
    [(_, given, _)] = fake.placed
    assert given["rules_model"] == "perplexity/pplx-decider-v1.2"


# ------------------------------------------------------------------------- the records


def test_each_span_carries_its_flags(tmp_path: Path) -> None:
    first = Record(**{**vars(made("go", "ok", seq=1)), "flags": {"r": 0.1}})
    second = Record(**{**vars(made("gook" + "more", "x", seq=2)), "flags": {"r": 0.9}})
    (trial,) = trials(tmp_path, "t")
    trial.records = Records([first, second])
    trial.verdict = Verdict(1.0, None, None)
    (group,) = grouped([trial])
    (sequence,) = group.trials[0].sequences
    assert len(sequence.spans) == 2 and sequence.flags == ({"r": 0.1}, {"r": 0.9})


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeProxy:
    proxy = FakeProxy()
    monkeypatch.setattr("shipyard.models.endpoints.Proxy", proxy)
    return proxy
