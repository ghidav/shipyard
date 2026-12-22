"""Tests for `shipyard.jobs.user`: a harness's simulated user, the jobs refused for it, and the
conversation a trial's agent holds with it."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import pytest
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.installed.pi import Pi
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory
from harbor.trial.trial import Trial as HarborTrial

from shipyard.config import Rollout
from shipyard.jobs.admit import endpoint_failed
from shipyard.jobs.engine import HarborEngine, Job, _run_trial
from shipyard.jobs.harnesses import Harness
from shipyard.jobs.user import CONVERSATION, SILENT, USER, Conversation, User, UserApiError
from shipyard.models.endpoints import ProviderEndpoint
from tests.fakes import FakeTrials

TABLE = {"model": "anthropic/claude-haiku-5-5", "max_turns": 3}
PROVIDER = ProviderEndpoint("some-model", "anthropic")


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")


def _task(tmp_path: Path, name: str = "alpha", toml: str = "") -> Path:
    task = tmp_path / "tasks" / name
    task.mkdir(parents=True, exist_ok=True)
    (task / "task.toml").write_text(toml, encoding="utf-8")
    return task


async def _run(tmp_path: Path, harness: Any, task: Path) -> list[User | None]:
    """Run one trial of `task` at `harness` with Harbor faked; return the user it ran with."""
    harbor = FakeTrials()
    users: list[User | None] = []

    async def run_trial(config: Any) -> Any:
        users.append(USER.get())
        return await harbor(config)

    engine = HarborEngine(Rollout(jobs_dir=str(tmp_path / "jobs")), run_trial=run_trial)
    job = Job("j", harness=Harness.model_validate(harness))
    try:
        await engine.run(job, [task], 1, endpoint=PROVIDER)
    except ValueError:
        assert users == [], "refused before any trial"
        raise
    assert USER.get() is None, "no trial's user outlives it"
    return users


# --------------------------------------------------------------------- what a job runs with


async def test_a_harnesss_trials_run_with_its_user(tmp_path: Path) -> None:
    for name in ("pi@0.85.1", "claude-code", "opencode"):
        found = await _run(tmp_path, {"name": name, "user": TABLE}, _task(tmp_path))
        assert found == [User(**TABLE)], name
    assert await _run(tmp_path, "pi@0.85.1", _task(tmp_path)) == [None]


async def test_a_harness_that_cannot_resume_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="terminus-2 cannot have a simulated user"):
        await _run(tmp_path, {"name": "terminus-2", "user": TABLE}, _task(tmp_path))


async def test_a_task_with_steps_is_refused(tmp_path: Path) -> None:
    stepped = _task(tmp_path, "stepped", '[[steps]]\nname = "one"\n\n[[steps]]\nname = "two"\n')
    with pytest.raises(ValueError, match="stepped have steps"):
        await _run(tmp_path, {"name": "pi", "user": TABLE}, stepped)


async def test_a_user_whose_models_key_is_missing_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ValueError, match="needs ANTHROPIC_API_KEY"):
        await _run(tmp_path, {"name": "pi", "user": TABLE}, _task(tmp_path))


@pytest.mark.parametrize("user", [User(**TABLE), None])
async def test_a_trial_with_a_user_runs_its_agent_as_a_conversation(
    monkeypatch: pytest.MonkeyPatch, user: User | None
) -> None:
    agent = object()

    class Made:
        def __init__(self) -> None:
            self.agent: Any = agent

        def add_hook(self, *_: Any) -> None: ...

        async def run(self) -> Any:
            return self.agent

    async def create(_: Any) -> Made:
        return Made()

    monkeypatch.setattr(HarborTrial, "create", create)
    config = SimpleNamespace(
        task=SimpleNamespace(path="no-such-task"), trials_dir="jobs/j", trial_name="t"
    )
    token = USER.set(user)
    try:
        ran = await _run_trial(config)  # type: ignore[arg-type]
    finally:
        USER.reset(token)
    if user is None:
        assert ran is agent
    else:
        assert isinstance(ran, Conversation) and ran.agent is agent and ran.user is user


# ------------------------------------------------------------------------- the conversation


class Agent(BaseInstalledAgent):
    """A harness whose session is a list: it answers each message by its number, and makes its
    trajectory from the session its sandbox holds."""

    capabilities = Pi.capabilities

    def __init__(
        self, logs_dir: Path, *, silent: bool = False, forgets: bool = False, **kwargs: Any
    ) -> None:
        super().__init__(logs_dir, **kwargs)
        self.session: list[str] = []
        self.starts = 0
        self.silent = silent
        #: Whether its logs hold only its last run, as opencode's do.
        self.forgets = forgets

    @staticmethod
    def name() -> str:
        return "agent"

    async def install(self, environment: Any) -> None: ...

    async def run(self, instruction: str, environment: Any, context: AgentContext) -> None:
        if not self._resume:
            self.starts += 1
            self.session = []
        self.session.append(self.render_instruction(instruction))
        context.n_input_tokens = 1

    def populate_context_post_run(self, context: AgentContext) -> None:
        steps: list[dict[str, Any]] = []
        logged = list(enumerate(self.session, start=1))
        for number, message in logged[-1:] if self.forgets else logged:
            when = f"2026-12-22T08:00:0{number}Z"
            steps.append({"source": "user", "message": message, "timestamp": when})
            steps.append({"source": "agent", "message": "looking"})
            answer = [{"type": "text", "text": f"reply {number}"}]
            steps.append({"source": "agent", "message": answer})
            steps.append({"source": "agent", "message": ""})
        if self.silent:
            steps = steps[:1]
        agent = {"name": "agent", "version": "1"}
        steps = [{"step_id": at, **one} for at, one in enumerate(steps, start=1)]
        made = {"schema_version": "ATIF-v1.7", "agent": agent, "steps": steps}
        (self.logs_dir / "trajectory.json").write_text(json.dumps(made))


class Sandbox:
    def __init__(self, *, mounted: bool = True) -> None:
        self.capabilities = SimpleNamespace(mounted=mounted)
        self.fetched: list[tuple[str, Path]] = []

    async def prepare_logs_for_host(self) -> None: ...

    async def download_dir(self, *, source_dir: str, target_dir: Path) -> None:
        self.fetched.append((source_dir, target_dir))


def _says(monkeypatch: pytest.MonkeyPatch, *messages: Any) -> list[list[dict[str, str]]]:
    """Have the user's model say `messages` in turn; return what it is sent."""
    import litellm

    sent: list[list[dict[str, str]]] = []
    left = list(messages)

    async def complete(*, messages: list[dict[str, str]], **_: Any) -> Any:
        sent.append([dict(one) for one in messages])
        said = left.pop(0)
        if isinstance(said, Exception):
            raise said
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=said))])

    monkeypatch.setattr(litellm, "acompletion", complete)
    return sent


async def _talk(tmp_path: Path, sandbox: Any = None, **agent: Any) -> Agent:
    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True)
    made = Agent(logs, **agent)
    context = AgentContext()
    talk = Conversation(made, User(**TABLE))
    assert talk.logs_dir == logs, "all else asked of it is the agent's answer"
    await talk.run("the private goal", sandbox or Sandbox(), context)
    assert context.is_empty(), "so Harbor fills it from the harness's logs"
    return made


@pytest.mark.parametrize("last", ["DONE", "Thanks, that is all.\n\nDONE"])
async def test_each_message_goes_on_with_the_one_session_and_its_reply_reaches_the_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, last: str
) -> None:
    sent = _says(monkeypatch, "first", "more", last)
    agent = await _talk(tmp_path)
    assert agent.session == ["first", "more"], "DONE ends it, and is not sent"
    assert agent.starts == 1
    assert "the private goal" in sent[0][0]["content"] and "DONE" in sent[0][0]["content"]
    assert [one["content"] for one in sent[-1][2:]] == ["first", "reply 1", "more", "reply 2"]
    kept = json.loads((tmp_path / "trial" / CONVERSATION).read_text(encoding="utf-8"))
    assert kept == [
        {"user": "first", "agent": "reply 1"},
        {"user": "more", "agent": "reply 2"},
    ]


@pytest.mark.parametrize("forgets", [False, True])
async def test_the_trajectory_holds_the_whole_conversation_whatever_the_harness_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forgets: bool
) -> None:
    _says(monkeypatch, "same", "same", "last", "DONE")
    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True)
    talk = Conversation(Agent(logs, forgets=forgets), User(**TABLE))
    await talk.run("the private goal", Sandbox(), AgentContext())  # type: ignore[arg-type]
    talk.populate_context_post_run(AgentContext())  # Harbor's own call, once the run has ended
    made = Trajectory.model_validate_json((logs / "trajectory.json").read_text(encoding="utf-8"))
    assert [one.message for one in made.steps if one.source == "user"] == ["same", "same", "last"]
    assert [one.step_id for one in made.steps] == list(range(1, 13))
    copied = [bool(one.is_copied_context) for one in made.steps]
    assert copied == ([True] * 8 + [False] * 4 if forgets else [False] * 12)


async def test_the_conversation_ends_at_its_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _says(monkeypatch, *"abcd")
    assert (await _talk(tmp_path)).session == ["a", "b", "c"]


async def test_a_prompt_module_is_read_with_the_first_message_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = tmp_path / "template.j2"
    template.write_text("Be brief. {{ instruction }}", encoding="utf-8")
    _says(monkeypatch, "a", "b", "DONE")
    agent = await _talk(tmp_path, prompt_template_path=template)
    assert agent.session == ["Be brief. a", "b"]


async def test_a_sandbox_elsewhere_gives_its_logs_before_each_reply_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _says(monkeypatch, "a", "b", "DONE")
    sandbox = Sandbox(mounted=False)
    agent = await _talk(tmp_path, sandbox)
    assert sandbox.fetched == [(str(PurePosixPath("/logs/agent")), agent.logs_dir)] * 2


async def test_a_run_that_ends_without_a_word_is_told_to_the_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _says(monkeypatch, "a", "DONE")
    await _talk(tmp_path, silent=True)
    assert sent[-1][-1] == {"role": "user", "content": SILENT}


async def test_a_user_whose_model_fails_masks_the_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _says(monkeypatch, "a", RuntimeError("overloaded"))
    with pytest.raises(UserApiError, match="overloaded"):
        await _talk(tmp_path)
    assert endpoint_failed(UserApiError.__name__)
