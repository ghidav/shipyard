"""What an agent leaves running is stopped before its trial's tests run (jobs/leftovers.py).

The clean-up is checked in a real Modal sandbox, as a trial meets it: a service the task starts
before the agent, and whose child appears later; an agent's background jobs, a detached job and one
that ignores SIGTERM; a TCP and a Unix server; and an agent whose time ran out, whose command is
never waited for, as Harbor leaves it. The test is skipped without Modal credentials."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from harbor.models.trial.config import AgentConfig, TrialConfig
from harbor.trial.hooks import TrialEvent

from shipyard.jobs.engine import GATE, Gate, Slots, _run_trial, _trial_config
from shipyard.jobs.leftovers import RECORD, Leftovers, parsed


def test_the_scripts_lines_are_read_as_processes_kept_stopped_and_surviving() -> None:
    said = (
        "stop\t15\t\tsleep 1001\n"
        "kept\t17\tlistens on a socket\tpython3 -m http.server\n"
        "kept\t25\tstarted by 10, which was running before the agent\tsleep 1000\n"
        "stop\t30\t\tsh -c 'a\tb'\n"
        "noise that is not a line of the script\n"
        "alive\t15\n"
    )
    found = {one.pid: one for one in parsed(said)}
    assert set(found) == {15, 17, 25, 30}
    assert found[15].stopped and found[15].survived and found[15].command == "sleep 1001"
    assert not found[17].stopped and found[17].kept == "listens on a socket"
    assert found[25].kept.startswith("started by 10")
    assert found[30].command == "sh -c 'a\tb'", "a tab in a command stays in the command"


async def test_the_clean_up_runs_after_the_gate_is_given_back_and_cannot_fail_a_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []

    class Harbor:
        """Stands in for Harbor's trial: it calls every hook of an event, in the order given.
        It has no sandbox, so the clean-up's hooks can only fail, which must not fail it."""

        def __init__(self, config: TrialConfig) -> None:
            self.hooks: dict[TrialEvent, list[Any]] = defaultdict(list)

        @classmethod
        async def create(cls, config: TrialConfig) -> Harbor:
            return cls(config)

        def add_hook(self, event: TrialEvent, hook: Any) -> None:
            self.hooks[event].append(hook)

        async def run(self) -> str:
            for event in (TrialEvent.AGENT_START, TrialEvent.AGENT_END):
                for hook in self.hooks[event]:
                    order.append(f"{event.value}: {type(hook.__self__).__name__}")
                    await hook(SimpleNamespace())
            return "ran"

    monkeypatch.setattr("harbor.trial.trial.Trial", Harbor)
    task = tmp_path / "tasks" / "task"
    (task / "environment").mkdir(parents=True)
    config = _trial_config(
        task, trials_dir=tmp_path / "jobs", agent=AgentConfig(name="pi"), sandbox="docker"
    )
    entered = GATE.set(Gate(Slots(1)))
    try:
        assert await _run_trial(config) == "ran"
    finally:
        GATE.reset(entered)
    assert order == [
        "agent-start: Leftovers",
        "agent-start: Gate",
        "agent-end: Gate",
        "agent-end: Leftovers",
    ], "listed before the agent waits for its turn, stopped after it gives the turn back"
    assert not (tmp_path / "jobs" / config.trial_name / RECORD).exists()


def _modal_credentials() -> bool:
    return bool(os.environ.get("MODAL_TOKEN_ID")) or Path("~/.modal.toml").expanduser().exists()


class _Sandbox:
    """A real Modal sandbox, with the `exec` of Harbor's environments."""

    def __init__(self, sandbox: Any) -> None:
        self.sandbox = sandbox

    def start(self, command: str) -> Any:
        """Start `command` and return its process, not waiting for it."""
        return self.sandbox.exec("sh", "-c", command)

    def run(self, command: str) -> str:
        process = self.start(command)
        process.wait()
        return process.stdout.read() + process.stderr.read()

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> SimpleNamespace:
        assigned = "".join(f"{key}={shlex.quote(value)} " for key, value in (env or {}).items())

        def ran() -> SimpleNamespace:
            process = self.start(f"{assigned}sh -c {shlex.quote(command)}")
            process.wait()
            return SimpleNamespace(
                stdout=process.stdout.read(),
                stderr=process.stderr.read(),
                return_code=process.returncode,
            )

        return await asyncio.to_thread(ran)


@pytest.mark.skipif(not _modal_credentials(), reason="needs Modal credentials")
async def test_what_an_agent_left_is_stopped_in_a_real_sandbox_and_servers_are_kept(
    tmp_path: Path,
) -> None:
    import modal

    app = await modal.App.lookup.aio("shipyard-tests", create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12")
    made = await modal.Sandbox.create.aio("sleep", "infinity", app=app, image=image, timeout=600)
    sandbox = _Sandbox(made)
    try:
        # The task's service, running before the agent; its child comes three seconds later.
        await asyncio.to_thread(
            sandbox.run, "nohup sh -c 'sleep 3; sleep 1000 & wait' >/dev/null 2>&1 &"
        )
        left = Leftovers(lambda: sandbox, tmp_path, "trial")
        await left.start(None)
        assert left.before, "the sandbox's processes were listed as the agent started"
        # What a harness that finished left behind ...
        await asyncio.to_thread(
            sandbox.run,
            "sleep 1001 >/dev/null 2>&1 & setsid sh -c 'sleep 1002' >/dev/null 2>&1 & "
            "nohup python3 -m http.server 18765 --bind 127.0.0.1 >/dev/null 2>&1 & "
            "nohup python3 -c 'import socket,time; s=socket.socket(socket.AF_UNIX); "
            's.bind("/tmp/s"); s.listen(); time.sleep(1000)\' >/dev/null 2>&1 & '
            "nohup sh -c 'trap \"\" TERM; sleep 1003' >/dev/null 2>&1 &",
        )
        # ... and an agent whose time ran out: its command is never waited for.
        await asyncio.to_thread(sandbox.start, "sleep 1004; echo late > /tmp/late")
        time.sleep(4)
        began = time.monotonic()
        await left.end(None)
        took = time.monotonic() - began
        found = json.loads((tmp_path / RECORD).read_text())
        stopped = {one["command"].strip() for one in found if one["stopped"]}
        kept = {one["command"].strip(): one["kept"] for one in found if not one["stopped"]}
        for job in ("sleep 1001", "sleep 1002", "sleep 1003", "sleep 1004"):
            assert job in stopped, f"{job} was left by the agent and stopped: {found}"
        assert any("http.server" in one for one in kept), "a TCP server is kept"
        assert any("AF_UNIX" in one for one in kept), "a Unix server is kept"
        assert "started by" in kept["sleep 1000"], "a child of the task's service is kept"
        assert not any(one["survived"] for one in found), "SIGKILL ends what ignores SIGTERM"
        still = await asyncio.to_thread(
            sandbox.run, "for p in /proc/[0-9]*; do tr '\\0' ' ' < $p/cmdline; echo; done"
        )
        assert "sleep 1004" not in still and "sleep 1001" not in still
        answer = (
            "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:18765').status)"
        )
        assert (await asyncio.to_thread(sandbox.run, f'python3 -c "{answer}"')).strip() == "200"
        assert took < 15, f"the clean-up took {took:.1f} s"
    finally:
        await made.terminate.aio()
