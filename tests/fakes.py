"""Test helpers that replace Harbor and the proxy, and need nothing of the framework: `result.json`
writers, fake trial runners, fixture datasets, and a fake proxy client."""

from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, TypeVar
from urllib.parse import urlsplit

import httpx
from harbor.models.trial.config import TrialConfig

from harness_proxy.client import Closed
from harness_proxy.wire import Record, Sampled, Served
from proxies import made

FIXTURES = Path(__file__).parent / "tasks"
T0 = datetime(2026, 1, 1, tzinfo=UTC)
#: Token counts of the fake proxy's single record per trial: prompt "go" plus completion "ok"
#: is four tokens, three of which are model input.
SEQUENCE_TOKENS = 4
INPUT_TOKENS = 3
START = "tinker://fake/sampler_weights/start"


def dataset(root: Path, name: str, *tasks: str) -> Path:
    """Create a dataset of copies of the fixture `alpha` task under the given names."""
    home = root / name
    for task in tasks:
        shutil.copytree(FIXTURES / "fixture" / "alpha", home / task)
    return home


def write_result(
    trial_dir: Path,
    *,
    reward: float | None = None,
    rewards: Mapping[str, Any] | None = None,
    exception: str | None = None,
    tokens: tuple[int | None, int | None, int | None] | None = None,
    steps: list[tuple[int | None, int | None, int | None]] | None = None,
    usage: Mapping[str, tuple[int, int, int]] | None = None,
    provider: str | None = None,
    seconds: float | None = None,
    raw: str | None = None,
) -> Path:
    """Create `trial_dir` with a `result.json` in the shape Harbor's `TrialResult` dumps,
    built from the given parts."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    path = trial_dir / "result.json"
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
        return trial_dir
    task = f"tasks/{trial_dir.name.split('__')[0]}"
    payload: dict[str, Any] = {
        "task_name": trial_dir.name.split("__")[0],
        "trial_name": trial_dir.name,
        "trial_uri": trial_dir.resolve().as_uri(),
        "task_id": {"path": task},
        "task_checksum": "0",
        "config": {"task": {"path": task}},
        "agent_info": {"name": "pi", "version": "0.85.1", "model_info": None},
        "agent_result": None,
        "verifier_result": None,
        "exception_info": None,
    }
    if rewards is not None:
        payload["verifier_result"] = {"rewards": dict(rewards)}
    elif reward is not None:
        payload["verifier_result"] = {"rewards": {"reward": reward}}
    if exception is not None:
        payload["exception_info"] = {
            "exception_type": exception,
            "exception_message": "",
            "exception_traceback": "",
            "occurred_at": T0.isoformat(),
        }
    if tokens is not None:
        payload["agent_result"] = _context(tokens)
    if usage is not None:
        payload["agent_result"] = payload["agent_result"] or {}
        payload["agent_result"]["model_usage"] = {
            name: dict(_context(counts)) for name, counts in usage.items()
        }
    if steps is not None:
        payload["step_results"] = [
            {"step_name": f"step-{n}", "agent_result": _context(each)}
            for n, each in enumerate(steps)
        ]
    if provider is not None:
        payload["agent_info"]["model_info"] = {"name": "m", "provider": provider}
    if seconds is not None:
        payload["environment_setup"] = _phase(T0, 1.0)
        payload["agent_execution"] = _phase(T0 + timedelta(seconds=1), seconds - 2.0)
        payload["verifier"] = _phase(T0 + timedelta(seconds=seconds - 1), 1.0)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return trial_dir


def _context(tokens: tuple[int | None, int | None, int | None]) -> dict[str, Any]:
    n_input, n_cache, n_output = tokens
    return {"n_input_tokens": n_input, "n_cache_tokens": n_cache, "n_output_tokens": n_output}


def _phase(start: datetime, seconds: float) -> dict[str, str]:
    return {
        "started_at": start.isoformat(),
        "finished_at": (start + timedelta(seconds=seconds)).isoformat(),
    }


class FakeTrials:
    """Fake for Harbor's `Trial.create` and `run`. It records every config and the peak
    concurrency, and writes each trial's result from `default`. A task in `breaks` raises
    instead."""

    def __init__(
        self,
        *,
        dwell: float = 0.0,
        breaks: tuple[str, ...] = (),
        default: dict[str, Any] | None = None,
    ) -> None:
        self.configs: list[TrialConfig] = []
        self.dwell = dwell
        self.breaks = breaks
        self.default = {"reward": 1.0} if default is None else default
        self.in_flight = 0
        self.peak = 0

    async def __call__(self, config: TrialConfig) -> None:
        self.configs.append(config)
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.dwell)
            task = Path(str(config.task.path)).name
            if task in self.breaks:
                raise RuntimeError("the container never came up")
            trial_dir = Path(config.trials_dir) / config.trial_name
            trial_dir.mkdir(parents=True, exist_ok=True)
            write_result(trial_dir, **self.default)
        finally:
            self.in_flight -= 1


class Alternating:
    """Fake trial runner that rewards each task 1, 0, 1, 0 in call order, so every group of
    two has one success and one failure."""

    def __init__(self) -> None:
        self.configs: list[TrialConfig] = []
        self.seen: dict[str, int] = {}

    async def __call__(self, config: TrialConfig) -> None:
        self.configs.append(config)
        task = Path(str(config.task.path)).name
        self.seen[task] = self.seen.get(task, 0) + 1
        write_result(Path(config.trials_dir) / config.trial_name, reward=float(self.seen[task] % 2))


class Spread:
    """Fake Harbor trial runner: tasks in `spread` score 1, 0, 1, 0 in call order, others 1."""

    def __init__(self, spread: set[str]) -> None:
        self.spread = spread
        self.seen: dict[str, int] = {}

    async def __call__(self, config: TrialConfig) -> None:
        task = Path(str(config.task.path)).name
        self.seen[task] = self.seen.get(task, 0) + 1
        reward = float(self.seen[task] % 2) if task in self.spread else 1.0
        write_result(Path(config.trials_dir) / config.trial_name, reward=reward)


class Scripted:
    """Fake Harbor trial runner: a task's trials score the rewards `script` lists for it, in call
    order and round again; 1 for a task it does not name."""

    def __init__(self, script: dict[str, list[float]]) -> None:
        self.script = script
        self.seen: dict[str, int] = {}

    async def __call__(self, config: TrialConfig) -> None:
        task = Path(str(config.task.path)).name
        made = self.seen[task] = self.seen.get(task, 0) + 1
        rewards = self.script.get(task, [1.0])
        reward = rewards[(made - 1) % len(rewards)]
        write_result(Path(config.trials_dir) / config.trial_name, reward=reward)


Fake = TypeVar("Fake")


class Harbor(Protocol):
    """Type of the `harbor` fixture, which installs a fake trial runner and returns it."""

    def __call__(self, fake: Fake, /) -> Fake: ...


@dataclass
class FakeProxy:
    """Fake `Proxy` driven by `ProxyEndpoint`: it logs each call, and closes a trial with the
    records its task's name answers."""

    origin: str = "http://host.docker.internal:8000"
    loopback: str = "http://127.0.0.1:8000"
    control_token: str = "control-token"
    answers: dict[str, list[Record]] = field(default_factory=dict)
    default: list[Record] | None = None
    #: The call log each task's trials close with; none for a task not named.
    logs: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    failing: set[str] = field(default_factory=set)
    placed: list[tuple[str, Any, dict[str, Any]]] = field(default_factory=list)
    #: Each trial opened, in order: its name, lane, renderer and weights: for a trial that
    #: follows its lane, the weights the lane served as it opened, which its first call takes.
    opened: list[tuple[str, str | None, str | None, str | None]] = field(default_factory=list)
    #: The trials opened to follow their lane, by name.
    following: set[str] = field(default_factory=set)
    #: The rules each trial was opened with, by name.
    rules: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    #: Each publish, in order: the lane, its new weights, and the version a backend gave them.
    published: list[tuple[str, str | None, int | None]] = field(default_factory=list)
    #: The trials closed, in order.
    closed: list[str] = field(default_factory=list)
    #: Lanes reported by `/healthz`: the ones the run started it with, or a test's for a
    #: remote one.
    lanes: dict[str, Served] = field(default_factory=dict)
    #: Times the run stopped it.
    stopped: int = 0
    #: The lanes asked for their first sample, in order; the ones whose sampler fails it; and
    #: whether the proxy is older than first samples, so it takes none.
    sampled: list[str] = field(default_factory=list)
    sampler_down: set[str] = field(default_factory=set)
    older: bool = False
    #: Number of times `/healthz` was probed.
    probed: int = 0
    #: Reason the proxy exited, or None while it is alive.
    exited: str | None = None

    @property
    def host(self) -> str:
        return urlsplit(self.origin).hostname or ""

    @property
    def address(self) -> str:
        return f"{self.origin}/v1"

    @property
    def local_address(self) -> str:
        return f"{self.loopback}/v1"

    @property
    def weights(self) -> list[str | None]:
        """The weights each trial was opened on, in order, whichever lane it was opened on."""
        return [weights for *_, weights in self.opened]

    def weights_of(self, lane: str) -> list[str | None]:
        """The weights each trial opened on `lane` was opened on, in order."""
        return [weights for _, named, _, weights in self.opened if named == lane]

    async def local(self, settings: Any, *, host: str, **named: Any) -> FakeProxy:
        self.placed.append(("local", dict(settings), {"host": host, **named}))
        self._started(settings)
        return self

    async def tunnelled(self, settings: Any, **named: Any) -> FakeProxy:
        self.placed.append(("tunnel", dict(settings), named))
        self.origin = "https://fake-words.trycloudflare.com"
        self._started(settings)
        return self

    def _started(self, settings: Any) -> None:
        """Serve the lanes the run started it with, as `/healthz` would report them."""
        self.lanes = {
            one["name"]: Served(
                model=one["model"],
                budget=one.get("max_context"),
                renderers=tuple(one.get("renderer") or ()),
            )
            for one in settings["lanes"]
        }

    def remote(self, url: str, control_token: str) -> FakeProxy:
        if not control_token:
            raise ValueError("HARNESS_PROXY_CONTROL_TOKEN is unset")
        self.placed.append(("remote", url, {"control_token": control_token}))
        self.origin, self.control_token = url.rstrip("/"), control_token
        return self

    async def open(
        self,
        trial: str,
        *,
        lane: str | None = None,
        renderer: str | None = None,
        weights: str | None = None,
        follow: bool = False,
        rules: Any = (),
    ) -> str:
        if follow:
            self.following.add(trial)
            weights = self.served(lane)
        self.opened.append((trial, lane, renderer, weights))
        self.rules[trial] = tuple(rules)
        return f"token-{trial}"

    async def serve(self, lane: str, weights: str | None, version: int | None = None) -> None:
        self.published.append((lane, weights, version))

    async def first_sample(self, lane: str) -> Sampled | None:
        """Take `lane`'s first sample, as the run has it taken before any trial opens; a lane
        named in `sampler_down` raises as a sampler that failed it does, and an `older` proxy
        takes none."""
        self.sampled.append(lane)
        if lane in self.sampler_down:
            raise RuntimeError(f"the proxy refused lane {lane}'s first sample: 502")
        return None if self.older else Sampled(self.served(lane), 0.1)

    def served(self, lane: str | None) -> str | None:
        """The weights `lane` published last; None for its base model."""
        return next((w for named, w, _ in reversed(self.published) if named == lane), None)

    async def close_with_log(self, trial: str) -> Closed:
        """Close `trial` with the records and the call log its task's name answers."""
        records = await self.close(trial)
        return Closed(records, list(self.logs.get(trial.split("__")[0], [])))

    async def close(self, trial: str) -> list[Record]:
        """Close `trial` with the records its task's name answers, each answered by the weights
        the trial was opened on unless a test's record names others."""
        self.closed.append(trial)
        task = trial.split("__")[0]
        if task in self.failing:
            raise httpx.ConnectError("the proxy went away")
        found = self.answers.get(task, self.default)
        took = next((w for name, *_, w in reversed(self.opened) if name == trial), None)
        held = found if found is not None else [made()]
        return [replace(one, weights=one.weights or took) for one in held]

    async def ready(self, seconds: float = 30.0) -> dict[str, Served]:
        self.probed += 1
        return self.lanes

    def gone(self) -> str | None:
        return self.exited

    def stop(self) -> None:
        self.stopped += 1
