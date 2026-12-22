from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from shipyard.groups import Connection, Where
from shipyard.jobs.user import User


@dataclass(frozen=True)
class Profile:
    """How a harness connects to the model."""

    #: The API the harness speaks: `openai` or `anthropic`.
    dialect: str = "openai"
    #: Provider id for a harness that the dialect's default id would route wrongly. It forms
    #: the model name `<provider>/<model>` and the trial env vars `<PROVIDER>_BASE_URL` and
    #: `<PROVIDER>_API_KEY`.
    provider: str | None = None
    #: Extra Harbor agent kwargs.
    kwargs: dict = field(default_factory=dict)
    #: Trial env that turns off the harness's own context compaction. It is set only when the
    #: model's `fill_context` is on, which instead gives a call that would overflow the
    #: context whatever room is left.
    env: dict = field(default_factory=dict)
    #: Whether the harness appends `/v1` to its base URL itself, so the proxy address is
    #: given without it.
    strip_v1: bool = False
    #: Reports from the harness's log whether its last model call failed. A last call that
    #: failed where the proxy never saw it (in transit, or refused before recording) must not
    #: be graded.
    failed_last: Callable[[str], bool] | None = None
    #: For a harness whose model calls Harbor makes in its own process, not in the trial's
    #: container: its Harbor agent kwargs from the proxy's address on this machine and the
    #: proxy's token, since the trial env does not reach those calls.
    in_process: Callable[[str, str], dict] | None = None


def litellm_options(address: str, token: str) -> dict:
    """Return terminus-2's options for a proxy at `address`: its litellm base URL and token."""
    return {"api_base": address, "llm_call_kwargs": {"api_key": token}}


#: What pi logs as the error of a call it aborted itself.
PI_ABORTED = "This operation was aborted"


def last_assistant_failed(text: str) -> bool:
    """Return whether the last assistant `message_end` in pi's JSON log stopped on `error`. A
    call pi aborted itself did not fail: Harbor's `max_turns` ends a trial that has used its
    turns by aborting the call after them, which never leaves pi, and the trial is graded."""
    stop = error = None
    for line in text.splitlines():
        if '"message_end"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        message = event.get("message")
        if isinstance(message, dict) and message.get("role") == "assistant":
            stop, error = message.get("stopReason"), message.get("errorMessage")
    return stop == "error" and error != PI_ABORTED


PROFILES: dict[str, Profile] = {
    "pi": Profile(kwargs={"model_api": "openai-completions"}, failed_last=last_assistant_failed),
    "claude-code": Profile(
        dialect="anthropic",
        strip_v1=True,
        env={"DISABLE_COMPACT": "1", "DISABLE_AUTO_COMPACT": "1"},
    ),
    "opencode": Profile(
        provider="shipyard",
        kwargs={
            "opencode_config": {
                # Under `openai` it posts every call to `/responses`, which the proxy does
                # not serve; this package, which it bundles, posts to `/chat/completions`.
                "provider": {
                    "shipyard": {
                        "npm": "@ai-sdk/openai-compatible",
                        "env": ["SHIPYARD_API_KEY"],
                        "options": {"baseURL": "${SHIPYARD_BASE_URL}"},
                    }
                },
                # Its title call would be sampled from the agent and trained as a chain
                # of its own, though no turn reads it.
                "agent": {"title": {"disable": True}},
                # Its undo snapshots are a git copy of every file the agent touches, kept in
                # the trial's logs: 5.8 GB over the 4-5 Dec runs, models downloaded by
                # hf-model-inference among them, and no trial undoes anything. opencode reads
                # this key from 1.18.30 on (no snapshot folder in real trials on 1.19.6, 5 Dec
                # 2026); an older one ignores it and keeps its snapshots.
                "snapshots": False,
            }
        },
    ),
    # Its model calls are litellm's, made in the Harbor process, so the trial env does not
    # reach them: it takes the proxy's address and token as options instead.
    "terminus-2": Profile(in_process=litellm_options),
}


#: The Harbor agent that runs a harness given as a Python file (`file.py`).
FILE_AGENT = "shipyard.jobs.file:FileHarness"
#: What a harness file defines, which a trial calls.
RUN = "run"


class Harness(BaseModel):
    """The agent program a trial runs, at an optional pinned version, with the environment and
    keyword arguments Harbor starts it with: what it dials to reach the model, whether it can run
    with no network, and whether its log says its last model call failed. A recipe declares the
    harnesses it runs as keys of its own; `run.toml` gives one as a name, `"pi@0.85.1"`, or as a
    table with `name`, `env`, `kwargs` and `user`. A name that ends in `.py` is a harness given as a
    Python file, which defines `run(task, model)` as `runner.py` states it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The Harbor agent to install: a name with an optional version, such as `pi@0.85.1`, or an
    #: import path. Or a Python file that is the harness: run.toml names it from its own folder.
    name: str
    env: dict[str, str] = Field(default_factory=dict)
    kwargs: dict[str, Any] = Field(default_factory=dict)
    #: The simulated user its trials work for; None for a harness given the task's instruction.
    user: User | None = None

    @model_validator(mode="before")
    @classmethod
    def _named(cls, value: Any) -> Any:
        """Read a harness given as its name alone."""
        return {"name": value} if isinstance(value, str) else value

    @field_validator("name")
    @classmethod
    def _read(cls, value: str, info: ValidationInfo) -> str:
        """Refuse a blank name: Harbor reads an unnamed agent as its oracle, which runs the
        task's reference solution instead of the agent. A file a config names is found from the
        config's folder, and refused when it cannot run as a harness."""
        value = value.strip()
        if not value:
            raise ValueError("a harness needs its name, such as `pi@0.85.1`")
        home = (info.context or {}).get("home")
        if home is None or not is_file(value):
            return value
        file = Path(home) / Path(value).expanduser()
        refused = unrunnable(file)
        if refused:
            raise ValueError(refused)
        return str(file)

    @property
    def bare(self) -> str:
        """Its name without the version: the Harbor agent, such as `pi` of `pi@0.85.1`; a file
        or an import path whole."""
        return bare_name(self.name)

    @property
    def file(self) -> Path | None:
        """The Python file it is, for a harness given as one; None for any other."""
        return Path(self.name) if is_file(self.name) else None

    @property
    def agent(self) -> str:
        """What Harbor runs it as: its bare name, or `FILE_AGENT` for one given as a file."""
        return FILE_AGENT if is_file(self.name) else self.bare

    @property
    def version(self) -> str | None:
        """The version `name` pins, such as `0.85.1` of `pi@0.85.1`; None for none."""
        bare = self.bare
        return (self.name[len(bare) + 1 :] or None) if bare != self.name else None

    @property
    def profile(self) -> Profile:
        """How it connects to the model, by its bare name."""
        return profile_for(self.name)

    @property
    def runs_without_network(self) -> bool:
        """Whether it can run in a task with no network: its model calls leave from this
        machine, not from the trial's container."""
        return self.profile.in_process is not None

    def dial(self, where: Where, model: str, *, fill_context: bool) -> Connection:
        """Return what a trial of it dials to reach `model` at the proxy `where` is: the model
        under the provider id it routes by, and the env and kwargs that point it there. With
        `fill_context`, it is also told to leave its context uncompacted."""
        profile = self.profile
        address = where.address if profile.in_process is None else where.local
        if profile.strip_v1:
            address = address.removesuffix("/v1")
        slug = slug_of(profile)
        env = {
            **(dict(profile.env) if fill_context else {}),
            f"{slug.upper()}_BASE_URL": address,
            f"{slug.upper()}_API_KEY": where.token,
        }
        kwargs = dict(profile.kwargs)
        if profile.in_process is not None:
            kwargs |= profile.in_process(address, where.token)
        return Connection(model=f"{slug}/{model}", env=env, kwargs=kwargs, host=where.host)

    def last_call_failed(self, trial: Path) -> bool:
        """Return whether the log it kept in the trial directory `trial` says its last model
        call failed; False for a harness whose log is not read."""
        reader = self.profile.failed_last
        if reader is None:
            return False
        try:
            text = (trial / "agent" / f"{self.bare}.txt").read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            return False
        return reader(text)


def bare_name(harness: str) -> str:
    """Return the name without its version: `pi@0.85.1` is `pi`; an import path or a file stays
    whole."""
    return harness if ":" in harness or is_file(harness) else harness.partition("@")[0]


def is_file(harness: str) -> bool:
    """Return whether `harness` names a harness given as a Python file."""
    return harness.strip().endswith(".py")


def unrunnable(file: Path) -> str | None:
    """Return why the Python file at `file` cannot run as a harness, or None. The file is read
    and parsed, never run."""
    try:
        text = Path(file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        reason = error.strerror if isinstance(error, OSError) else "it is not UTF-8 text"
        return f"no harness file to read at {file}: {reason}"
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        return f"{file} is not Python: {error.msg}, at line {error.lineno}"
    if not any(isinstance(one, ast.FunctionDef) and one.name == RUN for one in tree.body):
        return f"{file} defines no `{RUN}(task, model)`, which a trial calls"
    return None


def profile_for(harness: str) -> Profile:
    """Return the profile for `harness` by its bare name, or the generic profile."""
    return PROFILES.get(bare_name(harness).strip(), Profile())


def slug_of(profile: Profile) -> str:
    """Return the provider id: the profile's `provider`, else `anthropic` or `openai` by dialect."""
    if profile.provider:
        return profile.provider
    return "anthropic" if profile.dialect == "anthropic" else "openai"
