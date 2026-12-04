"""The rules the proxy checks a run's tool calls against. A rule is defined in a `rules.toml`,
as a `[[rule]]` table: the task's, beside its `task.toml`; the run's, beside `run.toml`; or
shipyard's own. The run picks rules by name in `[proxy] rules`, and each trial is opened with
the definition its task gives, else the run's, else shipyard's: a rule only some tasks define
checks only their trials."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from harness_proxy.rules import KEY_ENV, Rule
from shipyard.config import ConfigError

if TYPE_CHECKING:
    from shipyard.config import Config

#: The file rules are defined in.
RULES_FILE = "rules.toml"
#: Shipyard's own rules, which any run may pick.
BUILT_IN = Path(__file__).resolve().parents[1] / RULES_FILE


def rules_for(task: Path, config: Config) -> tuple[Rule, ...]:
    """Return the rules `[proxy] rules` picks for a trial of `task`, in the order it names them,
    each as the task defines it, else the run, else shipyard; none it defines nowhere. Raise
    `ValueError` for a `rules.toml` that does not read as rules."""
    names = config.proxy.rules
    if not names:
        return ()
    found = {**defined(BUILT_IN), **defined(config.origin / RULES_FILE)}
    found.update(defined(Path(task) / RULES_FILE))
    return tuple(found[one] for one in names if one in found)


def check_rules(config: Config, tasks: Iterable[Path]) -> None:
    """Raise `ConfigError`, before anything opens, for a `rules.toml` that does not read as
    rules, a rule `[proxy] rules` picks that no file defines, and a rule that asks a question
    with no `rules_model` to answer it, or no OpenRouter key here for it."""
    names = config.proxy.rules
    if not names:
        return
    problems: list[str] = []
    seen: set[str] = set()
    asking: set[str] = set()
    files = [BUILT_IN, config.origin / RULES_FILE, *(Path(one) / RULES_FILE for one in tasks)]
    for file in files:
        try:
            rules = defined(file)
        except ValueError as refused:
            problems.append(str(refused))
            continue
        for one in names:
            if one in rules:
                seen.add(one)
                if rules[one].ask is not None:
                    asking.add(one)
    missing = [one for one in names if one not in seen]
    if missing:
        problems.append(
            f"[proxy] rules: {', '.join(missing)} is defined in no {RULES_FILE}: not a task's, "
            f"not {config.origin / RULES_FILE}, not shipyard's own"
        )
    if asking and not config.proxy.rules_model:
        problems.append(
            f"[proxy] rules_model: {', '.join(sorted(asking))} asks a question, and no "
            "decision model is named to answer it, such as perplexity/pplx-decider-v1.2"
        )
    elif asking and not os.environ.get(KEY_ENV):
        problems.append(
            f"[proxy] rules_model: {', '.join(sorted(asking))} asks a question, which "
            f"{config.proxy.rules_model} answers through OpenRouter, and {KEY_ENV} is not set: "
            "put it in .env, or export it"
        )
    if problems:
        raise ConfigError(problems)


def defined(file: Path) -> dict[str, Rule]:
    """Return the rules `file` defines, by name; none when there is no such file. A file is
    read again only once it changes. Raise `ValueError` for one that does not read as rules."""
    file = Path(file).resolve()
    try:
        changed = file.stat().st_mtime_ns
    except OSError:
        return {}
    return _read(file, changed)


@cache
def _read(file: Path, changed: int) -> dict[str, Rule]:
    try:
        raw = tomllib.loads(file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"{file} does not read as TOML: {error}") from error
    foreign = sorted(set(raw) - {"rule"})
    if foreign:
        raise ValueError(f"{file}: names {foreign}; a rules file holds [[rule]] tables alone")
    given = raw.get("rule", [])
    if not isinstance(given, list):
        raise ValueError(f"{file}: rule is a [[rule]] table for each rule")
    found: dict[str, Rule] = {}
    for one in given:
        try:
            rule = Rule.of(one)
        except ValueError as refused:
            raise ValueError(f"{file}: {refused}") from None
        if rule.name in found:
            raise ValueError(f"{file}: two rules are named {rule.name}")
        found[rule.name] = rule
    return found
