"""GRPO on the weights, with rounds of GEPA's reflection (Agrawal et al., arXiv 2507.19457) on the
modules the agent carries, its prompt and skills, beside the updates.

The weights learn as in `dapo-async`'s loop, with GRPO's scoring and a clipped loss. Workers keep
`in_flight` groups rolling out, each `group_size` trials of one task through the next of
`harnesses` in turn, and hand each group over once its last trial ends. Each step takes the groups
in the order they finished until a batch's worth have rewards that differ, gives each trial its
reward minus its group's mean, and updates with `ppo`, clipped at `clip_low` below 1 and
`clip_high` above, while the next ones sample. A group more than `max_lag` updates behind is left
out, and its task goes out again.

The modules: after every `reflect_every`-th step but the last, a round starts beside the steps, so
the training does not wait for it. The reflector, `[models.reflector]`, reads at most
`reflect_attempts` of the trials that failed since the last round, the newest first and at most
`per_task` of a task, and rewrites each module in at most `limits[<its name>]` characters, shown
the earlier rounds' rewrites and what became of them (`reflect.py`). The rewrite is checked as
GEPA checks a proposal: `held_out` training tasks, drawn once with `[data] seed`, are rolled out
`check_attempts` times through each harness carrying the modules carried and carrying the
rewrite, side by side on the same weights, and it is kept only if its mean reward is higher. The
groups that start after take it. The agent still trains on the held-out tasks; the reflector never
reads an attempt at one, and the check's trials are not trained on. The last step waits for a
round under way, and a round that fails is logged and leaves the modules as they are.

The run keeps each rewrite kept as `modules/kept-<n>/`, each round's reflection tasks under
`reflections/<step>/`, and a line for each round in `reflections.jsonl`."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import Sequence
from itertools import count
from pathlib import Path
from statistics import fmean
from typing import Any

from pydantic import Field

from shipyard import Config, Group, Harness, Inadmissible, Modules, Trainer

from .reflect import failure, picked, reflection, rewritten

logger = logging.getLogger(__name__)

#: Where the run keeps each round's reflection tasks, and the line it writes for each round.
REFLECTIONS = "reflections"
ROUNDS = "reflections.jsonl"


class GRPOGEPATrainer(Trainer):
    class Recipe(Trainer.Recipe):
        #: The harnesses the agent runs through: each group takes the next one in turn.
        harnesses: list[Harness] = Field(min_length=1)
        #: Trials per task in a group, whose rewards are compared with each other.
        group_size: int
        #: Trials per test task and harness; unset, `group_size`.
        test_group_size: int | None = None
        #: Optimizer steps each update takes, on a share of the groups each.
        substeps: int
        #: How far below and above 1 a token's ratio may go before `ppo` clips it.
        clip_low: float
        clip_high: float
        #: Groups rolling out at once; unset, half again the groups `[rollout] sandboxes` holds,
        #: so the slots a group's finished trials free never wait on its last.
        in_flight: int | None = Field(default=None, ge=1)
        #: The most updates a group may lag the weights served and be trained on; unset, any.
        max_lag: int | None = Field(default=None, ge=0)
        #: The harness the reflector, `[models.reflector]`, rewrites the modules through.
        reflector_harness: Harness
        #: Steps between the starts of two rounds of reflection.
        reflect_every: int = Field(ge=1)
        #: The most failed trials a round's reflector reads, and of one task, each through
        #: another harness.
        reflect_attempts: int = Field(default=48, ge=1)
        per_task: int = Field(default=2, ge=1)
        #: The most characters each module may have, by its name; a longer rewrite is dropped.
        limits: dict[str, int]
        #: Training tasks a rewrite is checked on, which the reflector never reads.
        held_out: int = Field(ge=1)
        #: Trials of each held-out task through each harness, for each side of the check.
        check_attempts: int = Field(default=2, ge=1)

    class State(Trainer.State):
        #: Rounds that wrote a rewrite, and how many of their rewrites were kept.
        rewrites: int = 0
        kept: int = 0
        #: The rounds that wrote a rewrite, oldest first, which the reflector is shown: the step
        #: each started at, whether its rewrite was kept, its held-out scores `new` and `old`, the
        #: check's `trials` a side, and the `texts` of the modules it changed.
        tried: list[dict[str, Any]] = Field(default_factory=list)

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        carried = self.state.modules
        if carried is None:
            raise ValueError("the rounds rewrite the modules the agent carries: set `modules`")
        unlimited = sorted(set(carried.texts) - set(self.recipe.limits))
        if unlimited:
            raise ValueError(
                f"[recipe] limits: give each module its most characters: {', '.join(unlimited)} "
                "has none"
            )
        self.agent = self.models["agent"]
        self.agent.training = True
        self.reflector = self.models["reflector"]
        #: The check's tasks, drawn as the first step starts.
        self.held: list[Path] = []
        #: The groups the workers finished, in the order they finished, until a step takes them.
        self.finished: asyncio.Queue[Group] | None = None
        #: Which harness the next group goes through.
        self.turn = count()
        #: The groups taken since the last round started.
        self.window: list[Group] = []
        #: The round under way, and what the last one to end found, for the next step's row.
        self.round: asyncio.Task[None] | None = None
        self.found: dict[str, Any] = {}

    async def step(self) -> None:
        index, last = self.state.steps + 1, self.recipe.steps
        if self.finished is None:
            # Before any rollout, so a run that cannot hold its tasks out stops first.
            self.held = held_out(
                self.lender.train, self.recipe.held_out, seed=self.config.data.seed
            )
            # At most a batch waits, so a worker holds back while one does: that bounds the lag.
            self.finished = asyncio.Queue(maxsize=self.config.data.batch_size)
            for _ in range(self.in_flight):
                self.spawn(self.work(self.finished))
        taken, batch, stale = await self.take(self.finished)
        self.window.extend(taken)
        lags = [self.agent.lag(group) for group in batch]
        await self.score(batch)
        self.metrics.update(
            lag_mean=fmean(lags) if lags else 0.0, lag_max=max(lags, default=0), stale=stale
        )
        for harness in self.recipe.harnesses:
            rewards = [r for group in taken if ran(group) == harness for r in group.rewards]
            self.metrics[f"{harness.bare}_trials"] = len(rewards)
            self.metrics[f"{harness.bare}_reward_mean"] = fmean(rewards) if rewards else None
        # Every group taken goes to update, which trains the scored ones: the step's row counts
        # the groups dropped for equal rewards or lag too.
        await self.update(
            self.agent,
            taken,
            substeps=self.recipe.substeps,
            loss="ppo",
            loss_config={
                "clip_low_threshold": 1 - self.recipe.clip_low,
                "clip_high_threshold": 1 + self.recipe.clip_high,
            },
        )
        if index < last and index % self.recipe.reflect_every == 0:
            if self.round is not None and not self.round.done():
                logger.warning("step %d: the last round of reflection is still under way", index)
            else:
                window, self.window = self.window, []
                self.round = self.spawn(self.reflect_round(index, window))
        if index == last and self.round is not None and not self.round.done():
            await self.round
        self.metrics.update(self.found)
        self.found = {}
        self.metrics.update(
            rewrites=self.state.rewrites,
            kept=self.state.kept,
            reflecting=int(self.round is not None and not self.round.done()),
        )

    @property
    def in_flight(self) -> int:
        """Groups rolling out at once: `in_flight`, else half again the groups the sandboxes
        hold."""
        held = self.config.rollout.alive // self.recipe.group_size
        return self.recipe.in_flight or max(1, held * 3 // 2)

    async def work(self, finished: asyncio.Queue[Group]) -> None:
        """Roll the next task out `group_size` times through the next harness, as a job of its
        own, and hand its group over once its last trial ends; again."""
        harnesses = self.recipe.harnesses
        while True:
            (group,) = await self.rollout(
                self.draw(1),
                model=self.agent,
                harness=harnesses[next(self.turn) % len(harnesses)],
                attempts=self.recipe.group_size,
                modules=self.state.modules,
            )
            await finished.put(group)

    async def take(self, finished: asyncio.Queue[Group]) -> tuple[list[Group], list[Group], int]:
        """Take finished groups, in the order they finished, until `[data] batch_size` of them
        have rewards that differ, or a pass over the tasks' worth has been taken. Return every
        group taken, the ones to train on, and how many lagged more than `max_lag`, whose tasks
        go out again."""
        taken: list[Group] = []
        batch: list[Group] = []
        stale = 0
        while len(batch) < self.config.data.batch_size and len(taken) < len(self.lender.train):
            group = await finished.get()
            taken.append(group)
            if self.recipe.max_lag is not None and self.agent.lag(group) > self.recipe.max_lag:
                self.lender.back(group.task)
                stale += 1
            elif group.reward_variance > 0:
                batch.append(group)
        return taken, batch, stale

    async def score(self, groups: Sequence[Group]) -> None:
        """Give each trial its reward minus its group's mean, skipping groups of equal rewards."""
        for group in groups:
            if group.reward_variance == 0:
                continue
            for trial, advantage in zip(group.graded, group.centered_rewards, strict=True):
                trial.set_advantage(advantage)

    async def reflect_round(self, index: int, window: list[Group]) -> None:
        """Rewrite the modules from the window's failed trials, check the rewrite on the
        held-out tasks, and keep it if it does better. A round that fails is logged, and the run
        goes on with the modules it has."""
        try:
            await self.reflect_and_check(index, window)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("step %d: the round of reflection failed; the modules stay", index)
            self.found = {"reflection_failed": 1}

    async def reflect_and_check(self, index: int, window: list[Group]) -> None:
        carried = self.state.modules
        assert carried is not None
        held = set(self.held)
        # The newest failures first, off the held-out tasks.
        failed = [
            failure(trial)
            for group in reversed(window)
            if group.task not in held
            for trial in group.graded
            if not trial.reward
        ]
        if not failed:
            logger.info("step %d: no failed trial to reflect on", index)
            return
        attempts = picked(failed, self.recipe.reflect_attempts, self.recipe.per_task)
        rewrite = await self.reflect(index, carried, attempts)
        record: dict[str, Any] = {
            "started": index,
            "failed": len(failed),
            "read": len(attempts),
            "read_tasks": len({one["task"] for one in attempts}),
            "chars": {name: len(text) for name, text in rewrite.texts.items()},
        }
        if rewrite.digest == carried.digest:
            self.recorded({**record, "rewrote": False})
            return
        self.state.rewrites += 1
        old, new = await asyncio.gather(self.measure(carried), self.measure(rewrite))
        kept = new > old
        self.state.tried.append(
            {
                "step": index,
                "kept": kept,
                "old": old,
                "new": new,
                "trials": len(self.held) * len(self.recipe.harnesses) * self.recipe.check_attempts,
                "texts": {
                    name: text
                    for name, text in rewrite.texts.items()
                    if text != carried.texts.get(name)
                },
            }
        )
        if kept:
            self.state.kept += 1
            self.state.modules = rewrite
            self.keep(rewrite, f"kept-{self.state.kept:03d}")
        self.recorded({**record, "rewrote": True, "old": old, "new": new, "kept": kept})
        self.found = {"check_old": old, "check_new": new, "check_kept": int(kept)}
        logger.info(
            "step %d: rewrite %d %s (%.3f against %.3f on the held-out tasks)",
            index,
            self.state.rewrites,
            "kept" if kept else "dropped",
            new,
            old,
        )

    async def measure(self, modules: Modules) -> float:
        """Mean reward of the held-out tasks rolled out `check_attempts` times through each
        harness carrying `modules`, on the weights served as each call starts; not trained on."""
        found = await asyncio.gather(
            *(
                self.rollout(
                    self.held,
                    model=self.agent,
                    harness=harness,
                    attempts=self.recipe.check_attempts,
                    modules=modules,
                    purpose="check",
                )
                for harness in self.recipe.harnesses
            )
        )
        rewards = [reward for groups in found for group in groups for reward in group.rewards]
        return fmean(rewards) if rewards else 0.0

    async def reflect(self, index: int, carried: Modules, attempts: list[Any]) -> Modules:
        """Roll the reflector out at a task per module, each holding `attempts`, and return the
        modules as it rewrote them; a module it left unwritten, wrote over its limit, or wrote in
        a form the harness could not carry, keeps its text."""
        home = self.directory / REFLECTIONS / f"{index:04d}"
        tasks = {
            reflection(
                home / name,
                name,
                text,
                attempts,
                self.recipe.limits[name],
                tried=[
                    {**one, "text": one["texts"][name]}
                    for one in self.state.tried
                    if name in one["texts"]
                ],
            ): name
            for name, text in carried.texts.items()
        }
        groups = await self.rollout(
            list(tasks),
            model=self.reflector,
            harness=self.recipe.reflector_harness,
            attempts=1,
            modules=None,
            purpose="reflection",
        )
        for group in groups:
            name = tasks[group.task]
            text = next((t for one in group.trials if (t := rewritten(one)) is not None), None)
            if text is None:
                continue
            if len(text) > self.recipe.limits[name]:
                logger.warning("the reflector's %s is over its limit: it keeps its text", name)
                continue
            try:
                carried = carried.with_texts({name: text})
            except Inadmissible as refused:
                logger.warning("the reflector's %s is not kept: %s", name, refused)
        return carried

    def recorded(self, record: dict[str, Any]) -> None:
        """Write a round's line, with the step under way as it ended."""
        line = {**record, "at": self.state.steps + 1}
        with (self.directory / ROUNDS).open("a", encoding="utf-8") as out:
            out.write(json.dumps(line) + "\n")

    async def evaluate(self, tasks: list[Path]) -> list[Group]:
        """Roll the test tasks out through every harness at once, and add each harness's mean
        reward to the row."""
        attempts = self.recipe.test_group_size or self.recipe.group_size
        found = await asyncio.gather(
            *(
                self.rollout(
                    tasks,
                    model=self.agent,
                    harness=harness,
                    attempts=attempts,
                    modules=self.state.modules,
                )
                for harness in self.recipe.harnesses
            )
        )
        for harness, groups in zip(self.recipe.harnesses, found, strict=True):
            rewards = [reward for group in groups for reward in group.rewards]
            self.metrics[f"eval_{harness.bare}_reward_mean"] = fmean(rewards) if rewards else None
            self.metrics[f"eval_{harness.bare}_graded"] = len(rewards)
        return [group for groups in found for group in groups]


def ran(group: Group) -> Harness | None:
    """Return the harness a group's trials ran through, or None for a group with no trial."""
    return group.trials[0].harness if group.trials else None


def held_out(tasks: Sequence[Path], size: int, *, seed: int) -> list[Path]:
    """Return `size` of the training `tasks`, drawn with `seed`: the same in a run and the runs
    that go on from it."""
    listed = sorted(tasks)
    if not size < len(listed):
        raise ValueError(f"[recipe] held_out: hold out fewer than the {len(listed)} tasks")
    return random.Random(seed).sample(listed, size)
