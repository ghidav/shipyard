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
from itertools import cycle
from pathlib import Path
from statistics import fmean
from typing import Any

from pydantic import Field

from shipyard import Config, Group, Harness, Inadmissible, Modules, Trainer

from .reflect import failure, picked, reflection, rewritten

logger = logging.getLogger(__name__)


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
        #: The harnesses, in turn: each group goes through the next.
        self.rotation = cycle(self.recipe.harnesses)
        #: The groups the workers finished, in the order they finished, until a step takes them.
        self.finished: asyncio.Queue[Group] | None = None
        #: The tasks a rewrite is checked on, drawn as the first step starts.
        self.held: list[Path] = []
        #: The groups taken since the last round started, which the next round reads.
        self.window: list[Group] = []
        #: The round under way, and what the last one to end found, for the next step's row.
        self.round: asyncio.Task[None] | None = None
        self.found: dict[str, Any] = {}

    # The weights: dapo-async's loop, with GRPO's scoring and a clipped loss.

    async def step(self) -> None:
        """Update the weights on a batch of finished groups; every `reflect_every` steps, start a
        round of reflection on the modules beside the steps."""
        index, last = self.state.steps + 1, self.recipe.steps
        if self.finished is None:
            self.finished = self.start()
        taken, batch, stale = await self.take(self.finished)
        self.describe(taken, batch, stale)
        score(batch)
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
        self.window += taken
        if index < last and index % self.recipe.reflect_every == 0:
            self.start_round(index)
        if index == last and self.round is not None:
            await self.round  # the last step waits for a round under way
        self.metrics.update(
            self.found,
            rewrites=self.state.rewrites,
            kept=self.state.kept,
            reflecting=int(self.reflecting),
        )
        self.found = {}

    def start(self) -> asyncio.Queue[Group]:
        """Draw the held-out tasks, set the workers rolling out, and return the queue they hand
        their groups to. The draw comes first, so a run that cannot hold its tasks out stops
        before any rollout."""
        self.held = held_out(self.lender.train, self.recipe.held_out, seed=self.config.data.seed)
        # At most a batch waits, so a worker holds back while one does: that bounds the lag.
        finished: asyncio.Queue[Group] = asyncio.Queue(maxsize=self.config.data.batch_size)
        for _ in range(self.in_flight):
            self.spawn(self.work(finished))
        return finished

    @property
    def in_flight(self) -> int:
        """Groups rolling out at once: `in_flight`, else half again the groups the sandboxes
        hold."""
        held = self.config.rollout.alive // self.recipe.group_size
        return self.recipe.in_flight or max(1, held * 3 // 2)

    async def work(self, finished: asyncio.Queue[Group]) -> None:
        """Roll the next task out `group_size` times through the next harness, carrying the
        modules kept so far, as a job of its own, and hand its group over once its last trial
        ends; again."""
        while True:
            (group,) = await self.rollout(
                self.draw(1),
                model=self.agent,
                harness=next(self.rotation),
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

    def describe(self, taken: list[Group], batch: list[Group], stale: int) -> None:
        """Add to the step's row the batch's lag (before the update, which it counts), how many
        groups lagged too far, and each harness's trials and mean reward."""
        lags = [self.agent.lag(group) for group in batch]
        self.metrics.update(
            lag_mean=fmean(lags) if lags else 0.0, lag_max=max(lags, default=0), stale=stale
        )
        for harness in self.recipe.harnesses:
            rewards = [r for group in taken if ran(group) == harness for r in group.rewards]
            self.metrics[f"{harness.bare}_trials"] = len(rewards)
            self.metrics[f"{harness.bare}_reward_mean"] = fmean(rewards) if rewards else None

    # The modules: rounds of GEPA's reflection, beside the steps.

    @property
    def reflecting(self) -> bool:
        """Whether a round is under way."""
        return self.round is not None and not self.round.done()

    def start_round(self, index: int) -> None:
        """Start a round on the groups taken since the last one started, beside the steps; none
        while the last is still under way."""
        if self.reflecting:
            logger.warning("step %d: the last round of reflection is still under way", index)
            return
        window, self.window = self.window, []
        self.round = self.spawn(self.reflection_round(index, window))

    async def reflection_round(self, index: int, window: list[Group]) -> None:
        """Run a round; one that fails is logged, and the run goes on with the modules it has."""
        try:
            await self.rewrite_and_check(index, window)
        except Exception:
            logger.exception("step %d: the round of reflection failed; the modules stay", index)
            self.found = {"reflection_failed": 1}

    async def rewrite_and_check(self, index: int, window: list[Group]) -> None:
        """Have the reflector rewrite the modules from the window's failed trials, and keep the
        rewrite if the agent does better carrying it on the held-out tasks."""
        carried = self.state.modules
        assert carried is not None
        failed = self.failures(window)
        if not failed:
            logger.info("step %d: no failed trial to reflect on", index)
            return
        attempts = picked(failed, self.recipe.reflect_attempts, self.recipe.per_task)
        rewrite = await self.reflect(index, carried, attempts)
        read = summary(index, failed, attempts, rewrite)
        if rewrite.digest == carried.digest:
            self.recorded({**read, "rewrote": False})
            return
        self.state.rewrites += 1
        old, new = await asyncio.gather(self.measure(carried), self.measure(rewrite))
        kept = new > old
        if kept:
            self.state.kept += 1
            self.state.modules = rewrite
            self.keep(rewrite, f"kept-{self.state.kept:03d}")
        self.remember(index, carried, rewrite, old, new)
        self.recorded({**read, "rewrote": True, "old": old, "new": new, "kept": kept})

    def failures(self, window: list[Group]) -> list[dict[str, Any]]:
        """The window's failed trials, the newest first, as the reflector reads them; none of a
        held-out task."""
        held = set(self.held)
        return [
            failure(trial)
            for group in reversed(window)
            if group.task not in held
            for trial in group.graded
            if not trial.reward
        ]

    async def reflect(self, index: int, carried: Modules, attempts: list[Any]) -> Modules:
        """Roll the reflector out once at a task per module, each holding `attempts`, and return
        the modules as it rewrote them; a module it left unwritten, wrote over its limit, or
        wrote in a form the harness cannot carry keeps its text."""
        home = self.directory / "reflections" / f"{index:04d}"
        names = list(carried.texts)
        groups = await self.rollout(
            [
                reflection(
                    home / name,
                    name,
                    carried.texts[name],
                    attempts,
                    self.recipe.limits[name],
                    tried=self.history(name),
                )
                for name in names
            ],
            model=self.reflector,
            harness=self.recipe.reflector_harness,
            attempts=1,
            modules=None,
            purpose="reflection",
        )
        for name, group in zip(names, groups, strict=True):
            text = rewritten(group.trials[0])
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

    def history(self, name: str) -> list[dict[str, Any]]:
        """Module `name`'s earlier rewrites, the oldest first, each with what became of it."""
        return [
            {**one, "text": one["texts"][name]} for one in self.state.tried if name in one["texts"]
        ]

    async def measure(self, modules: Modules) -> float:
        """The agent's mean reward carrying `modules` on the held-out tasks, `check_attempts`
        trials of each through each harness, on the weights served as it starts; not trained on."""
        by_harness = await self.through_each_harness(
            self.held, self.recipe.check_attempts, modules, purpose="check"
        )
        rewards = [reward for groups in by_harness for group in groups for reward in group.rewards]
        return fmean(rewards) if rewards else 0.0

    def remember(
        self, index: int, carried: Modules, rewrite: Modules, old: float, new: float
    ) -> None:
        """Keep what became of a checked rewrite: in the state, for the reflectors of the rounds
        after; for the next step's row; and in the log."""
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
        self.found = {"check_old": old, "check_new": new, "check_kept": int(kept)}
        logger.info(
            "step %d: rewrite %d %s (%.3f against %.3f on the held-out tasks)",
            index,
            self.state.rewrites,
            "kept" if kept else "dropped",
            new,
            old,
        )

    def recorded(self, line: dict[str, Any]) -> None:
        """Write a round's line in `reflections.jsonl`, with the step under way as it ended."""
        with (self.directory / "reflections.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps({**line, "at": self.state.steps + 1}) + "\n")

    # The test set.

    async def evaluate(self, tasks: list[Path]) -> list[Group]:
        """Roll the test tasks out through every harness at once. The run's row has their mean
        reward together, and `evaluations.jsonl` each harness's."""
        by_harness = await self.through_each_harness(
            tasks, self.recipe.test_group_size or self.recipe.group_size, self.state.modules
        )
        groups = [group for of in by_harness for group in of]
        self.evaluated(groups)
        return groups

    def evaluated(self, groups: list[Group]) -> None:
        """Write each harness's mean reward and graded trials on the test set in
        `evaluations.jsonl`, at the step whose weights they measure."""
        line: dict[str, Any] = {"step": self.state.steps}
        for harness in self.recipe.harnesses:
            rewards = [r for group in groups if ran(group) == harness for r in group.rewards]
            line[harness.bare] = {
                "reward_mean": fmean(rewards) if rewards else None,
                "graded": len(rewards),
            }
        with (self.directory / "evaluations.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(line) + "\n")

    async def through_each_harness(
        self, tasks: list[Path], attempts: int, modules: Modules | None, purpose: str | None = None
    ) -> list[list[Group]]:
        """Roll the agent out on `tasks` through each harness at once, a job each, and return
        each harness's groups."""
        return await asyncio.gather(
            *(
                self.rollout(
                    tasks,
                    model=self.agent,
                    harness=harness,
                    attempts=attempts,
                    modules=modules,
                    purpose=purpose,
                )
                for harness in self.recipe.harnesses
            )
        )


def score(batch: Sequence[Group]) -> None:
    """GRPO's advantage: give each trial its reward minus its group's mean."""
    for group in batch:
        for trial, advantage in zip(group.graded, group.centered_rewards, strict=True):
            trial.set_advantage(advantage)


def summary(index: int, failed: list[Any], attempts: list[Any], rewrite: Modules) -> dict[str, Any]:
    """The start of a round's line: the step it started at, the failed trials it found, the
    attempts the reflector read and at how many tasks, and the characters of each module."""
    return {
        "started": index,
        "failed": len(failed),
        "read": len(attempts),
        "read_tasks": len({one["task"] for one in attempts}),
        "chars": {name: len(text) for name, text in rewrite.texts.items()},
    }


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
