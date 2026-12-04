"""Clipped GRPO with the rollouts overlapping the updates, through several harnesses: the paper's
RL arm.

The loop is `dapo-async`'s, with GRPO's scoring. Workers keep `in_flight` groups rolling out,
each `group_size` trials of one task through the next of `harnesses` in turn, and hand each group
over once its last trial ends. Each step takes the groups in the order they finished until a
batch's worth have rewards that differ, gives each trial its reward minus its group's mean, so it
is compared only with trials of the same task through the same harness, and updates with `ppo`,
clipped at `clip_low` below 1 and `clip_high` above, while the next ones sample. No reward is
shaped. Each call takes the weights published last when it starts, so a group may straddle an
update: one more than `max_lag` updates behind is left out, and its task goes out again."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from itertools import cycle
from pathlib import Path
from statistics import fmean
from typing import Any

from pydantic import Field

from shipyard import Config, Group, Harness, Modules, Trainer


class GRPOAsyncTrainer(Trainer):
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

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        self.agent = self.models["agent"]
        self.agent.training = True
        #: The harnesses, in turn: each group goes through the next.
        self.rotation = cycle(self.recipe.harnesses)
        #: The groups the workers finished, in the order they finished, until a step takes them.
        self.finished: asyncio.Queue[Group] | None = None

    async def step(self) -> None:
        """Update the weights on a batch of finished groups."""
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

    def start(self) -> asyncio.Queue[Group]:
        """Set the workers rolling out, and return the queue they hand their groups to."""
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
        """Roll the next task out `group_size` times through the next harness, as a job of its
        own, and hand its group over once its last trial ends; again."""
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
        self, tasks: list[Path], attempts: int, modules: Modules | None
    ) -> list[list[Group]]:
        """Roll the agent out on `tasks` through each harness at once, a job each, and return
        each harness's groups."""
        return await asyncio.gather(
            *(
                self.rollout(
                    tasks, model=self.agent, harness=harness, attempts=attempts, modules=modules
                )
                for harness in self.recipe.harnesses
            )
        )


def score(batch: Sequence[Group]) -> None:
    """GRPO's advantage: give each trial its reward minus its group's mean."""
    for group in batch:
        for trial, advantage in zip(group.graded, group.centered_rewards, strict=True):
            trial.set_advantage(advantage)


def ran(group: Group) -> Harness | None:
    """Return the harness a group's trials ran through, or None for a group with no trial."""
    return group.trials[0].harness if group.trials else None
