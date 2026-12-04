"""Measure a model on the test set through several harnesses, training nothing: the paper's rows.

The run takes one step, which does nothing, and evaluates after it: every test task is rolled out
`attempts` times through each harness, carrying the run's modules, on the weights
`[models.agent] from_checkpoint` names, or on the base model's. The run's evaluation row holds
their mean reward together, and `evaluations.jsonl` each harness's mean reward and graded
trials."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from pydantic import Field

from shipyard import Config, Group, Harness, Trainer


class EvaluateTrainer(Trainer):
    class Recipe(Trainer.Recipe):
        #: The harnesses the agent runs through.
        harnesses: list[Harness] = Field(min_length=1)
        #: Trials per test task and harness.
        attempts: int

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        self.agent = self.models["agent"]

    async def step(self) -> None:
        """Nothing: the run only evaluates, after its one step."""

    async def evaluate(self, tasks: list[Path]) -> list[Group]:
        """Roll the test tasks out through every harness at once. The run's row has their mean
        reward together, and `evaluations.jsonl` each harness's."""
        by_harness = await asyncio.gather(
            *(
                self.rollout(
                    tasks,
                    model=self.agent,
                    harness=harness,
                    attempts=self.recipe.attempts,
                    modules=self.state.modules,
                )
                for harness in self.recipe.harnesses
            )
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


def ran(group: Group) -> Harness | None:
    """Return the harness a group's trials ran through, or None for a group with no trial."""
    return group.trials[0].harness if group.trials else None
