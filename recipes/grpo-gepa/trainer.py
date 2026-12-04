"""GRPO (Shao et al., arXiv 2402.03300) on the weights, with GEPA (Agrawal et al., arXiv
2507.19457) searching the modules the agent carries, its prompt and skills, between updates, as
BetterTogether (Soylu et al., arXiv 2407.10930) alternates prompt optimization and fine-tuning.

Each step is `grpo`'s: the agent is rolled out on a batch carrying the run's modules, each
trial's advantage is its reward minus its group's mean, a group of equal rewards teaches nothing,
and the loss is importance sampling against the sampler's logprobs. A search runs before the
first step's rollout (`search_first`), before the rollout of every `search_every`-th step after
it, and after the last step's update (`search_last`). A search is `gepa`'s, through the `gepa`
library, seeded with the modules the run carries, and scores its candidates on the weights served
then: the agent is rolled out on some tasks as one job carrying a candidate, and a task scores
its mean reward. To propose a candidate, the reflector, `[models.reflector]`, is rolled out
through `[recipe] reflector_harness` at a task written for each module to rewrite (`reflect.py`).
The candidate the search finds best on its held-out tasks is carried from then on, by the
updates' rollouts and the test set's alike, and kept in the run as `modules/<when>/`.

The search starts from the modules carried, which it scores on the held-out tasks first, and
keeps the best it scores there: a search never carries modules that scored below the ones it
started from on the weights it scored them on. It needs the `gepa` extra and `modules`."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

import gepa
from gepa import EvaluationBatch
from pydantic import Field

from shipyard import Config, Group, Harness, Inadmissible, Modules, Trainer

from .reflect import reflection, rewritten

#: Where the run keeps each search's state and reflection tasks: `gepa/<when>/`.
SEARCHES = "gepa"
#: Where a search keeps the reflector's tasks, under its own folder: one folder per proposal.
REFLECTIONS = "reflections"
#: What a search after the last step's update is named, in its folders and its row's keys.
LAST = "last"

#: Waits on the run's event loop for a coroutine started from GEPA's thread.
Wait = Callable[[Coroutine[Any, Any, Any]], Any]


@dataclass(frozen=True)
class Found:
    """What one search found: the modules it keeps, and what its row says of it."""

    modules: Modules
    #: Candidates it scored on the held-out tasks, the modules it started from included.
    candidates: int
    #: Mean reward on the held-out tasks of the modules it started from, and of those it keeps.
    seed_score: float
    best_score: float
    #: Task evaluations it ran, each `search_group_size` trials, and proposals it made.
    task_evaluations: int
    reflections: int

    @property
    def changed(self) -> bool:
        """Whether it keeps other modules than it started from: ones that scored higher."""
        return self.best_score > self.seed_score


class GRPOGEPATrainer(Trainer):
    class Recipe(Trainer.Recipe):
        #: The harness the agent runs through.
        harness: Harness
        #: Trials per task in a step's rollout, whose rewards are compared with each other.
        group_size: int
        #: Trials per test task; unset, `group_size`.
        test_group_size: int | None = None
        #: The harness the reflector, `[models.reflector]`, rewrites the modules through.
        reflector_harness: Harness
        #: Search before the first step's rollout.
        search_first: bool = True
        #: Search again before every this many steps: 5 searches before steps 6, 11, 16, ...;
        #: 0 never after the first.
        search_every: int = Field(ge=0)
        #: Search after the last step's update, so the modules kept last fit the last weights.
        search_last: bool = False
        #: The most task evaluations each search may run, each `search_group_size` trials.
        budget: int = Field(ge=1)
        #: Trials per task when a search scores a candidate on it.
        search_group_size: int = Field(ge=1)
        #: How many tasks a reflection reads.
        minibatch: int = Field(ge=1)
        #: How many training tasks to hold out and score every kept candidate on, the same in
        #: every search; unset, two thirds of them, as in the paper.
        pareto: int | None = None

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        if self.state.modules is None:
            raise ValueError("GEPA searches the modules the agent carries: set `modules`")
        self.agent = self.models["agent"]
        self.agent.training = True
        self.reflector = self.models["reflector"]

    async def step(self) -> None:
        index = self.state.steps + 1  # the step under way, counted from 1
        if self.searches_before(index):
            await self.search(f"step-{index:04d}", prefix="search_", draws=index)
        groups = await self.rollout(
            self.draw(),
            model=self.agent,
            harness=self.recipe.harness,
            attempts=self.recipe.group_size,
            modules=self.state.modules,
        )
        await self.score(groups)
        await self.update(self.agent, groups)
        if self.recipe.search_last and index == self.recipe.steps:
            await self.search(LAST, prefix=f"{LAST}_search_", draws=index + 1)

    def searches_before(self, index: int) -> bool:
        """Whether a search runs before step `index`'s rollout, counted from 1."""
        if index == 1:
            return self.recipe.search_first
        every = self.recipe.search_every
        return every > 0 and (index - 1) % every == 0

    async def score(self, groups: Sequence[Group]) -> None:
        """Give each trial its reward minus its group's mean, skipping groups of equal rewards."""
        for group in groups:
            if group.reward_variance == 0:
                continue
            for trial, advantage in zip(group.graded, group.centered_rewards, strict=True):
                trial.set_advantage(advantage)

    async def search(self, when: str, *, prefix: str, draws: int) -> Found:
        """Search the modules from the ones the run carries, on the weights served now, its
        minibatches drawn with `[data] seed` plus `draws`; carry and keep the best it found as
        `modules/<when>/`, and put what it came to in the step's row, each key after `prefix`."""
        start = self.state.modules
        assert start is not None
        home = self.directory / SEARCHES / when
        found = await searched(self, start, home, seed=self.config.data.seed + draws)
        self.state.modules = found.modules
        self.keep(found.modules, when)
        self.metrics.update(
            {
                f"{prefix}{key}": value
                for key, value in (
                    ("candidates", found.candidates),
                    ("seed_score", found.seed_score),
                    ("best_score", found.best_score),
                    ("changed", found.changed),
                    ("task_evaluations", found.task_evaluations),
                    ("reflections", found.reflections),
                )
            }
        )
        return found

    async def evaluate(self, tasks: list[Path]) -> list[Group]:
        return await self.rollout(
            tasks,
            model=self.agent,
            harness=self.recipe.harness,
            attempts=self.recipe.test_group_size or self.recipe.group_size,
            modules=self.state.modules,
        )


async def searched(trainer: GRPOGEPATrainer, start: Modules, home: Path, *, seed: int) -> Found:
    """Run one GEPA search from the modules `start`, keeping its state and reflection tasks in
    `home`, its minibatches drawn with `seed`; return what it found."""
    loop = asyncio.get_running_loop()

    # GEPA calls its adapter synchronously, from the thread it runs in, while the rollouts run
    # on the run's own event loop.
    def wait(work: Coroutine[Any, Any, Any]) -> Any:
        return asyncio.run_coroutine_threadsafe(work, loop).result()

    # The same split in every search, so the tasks a search holds out stay held out.
    feedback, pareto = split(
        trainer.lender.train, trainer.recipe.pareto, seed=trainer.config.data.seed
    )
    adapter = Rollouts(trainer, start, home, wait)
    result = await asyncio.to_thread(
        gepa.optimize,
        seed_candidate=start.texts,
        trainset=feedback,
        valset=pareto,
        adapter=adapter,
        reflection_minibatch_size=trainer.recipe.minibatch,
        max_metric_calls=trainer.recipe.budget,
        run_dir=str(home),
        logger=Logged(),
        seed=seed,
    )
    scores = result.val_aggregate_scores
    return Found(
        modules=start.with_texts(result.best_candidate),  # type: ignore[arg-type]
        candidates=len(result.candidates),
        seed_score=scores[0],  # GEPA's first candidate is the one it was seeded with
        best_score=scores[result.best_idx],
        task_evaluations=result.total_metric_calls,
        reflections=adapter.proposed,
    )


class Rollouts:
    """GEPA's adapter, as `gepa`'s. A candidate's score on some tasks is a job of the agent's
    trials carrying its modules, on the weights served now; a proposal is a job of the
    reflector's, at a task per module to rewrite, which holds each trial's task, transcript,
    reward and test output."""

    def __init__(self, trainer: GRPOGEPATrainer, seed: Modules, home: Path, wait: Wait) -> None:
        self.trainer, self.seed, self.home, self.wait = trainer, seed, home, wait
        #: Proposals made so far, each a folder of reflection tasks.
        self.proposed = 0

    def evaluate(
        self, batch: list[Path], candidate: dict[str, str], capture_traces: bool = False
    ) -> EvaluationBatch:
        # GEPA pads a minibatch with tasks it already holds: each is rolled out once, and
        # scored wherever it is.
        tasks = list(dict.fromkeys(batch))
        try:
            modules = self.seed.with_texts(candidate)
        except Inadmissible as refused:
            # Not rolled out: it would fail every trial. Scoring nothing, it is never kept.
            logging.getLogger("gepa").warning("a proposal scores 0: %s", refused)
            groups = [Group(task, []) for task in tasks]
        else:
            trainer = self.trainer
            groups = self.wait(
                trainer.rollout(
                    tasks,
                    model=trainer.agent,
                    harness=trainer.recipe.harness,
                    attempts=trainer.recipe.search_group_size,
                    modules=modules,
                    purpose="search",
                )
            )
        found = {group.task: group for group in groups}
        each = [found[task] for task in batch]
        return EvaluationBatch(
            outputs=[group.rewards for group in each],
            scores=[fmean(group.rewards) if group.rewards else 0.0 for group in each],
            trajectories=each if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        records = [
            {
                "task": trial.instruction,
                "reward": trial.reward or 0.0,
                "transcript": trial.transcript,
                "tests": trial.test_output,
            }
            for group in eval_batch.trajectories or []
            for trial in group.graded
        ]
        return {name: records for name in components_to_update}

    def propose_new_texts(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        """Roll the reflector out at a task per module to rewrite, all at once, and return
        what it wrote; a module it left unwritten keeps its text."""
        self.proposed += 1
        home = self.home / REFLECTIONS / f"{self.proposed:04d}"
        tasks = {
            reflection(home / f"{at:02d}", name, candidate[name], reflective_dataset[name]): name
            for at, name in enumerate(components_to_update)
        }
        groups = self.wait(
            self.trainer.rollout(
                list(tasks),
                model=self.trainer.reflector,
                harness=self.trainer.recipe.reflector_harness,
                attempts=1,
                modules=None,
                purpose="reflection",
            )
        )
        texts = {name: candidate[name] for name in components_to_update}
        for group in groups:
            name = tasks[group.task]
            found = next((t for one in group.trials if (t := rewritten(one)) is not None), None)
            if found is None:
                logging.getLogger("gepa").warning(
                    "the reflector wrote no %s: it keeps its text", name
                )
            else:
                texts[name] = found
        return texts


class Logged:
    """GEPA's logger: its lines go to Python's logging rather than over the progress bars."""

    def log(self, message: str) -> None:
        logging.getLogger("gepa").info(message)


def split(tasks: Sequence[Path], pareto: int | None, *, seed: int) -> tuple[list[Path], list[Path]]:
    """Split the training tasks into those GEPA reflects on and those it scores every kept
    candidate on: `pareto` of them, two thirds by default, drawn with `seed`."""
    listed = sorted(tasks)
    count = len(listed) * 2 // 3 if pareto is None else pareto
    if not 0 < count < len(listed):
        raise ValueError(
            f"[recipe] pareto: hold out between 1 and {len(listed) - 1} of {len(listed)} tasks"
        )
    held = set(random.Random(seed).sample(listed, count))
    return [one for one in listed if one not in held], [one for one in listed if one in held]
