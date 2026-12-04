"""GEPA (Agrawal et al., arXiv 2507.19457) through several harnesses, with a wide reflection: the
paper's GEPA arm. A search over the modules the agent carries, its prompt and skills, that takes
no gradient step, through the `gepa` library; it needs the `gepa` extra and `[recipe] steps = 1`.

`gepa.optimize` runs the search. Each time it scores a candidate on some tasks, the agent is
rolled out on them through every harness at once, a job each, carrying the candidate's modules,
and a task scores its mean reward over all of them: one set of modules has to serve every
harness. `pareto` training tasks are held out, and every proposal is scored on them: GEPA's test
of a proposal on the minibatch its reflector just read always passes here, as those few tasks
tell little about others.

A proposal rewrites every module. Its reflector, `[models.reflector]`, is rolled out through
`reflector_harness` at a task written for each module (`reflect.py`): it reads at most
`reflect_attempts` of the failed attempts the candidate has had so far off the held-out tasks,
the newest first and at most `per_task` of a task, each through another harness, and rewrites
the module in at most `limits[<its name>]` characters; a longer one is thrown away, and the
module keeps its text. The best candidate is kept in the run as `modules/best/`, and every job
after the search carries it, the test set's included."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import Coroutine, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import gepa
from gepa import EvaluationBatch
from pydantic import Field

from shipyard import Config, Group, Harness, Inadmissible, Modules, Trainer

from .reflect import failure, picked, reflection, rewritten

logger = logging.getLogger("gepa")


class GEPAWideTrainer(Trainer):
    class Recipe(Trainer.Recipe):
        #: The harnesses the agent runs through, and its trials per task through each.
        harnesses: list[Harness] = Field(min_length=1)
        group_size: int
        #: The harness the reflector, `[models.reflector]`, rewrites the modules through.
        reflector_harness: Harness
        #: The most task evaluations the search may run, each `group_size` trials a harness.
        budget: int
        #: How many tasks a candidate is scored on before it is proposed from.
        minibatch: int
        #: How many training tasks to hold out and score every proposal on; unset, two thirds
        #: of them, as in the paper.
        pareto: int | None = None
        #: The most characters each module may have, by its name.
        limits: dict[str, int]
        #: The most failed attempts a reflection reads, and the most of one task.
        reflect_attempts: int = Field(ge=1)
        per_task: int = Field(default=2, ge=1)

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        carried = self.state.modules
        if carried is None:
            raise ValueError("GEPA searches the modules the agent carries: set `modules`")
        unlimited = sorted(set(carried.texts) - set(self.recipe.limits))
        if unlimited:
            raise ValueError(
                f"[recipe] limits: give each module its most characters: {', '.join(unlimited)} "
                "has none"
            )
        # A search: the proxy serves the agent as it is, and no training client opens.
        self.agent = self.models["agent"]
        self.reflector = self.models["reflector"]

    async def step(self) -> None:
        """Run GEPA's search to its budget, and carry the best candidate from then on."""
        seed = self.state.modules
        assert seed is not None
        feedback, pareto = split(self.lender.train, self.recipe.pareto, seed=self.config.data.seed)
        adapter = Adapter(self, seed, held=pareto)
        # GEPA is synchronous: it runs in a thread of its own, and its adapter waits on this
        # loop for the rollouts.
        result = await asyncio.to_thread(
            gepa.optimize,
            seed_candidate=seed.texts,
            trainset=feedback,
            valset=pareto,
            adapter=adapter,
            reflection_minibatch_size=self.recipe.minibatch,
            max_metric_calls=self.recipe.budget,
            module_selector="all",
            acceptance_criterion=Always(),
            run_dir=str(self.directory / "gepa"),
            logger=Logged(),
            seed=self.config.data.seed,
        )
        at = result.best_idx
        best = seed.with_texts(result.candidates[at])
        self.keep(best, "best")
        self.state.modules = best
        self.metrics.update(
            candidates=len(result.candidates),
            best_score=result.val_aggregate_scores[at],
            task_evaluations=result.total_metric_calls,
            reflections=adapter.proposed,
        )

    async def through(
        self, tasks: list[Path], modules: Modules | None, purpose: str | None = None
    ) -> list[Group]:
        """Roll `tasks` out `group_size` times through every harness at once, a job each,
        carrying `modules`, and return the groups, a harness's after the one before's."""
        by_harness = await asyncio.gather(
            *(
                self.rollout(
                    tasks,
                    model=self.agent,
                    harness=harness,
                    attempts=self.recipe.group_size,
                    modules=modules,
                    purpose=purpose,
                )
                for harness in self.recipe.harnesses
            )
        )
        return [group for groups in by_harness for group in groups]

    async def evaluate(self, tasks: list[Path]) -> list[Group]:
        """Roll the test tasks out through every harness at once. The run's row has their mean
        reward together, and `evaluations.jsonl` each harness's."""
        groups = await self.through(tasks, self.state.modules)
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


class Adapter:
    """GEPA's adapter, which it calls from its own thread: how a candidate is scored, what the
    reflector reads, and how it proposes a rewrite."""

    def __init__(self, trainer: GEPAWideTrainer, seed: Modules, held: Sequence[Path]) -> None:
        self.trainer, self.seed = trainer, seed
        #: The run's event loop, which the rollouts run on.
        self.loop = asyncio.get_running_loop()
        #: The held-out tasks, whose attempts no reflection reads.
        self.held = set(held)
        #: Each candidate's failed attempts so far off the held-out tasks, the newest first.
        self.failed: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = {}
        #: Proposals made so far, each a folder of reflection tasks.
        self.proposed = 0

    def wait(self, work: Coroutine[Any, Any, Any]) -> Any:
        """Run `work` on the run's loop, from GEPA's thread, and wait for what it returns."""
        return asyncio.run_coroutine_threadsafe(work, self.loop).result()

    def evaluate(
        self, batch: list[Path], candidate: dict[str, str], capture_traces: bool = False
    ) -> EvaluationBatch:
        """Score `candidate` on the tasks in `batch`: roll the agent out on them through every
        harness carrying its modules, and score each task its mean reward over all of them. Keep
        the candidate's failures off the held-out tasks, for its reflections."""
        # GEPA pads a minibatch with tasks it already holds: each is rolled out once, and
        # scored wherever it is.
        tasks = list(dict.fromkeys(batch))
        try:
            modules = self.seed.with_texts(candidate)
        except Inadmissible as refused:
            # Not rolled out: it would fail every trial. Scoring nothing, it is never kept.
            logger.warning("a proposal scores 0: %s", refused)
            groups = [Group(task, []) for task in tasks]
        else:
            groups = self.wait(self.trainer.through(tasks, modules, "search"))
        by_task: dict[Path, list[Group]] = {task: [] for task in tasks}
        for group in groups:
            by_task[group.task].append(group)
        each = [by_task[task] for task in batch]
        failed = [
            failure(trial)
            for one in each
            for group in one
            if group.task not in self.held
            for trial in group.graded
            if not trial.reward
        ]
        key = tuple(sorted(candidate.items()))
        self.failed[key] = failed + self.failed.get(key, [])
        rewards = [[reward for group in one for reward in group.rewards] for one in each]
        return EvaluationBatch(
            outputs=rewards,
            scores=[fmean(one) if one else 0.0 for one in rewards],
            trajectories=each if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Return what the reflector reads for each module: the candidate's failures so far, as
        `picked` chooses them for breadth."""
        recipe = self.trainer.recipe
        records = picked(
            self.failed.get(tuple(sorted(candidate.items())), []),
            recipe.reflect_attempts,
            recipe.per_task,
        )
        return {name: records for name in components_to_update}

    def propose_new_texts(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        """Roll the reflector out once at a task per module, all at once, and return what it
        wrote; a module it left unwritten, or wrote over its limit, keeps its text."""
        self.proposed += 1
        limits = self.trainer.recipe.limits
        home = self.trainer.directory / "gepa" / "reflections" / f"{self.proposed:04d}"
        groups = self.wait(
            self.trainer.rollout(
                [
                    reflection(
                        home / f"{at:02d}",
                        name,
                        candidate[name],
                        reflective_dataset[name],
                        limits[name],
                    )
                    for at, name in enumerate(components_to_update)
                ],
                model=self.trainer.reflector,
                harness=self.trainer.recipe.reflector_harness,
                attempts=1,
                modules=None,
                purpose="reflection",
            )
        )
        texts = {}
        for name, group in zip(components_to_update, groups, strict=True):
            text = rewritten(group.trials[0])
            if text is None:
                logger.warning(
                    "the reflector wrote no %s within its limit: it keeps its text", name
                )
                text = candidate[name]
            texts[name] = text
        return texts


class Always:
    """GEPA's test of a proposal on its minibatch: every one goes on to the held-out tasks."""

    def should_accept(self, proposal: Any, state: Any) -> bool:
        return True


class Logged:
    """GEPA's logger: its lines go to Python's logging rather than over the progress bars."""

    def log(self, message: str) -> None:
        logger.info(message)


def ran(group: Group) -> Harness | None:
    """Return the harness a group's trials ran through, or None for a group with no trial."""
    return group.trials[0].harness if group.trials else None


def split(tasks: Sequence[Path], pareto: int | None, *, seed: int) -> tuple[list[Path], list[Path]]:
    """Split the training tasks into those GEPA reflects on and those it scores every proposal
    on: `pareto` of them, two thirds by default, drawn with `seed`."""
    listed = sorted(tasks)
    count = len(listed) * 2 // 3 if pareto is None else pareto
    if not 0 < count < len(listed):
        raise ValueError(
            f"[recipe] pareto: hold out between 1 and {len(listed) - 1} of {len(listed)} tasks"
        )
    held = set(random.Random(seed).sample(listed, count))
    return [one for one in listed if one not in held], [one for one in listed if one in held]
