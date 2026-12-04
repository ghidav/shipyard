"""Tests for `shipyard`: the primitives, the shipped recipes, and the run around them (its checks,
checkpoints, resuming, evaluation, costs, the CLI)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from proxies import MODEL, made
from shipyard import Config, Group, Trainer, Trial, load
from shipyard.cli import app
from shipyard.config import ConfigError
from shipyard.jobs.harnesses import Harness
from shipyard.jobs.modules import PROMPT
from shipyard.model import Missing
from shipyard.models.backends import connect
from shipyard.models.endpoints import NothingServed
from shipyard.run import files
from shipyard.run.checkpoint import Checkpoint, found
from shipyard.run.costs import Costs
from shipyard.run.data import Lender, tasks
from shipyard.run.directory import (
    continued,
    open_run,
    reopened,
    resumed,
    running,
    trainer_class,
    trainer_in,
)
from tests.fakes import (
    INPUT_TOKENS,
    SEQUENCE_TOKENS,
    START,
    Alternating,
    FakeProxy,
    FakeTrials,
    Harbor,
    Spread,
    dataset,
    write_result,
)
from tests.runs import GRPO, GRPO_FILE, ONE_STEP, rows, run_toml, train
from tests.service import FakeService, FakeTrainingClient, FlatAnchor, capable

RECIPES = Path(__file__).parents[1] / "recipes"
OPD_FILE = RECIPES / "opd" / "trainer.py"
#: DAPO's own `[recipe]` keys, at the paper's values.
DAPO = (
    "substeps = 16",
    "clip_low = 0.2",
    "clip_high = 0.28",
    "overlong_penalty = 0.5",
    "overlong_buffer = 0.2",
)
#: Leaves `[recipe]` the base trainer's keys alone, for a recipe that declares none of its own.
PLAIN = {'harness = "pi@0.85.1"\n': "", "group_size = 2\n": ""}
#: A model the fake Tinker serves beside the agent's, for sampling alone, and one it trains.
TEACHER, CRITIC = "Qwen/Qwen3-32B", "Qwen/Qwen3-4B"


def _table(role: str, *keys: str) -> dict[str, str]:
    """Return the replacement that adds a `[models.<role>]` table holding `keys` to a config."""
    held = "".join(f"{one}\n" for one in keys)
    return {"[data]": f"[models.{role}]\n{held}\n[data]"}


async def _refused(
    fakes: tuple[FakeProxy, FakeService], home: Path, made_by: type[Trainer], match: str
) -> None:
    """Train `home` with `made_by`, which the run refuses with `match` before a model or the
    proxy opens."""
    proxy, service = fakes
    with pytest.raises(ValueError, match=match):
        await train(home, Path("runs"), made_by)
    assert service.calls == [] and proxy.placed == [], "nothing opened"


def _advantages(service: FakeService) -> list[float]:
    trained = [d for d in service.client.sent if "advantages" in d.loss_fn_inputs]
    return sorted(
        {round(a, 4) for d in trained for a in d.loss_fn_inputs["advantages"].tolist() if a}
    )


def _old(service: FakeService) -> list[set[float]]:
    """Return, for each sequence a training pass read, the logprobs its ratio was taken against."""
    trained = [d for d in service.client.sent if "advantages" in d.loss_fn_inputs]
    return [{round(a, 4) for a in d.loss_fn_inputs["logprobs"].tolist() if a} for d in trained]


def _forwards(service: FakeService) -> list[list[int]]:
    return [c[1] for c in service.client.calls if c[0] == "forward"]


async def test_the_grpo_recipe_draws_rolls_out_scores_and_updates(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    proxy, service = fakes
    harbor(Alternating())
    directory = await train(run_toml(tmp_path), tmp_path / "runs")
    client = service.client
    assert service.calls == [("lora", MODEL, 32)]
    # No reference pass: the sampler's logprobs are the old policy's. Then the pass and the
    # optimizer step.
    steps = [c[0] for c in client.calls if c[0] in ("forward", "forward_backward", "optim_step")]
    assert steps == ["forward_backward", "optim_step"] * 2
    assert _old(service) == [{-0.5}] * 8, "the sampler's logprobs, as the proxy recorded them"
    assert _advantages(service) == [-0.5, 0.5], "each reward less its group's mean"
    assert proxy.weights == [START] * 4 + ["tinker://fake/sampler_weights/sample-1"] * 4, (
        "each step's trials sample the weights the step before it published"
    )
    for row in rows(directory):
        assert row["trained"] is True and (row["groups"], row["trials"]) == (2, 4)
        assert (row["uniform"], row["sequences"]) == (0, 4)
        assert row["train_tokens"] == 4 * INPUT_TOKENS and row["loss"] == "importance_sampling"
        assert row["kl_v1"] == pytest.approx(-0.2, abs=1e-5), (
            "the sampler's -0.5, the trainer's -0.3"
        )
    saved = list(files.read(directory / files.CHECKPOINTS))
    assert [(c["tag"], c["step"], c["training_state"]) for c in saved] == [
        ("step-1", 1, {"agent": "tinker://fake/weights/step-1"}),
        ("step-2", 2, {"agent": "tinker://fake/weights/step-2"}),
        ("final", 2, {"agent": "tinker://fake/weights/final"}),
    ], "each trained model's weights, by its role"
    assert [c["state"] for c in saved] == [
        f"{files.STATES}/step-1.json",
        f"{files.STATES}/step-2.json",
        f"{files.STATES}/step-2.json",
    ], "final is the state after the last step, with weights of its own"
    states = [files.read_json(directory / c["state"]) for c in saved]
    assert [(s["steps"], s["updates"], s["lender"]["place"]) for s in states] == [
        (1, {"agent": 1}, 2),
        (2, {"agent": 2}, 4),
        (2, {"agent": 2}, 4),
    ], "two tasks drawn a step"
    assert not any(s["lender"]["out"] for s in states), "each step's groups completed"
    assert [row["step"] for row in rows(directory)] == [1, 2], "a step's row, counted from 1"
    jobs = list(files.read(directory / files.JOBS))
    assert [(job["step"], Path(job["dir"]).name) for job in jobs] == [
        (1, f"{directory.name}-0000"),
        (2, f"{directory.name}-0001"),
    ], "each job's row says its step and where its trials are"
    assert all(Path(job["dir"]).is_absolute() and Path(job["dir"]).is_dir() for job in jobs)
    costs = files.read_json(directory / files.COSTS)
    # Two jobs of four "go" prompts and "ok" replies, and the two training passes.
    assert costs["tokens"] == {"tinker": {MODEL: {"prefill": 16, "sample": 16, "train": 24}}}
    usage = list(files.read(directory / files.USAGE))
    assert Costs.of(usage).to_dict() == costs, "the costs are the usage ledger's totals"
    tokens = [(row["step"], row.get("job"), "train" in row) for row in usage if "provider" in row]
    assert tokens == [
        (1, f"{directory.name}-0000", False),
        (1, None, True),
        (2, f"{directory.name}-0001", False),
        (2, None, True),
    ], "each step's rollouts, by job, then its training pass"
    assert {row["role"] for row in usage} == {"agent"}
    note = files.read_json(directory / files.RUN)["process"]
    assert note["failed"] is False


async def test_a_sequence_recorded_without_logprobs_is_scored_at_the_current_weights(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    proxy, service = fakes
    proxy.default = [replace(made(), inference_logprobs=())]
    harbor(Alternating())
    await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs")
    steps = [c[0] for c in service.client.calls if c[0] in ("forward", "forward_backward")]
    assert steps == ["forward", "forward_backward"], "a reference pass for what the proxy missed"
    assert _forwards(service) == [[INPUT_TOKENS] * 4]


class Borrowing(GRPO):
    """GRPO that also trains the agent on the teacher's rollouts of each batch."""

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        self.teacher = self.models["teacher"]

    async def step(self) -> None:
        batch, groups = self.draw(), []
        for model in (self.agent, self.teacher):
            rolled = await self.rollout(
                batch,
                model=model,
                harness=self.recipe.harness,
                attempts=self.recipe.group_size,
                modules=None,
            )
            await self.score(rolled)
            groups += rolled
        await self.update(self.agent, groups)


async def test_an_update_on_another_models_groups_takes_their_ratio_at_its_own_current_weights(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    _, service = fakes
    service.client.logprob = -0.7  # the agent's own, at its current weights
    teacher = service.teachers[TEACHER] = FlatAnchor(-0.2)
    harbor(Alternating())
    home = run_toml(tmp_path, **ONE_STEP, **_table("teacher", f'model = "{TEACHER}"'))
    await train(home, tmp_path / "runs", Borrowing)
    assert _forwards(service) == [[INPUT_TOKENS] * 4], "a forward pass of the teacher's alone"
    assert _old(service) == [{-0.5}] * 4 + [{-0.7}] * 4, (
        "the agent's sequences against its sampler's logprobs, the teacher's against the "
        "agent's own, not the teacher's sampler's -0.5"
    )
    assert teacher.asked == [], "nor the teacher's scores"


class Imitating(Borrowing):
    """Trains the agent on the teacher's rollouts alone, every target token weighing 1, by
    cross-entropy."""

    async def step(self) -> None:
        groups = await self.rollout(
            self.draw(),
            model=self.teacher,
            harness=self.recipe.harness,
            attempts=self.recipe.group_size,
            modules=None,
        )
        for group in groups:
            for trial in group.graded:
                trial.set_advantage(1.0)
        await self.update(self.agent, groups, loss="cross_entropy")


async def test_an_update_whose_loss_takes_no_ratio_scores_nothing_first(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    """Cross-entropy on the teacher's rollouts: no forward pass before the training pass, and no
    drift in the row, since none of the sequences is the agent's own sample."""
    _, service = fakes
    harbor(Alternating())
    home = run_toml(tmp_path, **ONE_STEP, **_table("teacher", f'model = "{TEACHER}"'))
    directory = await train(home, tmp_path / "runs", Imitating)
    steps = [c[0] for c in service.client.calls if c[0] in ("forward", "forward_backward")]
    assert steps == ["forward_backward"], "nothing scored before the training pass"
    (row,) = rows(directory)
    assert row["trained"] and row["loss"] == "cross_entropy" and row["sequences"] == 4
    assert not {"kl_v1", "kl_v2", "entropy"} & row.keys()


async def test_a_step_with_nothing_to_teach_takes_no_gradient(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    _, service = fakes
    harbor(FakeTrials())
    directory = await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs")
    (row,) = rows(directory)
    assert row["trained"] is False and row["uniform"] == 2 and "sequences" not in row
    assert not any(c[0] in ("forward", "forward_backward") for c in service.client.calls)
    saved = [c["training_state"] for c in files.read(directory / files.CHECKPOINTS)]
    assert saved == [{}, {}], "no update, so no weights to keep: the state alone"


async def test_a_model_the_recipe_trains_with_no_learning_rate_is_refused_before_anything_opens(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService]
) -> None:
    home = run_toml(tmp_path, **ONE_STEP, **{"learning_rate = 2e-5\n": ""})
    assert load(home, GRPO.Recipe).models["agent"].learning_rate is None, (
        "a model no recipe trains leaves it out"
    )
    refused = (
        r"^\[models\.agent\] learning_rate: GRPOTrainer trains it, and its table sets no rate$"
    )
    await _refused(fakes, home, GRPO, refused)


async def test_a_test_set_the_recipe_writes_no_evaluate_for_is_refused_before_anything_opens(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService]
) -> None:
    class Untested(Trainer):
        def __init__(self, config: Config, directory: Path) -> None:
            super().__init__(config, directory)
            self.agent = self.models["agent"]

        async def step(self) -> None:
            raise AssertionError("the run takes no step")

    tested = {'train = "four"': 'train = "four"\ntest = "four"', **PLAIN}
    refused = r"^\[data\] test: Untested writes no `evaluate`, so the test set cannot be rolled out"
    await _refused(fakes, run_toml(tmp_path, **tested), Untested, refused)


async def test_a_model_table_the_recipe_never_reads_is_refused_before_anything_opens(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService]
) -> None:
    home = run_toml(tmp_path, **ONE_STEP, **_table("critic", f'model = "{TEACHER}"'))
    await _refused(fakes, home, GRPO, r"^\[models\.critic\]: GRPOTrainer never reads it")


def test_the_run_makes_a_model_of_each_table_and_reading_one_run_toml_lacks_raises_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    home = run_toml(tmp_path, **_table("teacher", f'model = "{TEACHER}"'))
    directory, config = open_run(home, root=tmp_path / "runs", trainer=OPD_FILE)
    trainer = trainer_class(directory)(config, directory)
    agent, teacher = trainer.models["agent"], trainer.models["teacher"]
    assert (agent.role, agent.name, agent.provider) == ("agent", MODEL, "tinker")
    assert (teacher.role, teacher.name) == ("teacher", TEACHER)
    assert agent.training and not teacher.training, "the recipe trains the agent alone"
    assert trainer.models.unread == [], "it read both"
    assert all(one.endpoint is None for one in trainer.models.all), "nothing bound yet"
    alone, config = open_run(run_toml(tmp_path), root=tmp_path / "runs", trainer=OPD_FILE)
    lacking = r"^run.toml has no \[models.teacher\], which the recipe reads: it names agent$"
    with pytest.raises(Missing, match=lacking):
        trainer_class(alone)(config, alone)
    assert issubclass(Missing, KeyError)


async def test_a_recipe_can_grade_the_rollouts_that_ran_out_of_time(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    harbor(FakeTrials(default={"reward": 1.0, "exception": "AgentTimeoutError"}))
    masked = await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs")
    graded = await train(run_toml(tmp_path, "grade_timeouts = true", **ONE_STEP), tmp_path / "runs")
    counted = [(row["graded"], row["masked"]) for row in (*rows(masked), *rows(graded))]
    assert counted == [(0, 4), (4, 0)], "masked by default; graded when the recipe says so"


async def test_a_job_nothing_reached_stops_the_run_before_training_and_closes_it_as_errored(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    proxy, service = fakes
    proxy.default = []  # no trial reaches the proxy, so each trial's records come back empty
    harbor(FakeTrials())
    directory, config = open_run(run_toml(tmp_path), root=tmp_path / "runs", trainer=GRPO)
    with pytest.raises(NothingServed, match="no trial reached the proxy"):
        with running(directory), GRPO(config, directory) as trainer:
            await trainer.run()
    assert not any(c[0] == "forward_backward" for c in service.client.calls)
    dead = "no trial reached the proxy; the endpoint is dead or unreachable"
    assert service.closed == [("errored", f"NothingServed: job {directory.name}-0000: {dead}")]
    assert len(list(files.read(directory / files.JOBS))) == 1, "the job's row comes first"
    assert not (directory / files.METRICS).exists()
    assert not (directory / files.CHECKPOINTS).exists(), "no final checkpoint"
    assert proxy.stopped == 1


async def test_the_opd_example_trains_every_rollout_on_the_teachers_gap(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    _, service = fakes
    teacher = service.teachers[TEACHER] = FlatAnchor(-0.2)
    harbor(FakeTrials())
    home = run_toml(tmp_path, **ONE_STEP, **_table("teacher", f'model = "{TEACHER}"'))
    directory = await train(home, tmp_path / "runs", OPD_FILE)
    assert ("sampling", TEACHER, None) in service.calls and len(teacher.asked) == 4
    assert _advantages(service) == [0.3], "equal rewards, and the teacher's gap on every token"
    (row,) = rows(directory)
    assert row["trained"] is True and row["uniform"] == 0
    assert row["teacher_kl"] == pytest.approx(-0.3, abs=1e-5)
    spent = files.read_json(directory / files.COSTS)["tokens"]["tinker"][TEACHER]
    assert spent == {"prefill": 4 * SEQUENCE_TOKENS, "sample": 4}
    usage = list(files.read(directory / files.USAGE))
    assert {row["role"] for row in usage if row.get("model") == TEACHER} == {"teacher"}


def test_a_trial_reads_its_task_what_the_agent_did_and_what_the_tests_printed(
    tmp_path: Path,
) -> None:
    task, ran = tmp_path / "task", tmp_path / "trial"
    (ran / "agent").mkdir(parents=True)
    (ran / "verifier").mkdir()
    task.mkdir()
    (task / "instruction.md").write_text("Write hello.txt.")
    (ran / "verifier" / "test-stdout.txt").write_text("1 failed")
    picture = {"type": "image", "source": {"media_type": "image/png", "path": "shot.png"}}
    steps = [
        {"step_id": 1, "source": "user", "message": "Write hello.txt."},
        {
            "step_id": 2,
            "source": "agent",
            "message": [{"type": "text", "text": "Writing it."}, picture],
            "tool_calls": [
                {"tool_call_id": "c1", "function_name": "bash", "arguments": {"cmd": "ls"}}
            ],
            "observation": {"results": [{"source_call_id": "c1", "content": "app"}]},
        },
    ]
    trajectory = {"schema_version": "ATIF-v1.6", "session_id": "s", "steps": steps}
    (ran / "agent" / "trajectory.json").write_text(json.dumps(trajectory))
    trial = Trial("job", task, Harness(name="pi"), ran)
    assert trial.instruction == "Write hello.txt." and trial.test_output == "1 failed"
    assert [one["step_id"] for one in trial.steps] == [1, 2], "as Harbor wrote them"
    assert trial.transcript == (
        "[user]\nWrite hello.txt.\n\n"
        '[agent]\nWriting it.\n[image]\n[call] bash {"cmd": "ls"}\n[result]\napp'
    )
    gone = Trial("job", tmp_path / "none", Harness(name="pi"), tmp_path / "none")
    assert (gone.instruction, gone.transcript, gone.test_output) == ("", "", "")
    assert gone.steps == []


async def test_dapo_keeps_drawing_until_a_batchs_worth_of_groups_have_spread(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    home = run_toml(tmp_path, *DAPO, **ONE_STEP)
    plan = Lender(tasks("four", root=tmp_path / "tasks"), 2, 0)
    first, second = [[one.name for one in plan.draw()] for _ in range(2)]
    harbor(Spread({first[0], *second}))
    directory = await train(home, tmp_path / "runs", RECIPES / "dapo/trainer.py")
    (row,) = rows(directory)
    assert len(row["jobs"]) == 2 and (row["groups"], row["uniform"]) == (4, 1)
    assert row["sequences"] == 6 and row["loss"] == "ppo"


def test_dapos_overlong_penalty_grows_over_the_last_share_of_the_budget_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rollout's budget is its model calls together: `overlong_budget`, or else the proxy's
    per-rollout budget, which no rollout opened yet has."""
    monkeypatch.chdir(tmp_path)
    home = run_toml(tmp_path, *DAPO, "overlong_budget = 1000")
    directory, config = open_run(home, root=tmp_path / "runs", trainer=RECIPES / "dapo/trainer.py")
    dapo = trainer_class(directory)(config, directory)
    # 0.5 at the budget, over its last fifth: from 800 tokens on.
    assert [dapo.overlong(n) for n in (800, 900, 1000, 4000)] == [0.0, -0.25, -0.5, -0.5]
    unset, config = open_run(
        run_toml(tmp_path, *DAPO), root=tmp_path / "runs", trainer=RECIPES / "dapo/trainer.py"
    )
    assert trainer_class(unset)(config, unset).overlong(10**6) == 0.0


#: The prompt the agent starts from, and the one the fake reflector rewrites any prompt to.
SEED, CAREFUL = "Solve the task.", "Be careful: check the answer, then finish."
#: Has the agent carry the modules in the config's `modules/`.
CARRIED = {"[models.agent]": 'modules = "modules"\n\n[models.agent]'}
#: The file a reflection task holds the module in, and its trial's tests keep it in.
REFLECTED = "module.md"
#: A GEPA search of the four tasks, its reflector a provider's model through `pi`.
SEARCH = ('reflector_harness = "pi"', "budget = 12", "pareto = 2", "minibatch = 2")
REFLECTOR = _table("reflector", 'model = "claude-sonnet-5-5"', 'provider = "anthropic"')


class Careful:
    """Fake trial runner. An agent's trial is rewarded 1 when the prompt delivered to it says
    "careful", and 0 otherwise. A reflector's trial, at a task that holds a module, notes the
    text it was handed and rewrites it to `answer`, which its tests keep."""

    def __init__(self, answer: str = CAREFUL) -> None:
        self.answer = answer
        self.prompts: list[str] = []
        self.handed: list[str] = []

    async def __call__(self, config: Any) -> None:
        trial = Path(config.trials_dir) / config.trial_name
        module = Path(str(config.task.path)) / "environment" / REFLECTED
        if module.is_file():
            self.handed.append(module.read_text(encoding="utf-8"))
            write_result(trial, reward=1.0, tokens=(100, 0, 10))
            (trial / "verifier").mkdir(exist_ok=True)
            (trial / "verifier" / REFLECTED).write_text(self.answer, encoding="utf-8")
            return
        template = (config.agent.kwargs or {}).get("prompt_template_path")
        said = Path(template).read_text(encoding="utf-8") if template else ""
        self.prompts.append(said)
        write_result(trial, reward=float("careful" in said.lower()))


def _seeded(home: Path) -> None:
    """Seed the modules in `home` with the prompt `SEED`."""
    (home / "modules").mkdir()
    (home / "modules" / "PROMPT.md").write_text(f"{SEED}\n", encoding="utf-8")


async def test_the_gepa_example_searches_the_prompt_and_keeps_the_best(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    pytest.importorskip("gepa")
    trials = harbor(Careful())
    home = run_toml(tmp_path, *SEARCH, **CARRIED, **ONE_STEP, **REFLECTOR)
    _seeded(home)
    directory = await train(home, tmp_path / "runs", RECIPES / "gepa/trainer.py")
    best = (directory / "modules" / "best" / "PROMPT.md").read_text(encoding="utf-8")
    assert best.strip() == CAREFUL
    assert trials.handed and SEED in trials.handed[0], "the reflector read the seed's text"
    task = directory / "gepa" / "reflections" / "0001" / "00"
    assert (task / "environment" / "attempts").is_dir() and (task / "tests" / "test.sh").is_file()
    assert any(SEED in one for one in trials.prompts), "the seed was rolled out"
    assert any("careful" in one for one in trials.prompts), "and so was its rewrite"
    jobs = list(files.read(directory / files.JOBS))
    assert {(job["purpose"], job["role"]) for job in jobs} == {
        ("search", "agent"),
        ("reflection", "reflector"),
    }
    (row,) = rows(directory)
    assert row["best_score"] == 1.0 and row["candidates"] == 2
    assert row["reflections"] == len(trials.handed)
    spent = files.read_json(directory / files.COSTS)["tokens"]
    assert spent["anthropic"]["claude-sonnet-5-5"]["sample"] == 10 * len(trials.handed)
    usage = list(files.read(directory / files.USAGE))
    asked = {one["role"] for one in usage if one.get("provider") == "anthropic"}
    assert asked == {"reflector"}, "the reflector's spend is filed under its role"
    saved = list(files.read(directory / files.CHECKPOINTS))
    assert [(c["tag"], c["training_state"]) for c in saved] == [("step-1", {}), ("final", {})], (
        "a search moves no weights, and saves the modules it found"
    )
    state = Trainer.State.model_validate(files.read_json(directory / saved[-1]["state"]))
    assert state.modules is not None and state.modules.texts[PROMPT].strip() == CAREFUL


async def test_a_gepa_proposal_that_cannot_be_delivered_scores_nothing_and_the_search_goes_on(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    pytest.importorskip("gepa")
    trials = harbor(Careful(answer=f"{CAREFUL} {{% endraw %}}"))
    home = run_toml(tmp_path, *SEARCH, **CARRIED, **ONE_STEP, **REFLECTOR)
    _seeded(home)
    directory = await train(home, tmp_path / "runs", RECIPES / "gepa/trainer.py")
    assert trials.handed, "the reflector proposed"
    assert trials.prompts and not any("careful" in one for one in trials.prompts), (
        "no proposal was rolled out"
    )
    best = (directory / "modules" / "best" / "PROMPT.md").read_text(encoding="utf-8")
    assert best.strip() == SEED


#: The shipped GRPO with GEPA recipe's trainer file.
GRPO_GEPA_FILE = RECIPES / "grpo-gepa" / "trainer.py"
#: Its searches of the four tasks, its reflector a provider's model through `pi`, before each
#: step and after the last.
SEARCHED = (
    'reflector_harness = "pi"',
    "search_every = 1",
    "search_last = true",
    "budget = 12",
    "search_group_size = 2",
    "pareto = 2",
    "minibatch = 2",
)


class CarefulSpread(Careful):
    """Fake trial runner. As `Careful`, but an agent's trial carrying a prompt that says
    "careful" scores 1, 0, 1, 0 for a task in call order, so its groups spread and GRPO learns
    from them, and one carrying any other prompt scores 0, so its groups teach nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, int] = {}

    async def __call__(self, config: Any) -> None:
        if (Path(str(config.task.path)) / "environment" / REFLECTED).is_file():
            await super().__call__(config)
            return
        template = (config.agent.kwargs or {}).get("prompt_template_path")
        said = Path(template).read_text(encoding="utf-8") if template else ""
        self.prompts.append(said)
        task = Path(str(config.task.path)).name
        self.seen[task] = self.seen.get(task, 0) + 1
        careful = "careful" in said.lower()
        reward = float(self.seen[task] % 2) if careful else 0.0
        write_result(Path(config.trials_dir) / config.trial_name, reward=reward)


async def test_grpo_with_gepa_searches_before_each_step_and_after_the_last_and_trains_on_the_best(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    pytest.importorskip("gepa")
    proxy, service = fakes
    trials = harbor(CarefulSpread())
    home = run_toml(tmp_path, *SEARCHED, **CARRIED, **REFLECTOR)
    _seeded(home)
    directory = await train(home, tmp_path / "runs", GRPO_GEPA_FILE)
    assert trials.handed and SEED in trials.handed[0], "the first search started from the seed"
    for when in ("step-0001", "step-0002", "last"):
        kept = (directory / "modules" / when / "PROMPT.md").read_text(encoding="utf-8")
        assert kept.strip() == CAREFUL, when
        assert (directory / "gepa" / when / "reflections" / "0001" / "00").is_dir(), when
    first, second = rows(directory)
    assert (first["search_seed_score"], first["search_best_score"]) == (0.0, 0.5)
    assert first["search_changed"] is True, "the first search found the careful prompt"
    assert second["search_seed_score"] == 0.5 and second["search_changed"] is False, (
        "the next starts from it, scored on the weights the first step served"
    )
    assert second["last_search_changed"] is False and "last_search_best_score" not in first
    assert first["trained"] is True and second["trained"] is True, (
        "the steps carried the careful prompt, whose groups spread: the seed's teach nothing"
    )
    assert _advantages(service) == [-0.5, 0.5]
    jobs = list(files.read(directory / files.JOBS))
    assert {(job["purpose"], job["role"]) for job in jobs} == {
        ("search", "agent"),
        ("reflection", "reflector"),
        ("training", "agent"),
    }
    carried = {job["modules"] for job in jobs if job["purpose"] == "training"}
    assert len(carried) == 1, "both steps carried the one prompt the searches kept"
    saved = list(files.read(directory / files.CHECKPOINTS))
    assert saved[-1]["tag"] == "final" and saved[-1]["training_state"] == {
        "agent": "tinker://fake/weights/final"
    }
    state = Trainer.State.model_validate(files.read_json(directory / saved[-1]["state"]))
    assert state.modules is not None and state.modules.texts[PROMPT].strip() == CAREFUL


async def test_grpo_with_gepa_can_train_first_and_search_the_trained_weights_after(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    pytest.importorskip("gepa")
    trials = harbor(CarefulSpread())
    schedule = ("search_first = false", "search_every = 0", *SEARCHED[2:])
    home = run_toml(tmp_path, SEARCHED[0], *schedule, **CARRIED, **ONE_STEP, **REFLECTOR)
    _seeded(home)
    directory = await train(home, tmp_path / "runs", GRPO_GEPA_FILE)
    (row,) = rows(directory)
    assert row["trained"] is False and row["uniform"] == 2, "the seed's groups taught nothing"
    assert "search_changed" not in row and row["last_search_changed"] is True
    assert sorted(one.name for one in (directory / "modules").iterdir()) == ["carried", "last"]
    assert SEED in trials.prompts[0], "the step rolled out the seed, before any search"


@pytest.mark.parametrize(
    ("first", "every", "searched"),
    [(True, 5, [1, 6, 11]), (False, 5, [6, 11]), (True, 0, [1]), (False, 1, list(range(2, 12)))],
)
def test_grpo_with_gepa_searches_before_the_steps_its_schedule_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: bool, every: int, searched: list[int]
) -> None:
    pytest.importorskip("gepa")
    monkeypatch.chdir(tmp_path)
    schedule = (f"search_first = {str(first).lower()}", f"search_every = {every}")
    home = run_toml(tmp_path, SEARCHED[0], *schedule, *SEARCHED[3:], **CARRIED, **REFLECTOR)
    _seeded(home)
    directory, config = open_run(home, root=tmp_path / "runs", trainer=GRPO_GEPA_FILE)
    trainer = trainer_class(directory)(config, directory)
    assert [one for one in range(1, 12) if trainer.searches_before(one)] == searched


async def test_a_run_that_stopped_goes_on_as_a_new_run_from_its_last_checkpoint(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    proxy, service = fakes
    harbor(Alternating())

    class Crashing(GRPO):
        async def step(self) -> None:
            if self.state.steps == 1:
                raise RuntimeError("the machine went away")
            await super().step()

    # The run's recipe is GRPO's file, which a resume finds again.
    origin, config = open_run(run_toml(tmp_path), root=tmp_path / "runs", trainer=GRPO_FILE)
    with pytest.raises(RuntimeError, match="went away"):
        with running(origin), Crashing(config, origin) as crashing:
            await crashing.run()
    assert files.read_json(origin / files.RUN)["process"]["failed"] is True
    written = (files.METRICS, files.CHECKPOINTS, files.USAGE, files.COSTS)
    before = {name: (origin / name).read_bytes() for name in written}

    going = resumed(origin)
    assert going is not None
    directory, config, checkpoint = going
    assert checkpoint.tag == "step-1"
    assert directory.parent == origin.parent and directory.name.startswith("four__")
    trainer = trainer_class(directory)(config, directory)
    trainer.restore(origin, checkpoint)
    with running(directory), trainer:
        await trainer.run()
    noted = files.read_json(directory / files.RUN)
    assert noted["origin"] == {"run": str(origin.resolve()), "tag": "step-1", "first": origin.name}
    assert noted["process"]["failed"] is False
    assert [one["step"] for one in rows(directory)] == [2], "its own rows, from where it went on"
    assert [c["tag"] for c in files.read(directory / files.CHECKPOINTS)] == ["step-2", "final"]
    assert {row["step"] for row in files.read(directory / files.USAGE)} == {2}, "its own costs"
    assert {name: (origin / name).read_bytes() for name in written} == before, (
        "the other is as it was"
    )
    loaded = service.client.calls.index(
        ("load_state_with_optimizer", "tinker://fake/weights/step-1")
    )
    after = [c[1] for c in service.client.calls[loaded:] if c[0] == "save_weights_for_sampler"]
    assert after[0] == "start", "the weights it loaded, saved for the proxy"
    assert proxy.weights[4:] == ["tinker://fake/sampler_weights/start"] * 4, (
        "its trials sample the weights it loaded"
    )
    sampled = [c[1] for c in service.client.calls if c[0] == "save_weights_for_sampler"]
    assert sampled == ["start", "sample-1", "start", "sample-2", "final"], "a step's is its state"


class Pair(GRPO):
    """GRPO on two models at once: the agent and a critic, each rolled out on the batch and
    updated on its own groups. It stops at step `stop`, as a machine that went away would."""

    stop: int | None = None

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        self.critic = self.models["critic"]
        self.critic.training = True

    async def step(self) -> None:
        if self.state.steps == self.stop:
            raise RuntimeError("the machine went away")
        batch = self.draw()
        for model in (self.agent, self.critic):
            groups = await self.rollout(
                batch,
                model=model,
                harness=self.recipe.harness,
                attempts=self.recipe.group_size,
                modules=None,
            )
            await self.score(groups)
            await self.update(model, groups)


async def test_two_trained_models_each_train_serve_and_save_on_their_own_and_a_resume_reopens_both(
    tmp_path: Path,
    fakes: tuple[FakeProxy, FakeService],
    harbor: Harbor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy, service = fakes
    harbor(Alternating())
    service.capabilities = capable((MODEL, True), (CRITIC, True))
    clients = {MODEL: service.client, CRITIC: FakeTrainingClient(trained=-0.3)}

    async def lora(base_model: str, rank: int = 32, user_metadata: Any = None) -> Any:
        service.calls.append(("lora", base_model, rank))
        return clients[base_model]

    monkeypatch.setattr(service, "create_lora_training_client_async", lora)
    critic = _table("critic", f'model = "{CRITIC}"', "learning_rate = 1e-5", "lora_rank = 16")
    home = run_toml(tmp_path, **critic)
    origin, config = open_run(home, root=tmp_path / "runs", trainer=Pair)
    stopping = Pair(config, origin)
    stopping.stop = 1
    with pytest.raises(RuntimeError, match="went away"):
        with running(origin), stopping:
            await stopping.run()
    assert service.calls == [("lora", MODEL, 32), ("lora", CRITIC, 16)], "a training client each"
    for client, rate in zip(clients.values(), (2e-5, 1e-5), strict=True):
        steps = [c[1].learning_rate for c in client.calls if c[0] == "optim_step"]
        assert steps == [rate], "one optimizer step each, at its model's own rate"
        assert [c[1] for c in client.calls if c[0] == "save_state"] == ["step-1"]
    sampled = "tinker://fake/sampler_weights/sample-1"
    assert proxy.weights_of("agent") == proxy.weights_of("critic") == [START] * 4
    told = {role: stopping.models[role].backend.endpoint.told for role in ("agent", "critic")}
    assert told == {"agent": sampled, "critic": sampled}, (
        "each update serves its model's new weights in its own lane"
    )
    (row,) = rows(origin)
    assert row["trained"] is True and (row["groups"], row["trials"]) == (4, 8)
    assert (row["agent_sequences"], row["critic_sequences"]) == (4, 4)
    assert (row["agent_learning_rate"], row["critic_learning_rate"]) == (2e-5, 1e-5)
    assert row["agent_loss"] == row["critic_loss"] == "importance_sampling"
    assert not {"sequences", "learning_rate", "loss"} & row.keys(), "each one's under its role"
    (saved,) = files.read(origin / files.CHECKPOINTS)
    assert saved["training_state"] == {
        "agent": "tinker://fake/weights/step-1",
        "critic": "tinker://fake/weights/step-1",
    }, "both training states, by role"

    checkpoint = found(origin)
    directory, config = open_run(home, root=tmp_path / "runs", trainer=Pair)
    trainer = Pair(config, directory)
    trainer.restore(origin, checkpoint)
    with running(directory), trainer:
        await trainer.run()
    assert service.calls[2:] == [("lora", MODEL, 32), ("lora", CRITIC, 16)]
    for client in clients.values():
        assert ("load_state_with_optimizer", "tinker://fake/weights/step-1") in client.calls, (
            "each reopened on its own training state"
        )
    assert trainer.state.updates == {"agent": 2, "critic": 2}
    final = list(files.read(directory / files.CHECKPOINTS))[-1]
    assert final["tag"] == "final" and set(final["training_state"]) == {"agent", "critic"}


#: A recipe that moves no weights: it notes the tasks it draws in its state, and carries a
#: prompt it rewrites each step. It stops at step `stop`, as a machine that went away would.
#: It is a file, so that a resume finds it again.
NOTING = r"""from shipyard import Trainer
from shipyard.jobs.modules import PROMPT, PROMPT_FILE, Module, Modules


class Noting(Trainer):
    stop = None

    class State(Trainer.State):
        seen: list[str] = []

    def __init__(self, config, directory):
        super().__init__(config, directory)
        self.agent = self.models["agent"]

    async def step(self):
        if self.state.steps == self.stop:
            raise RuntimeError("the machine went away")
        drawn = self.draw()
        for task in drawn:  # it runs no rollout, so it completes what it draws, as one would
            self.lender.complete(task)
        self.state.seen += [task.name for task in drawn]
        text = f"{self.state.steps}.\n"
        self.state.modules = Modules({PROMPT: Module(PROMPT, "prompt", {PROMPT_FILE: text})})
"""


def _noting(tmp_path: Path) -> Path:
    """Write the `Noting` recipe's trainer, and return it."""
    trainer = tmp_path / "noting" / "trainer.py"
    trainer.parent.mkdir(exist_ok=True)
    trainer.write_text(NOTING, encoding="utf-8")
    return trainer


async def test_a_run_that_moves_no_weights_saves_its_state_and_a_resume_goes_on_exactly(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService]
) -> None:
    _, service = fakes
    recipe = _noting(tmp_path)
    noting = trainer_in(recipe)
    longer = {"steps = 2": "steps = 3", **PLAIN}
    whole = await train(run_toml(tmp_path, **longer), tmp_path / "runs", recipe)

    origin, config = open_run(run_toml(tmp_path, **longer), root=tmp_path / "runs", trainer=recipe)
    stopping = noting(config, origin)
    stopping.stop = 2
    with pytest.raises(RuntimeError, match="went away"):
        with running(origin), stopping:
            await stopping.run()
    going = resumed(origin)
    assert going is not None
    directory, config, checkpoint = going
    assert checkpoint.tag == "step-2" and checkpoint.training_state == {}, "a state alone"
    trainer = noting(config, directory)
    trainer.restore(origin, checkpoint)
    assert (trainer.state.steps, trainer.state.lender.place, len(trainer.state.seen)) == (2, 4, 4)
    assert trainer.state.modules is not None and trainer.state.modules.texts[PROMPT] == "1.\n"
    with running(directory), trainer:
        await trainer.run()
    tags = [c["tag"] for c in files.read(directory / files.CHECKPOINTS)]
    assert tags == ["step-3", "final"]
    done = files.read_json(whole / files.STATES / "step-3.json")
    assert trainer.state == noting.State.model_validate(done), "as if it had never stopped"
    assert not [c for c in service.client.calls if "state" in c[0]], "nothing to save or load"
    _, step = reopened(directory, tag="step-3")
    again, _ = continued(directory, step)
    noted = files.read_json(again / files.RUN)["origin"]
    assert (noted["run"], noted["first"]) == (str(directory), origin.name), "a chain's first run"


async def test_a_run_checkpoints_every_few_steps_and_saves_weights_once_updates_moved_them(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    _, service = fakes
    harbor(FakeTrials())  # every reward 1, so no group teaches anything, and nothing updates
    every = {"steps = 2": "steps = 3", "[recipe]": "[checkpoints]\nevery = 2\n\n[recipe]"}
    directory = await train(run_toml(tmp_path, **every), tmp_path / "runs")
    saved = list(files.read(directory / files.CHECKPOINTS))
    assert [(c["tag"], c["step"], c["training_state"]) for c in saved] == [
        ("step-2", 2, {}),
        ("final", 3, {}),
    ]
    assert not [c for c in service.client.calls if c[0] == "save_state"]


def test_a_checkpoints_state_must_fit_the_recipes_and_drops_what_the_recipe_no_longer_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    noting = trainer_in(_noting(tmp_path))
    directory, config = open_run(
        run_toml(tmp_path, **PLAIN), root=tmp_path / "runs", trainer=noting
    )
    saved = directory / files.STATES / "step-1.json"
    row = Checkpoint("step-1", 1, f"{files.STATES}/step-1.json")
    files.write_json(saved, {"steps": 1, "drawn": 1, "seen": ["a", "b"], "gone": 3})
    trainer = noting(config, directory)
    with caplog.at_level("WARNING"):
        trainer.restore(directory, row)
    lender = trainer.state.lender
    assert (trainer.state.steps, lender.place, trainer.state.seen) == (1, 2, ["a", "b"]), (
        "a state saved before the lender counted batches: one batch of two"
    )
    assert "gone" in caplog.text, "a field the recipe dropped is said to be dropped"
    assert "drawn" not in caplog.text, "batches drawn become the lender's place"
    files.write_json(saved, {"steps": 1, "seen": "a, b"})
    with pytest.raises(ValueError, match="does not fit Noting.State"):
        noting(config, directory).restore(directory, row)
    with pytest.raises(ValueError, match="its state is missing or unreadable"):
        noting(config, directory).restore(
            directory, replace(row, state=f"{files.STATES}/step-9.json")
        )


def test_resuming_a_finished_run_opens_none_and_one_with_more_steps_goes_on_from_it(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    _, service = fakes
    harbor(Alternating())
    runner, runs = CliRunner(), tmp_path / "r"
    home = run_toml(tmp_path, **ONE_STEP)
    done = runner.invoke(app, ["run", str(home), str(GRPO_FILE), "--root", str(runs)])
    assert done.exit_code == 0, done.output
    (directory,) = runs.iterdir()
    calls = len(service.calls)
    again = runner.invoke(app, ["resume", str(directory)])
    assert again.exit_code == 0 and "nothing is left to run" in again.output
    assert [one.name for one in runs.iterdir()] == [directory.name] and len(service.calls) == calls
    # Given more steps, the finished run is a checkpoint like any other.
    toml = directory / files.CONFIG
    toml.write_text(toml.read_text().replace("steps = 1", "steps = 2"))
    more = runner.invoke(app, ["resume", str(directory)])
    assert more.exit_code == 0, more.output
    (other,) = [one for one in runs.iterdir() if one != directory]
    assert f"run {other.name} goes on from {directory.name} at final" in more.output
    assert [one["step"] for one in rows(other)] == [2], "the step after the one it went on from"


async def test_a_steps_row_counts_the_groups_it_passed_to_update_each_once(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    """Each rollout is one job, and a task rolled out twice is a group in each. The row counts
    the groups the step passed to update, whatever their rollout was for, and not a rollout's
    it left out."""
    harbor(Alternating())

    class Thrice(GRPO):
        async def step(self) -> None:
            batch = self.draw()
            first, probe, _ = [
                await self.rollout(
                    batch,
                    model=self.agent,
                    harness=self.recipe.harness,
                    attempts=1,
                    modules=None,
                    purpose=purpose,
                )
                for purpose in (None, "probe", None)
            ]
            await self.update(self.agent, first + probe)
            await self.update(self.agent, first)  # passed again, counted once

    directory = await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs", Thrice)
    (row,) = rows(directory)
    names = [one["job"] for one in files.read(directory / files.JOBS)]
    assert row["jobs"] == names[:2] and (row["groups"], row["trials"]) == (4, 4)
    assert "reward_spread" not in row, "a group of one trial spreads nothing"
    jobs = [one["purpose"] for one in files.read(directory / files.JOBS)]
    assert jobs == ["training", "probe", "training"]


async def test_a_step_that_updates_on_the_batch_rolled_out_the_step_before_counts_that_batch(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    """Groups outlive the step that rolled them out: a step's row counts the groups it trained
    on, not the ones that finished while it ran."""
    harbor(Alternating())

    class Behind(GRPO):
        def __init__(self, config: Config, directory: Path) -> None:
            super().__init__(config, directory)
            self.held: list[Group] = []

        async def step(self) -> None:
            rolled = await self.rollout(
                self.draw(), model=self.agent, harness=self.recipe.harness, attempts=2, modules=None
            )
            await self.score(rolled)
            if self.held:
                await self.update(self.agent, self.held)
            self.held = rolled

    directory = await train(run_toml(tmp_path), tmp_path / "runs", Behind)
    first, second = rows(directory)
    names = [one["job"] for one in files.read(directory / files.JOBS)]
    assert (first["groups"], first["jobs"], first["trained"]) == (0, [], False)
    assert (second["groups"], second["jobs"], second["trained"]) == (2, names[:1], True)


async def test_a_recipe_metric_named_like_a_row_key_is_logged_beside_it(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    harbor(Alternating())

    class Measuring(GRPO):
        async def step(self) -> None:
            await super().step()
            self.metrics.update(entropy=1.5, trials=9, own=1)

    directory = await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs", Measuring)
    (row,) = rows(directory)
    assert row["entropy"] != 1.5 and row["trials"] == 4, "the run's own keys are kept"
    assert (row["recipe_entropy"], row["recipe_trials"], row["own"]) == (1.5, 9, 1)


async def test_the_test_set_is_evaluated_every_few_steps_and_not_again_at_the_end(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    harbor(Alternating())
    with_test = {'train = "four"': 'train = "four"\ntest = "four"'}
    home = run_toml(tmp_path, "evaluate_every = 1", "test_group_size = 1", **ONE_STEP, **with_test)
    directory = await train(home, tmp_path / "runs")
    base, row, last = rows(directory)
    assert (base["step"], base["eval_tasks"], base["eval_trials"]) == (0, 4, 4), "the base"
    assert (last["step"], last["eval_tasks"], last["eval_trials"]) == (1, 4, 4), "once, not twice"
    jobs = [
        (one["purpose"], one["step"], [weights.rsplit("/", 1)[-1] for weights in one["weights"]])
        for one in files.read(directory / files.JOBS)
    ]
    assert jobs == [
        ("training", 1, ["start"]),
        ("evaluation", 1, ["start"]),
        ("evaluation", 1, ["sample-1"]),
    ], "each job under the step it ran in, and an evaluation's named by the weights it measured"
    assert row["groups"] == 2, "an evaluation's groups are not the step's"


def test_the_recipe_table_holds_the_keys_its_trainer_declares_and_every_table_is_checked(
    tmp_path: Path,
) -> None:
    class Anchored(GRPO):
        class Recipe(GRPO.Recipe):
            anchor_coef: float
            teacher: str | None = None

    loaded = load(run_toml(tmp_path, "anchor_coef = 0.01"), Anchored.Recipe)
    assert loaded.recipe.anchor_coef == 0.01 and loaded.recipe.teacher is None
    assert loaded.recipe.harness == Harness(name="pi@0.85.1"), "a harness is read by its name"
    with pytest.raises(ConfigError) as refused:
        load(run_toml(tmp_path, "anchor_cof = 0.01"), Anchored.Recipe)
    assert set(refused.value.problems) == {
        "[recipe] anchor_coef: field required",
        "[recipe] anchor_cof: unknown key",
    }
    with pytest.raises(ConfigError) as refused:
        load(run_toml(tmp_path))
    assert set(refused.value.problems) == {
        "[recipe] harness: unknown key",
        "[recipe] group_size: unknown key",
    }, "the base trainer reads no harness and no group size: a recipe declares its own"
    with pytest.raises(ConfigError) as refused:
        load(run_toml(tmp_path, **{"steps = 2\n": "", "[rollout]": "[rolout]"}), GRPO.Recipe)
    assert set(refused.value.problems) == {
        "[recipe] steps: field required",
        "[rolout]: unknown table",
    }
    # Each model is a table of its own, named by its role: Tinker serves it, unless it names a
    # provider.
    assert load(run_toml(tmp_path), GRPO.Recipe).models["agent"].provider == "tinker"
    claude = {'model = "Qwen/Qwen3-8B"': 'model = "claude-sonnet-5-5"\nprovider = "anthropic"'}
    assert load(run_toml(tmp_path, **claude), GRPO.Recipe).models["agent"].provider == "anthropic"
    with pytest.raises(ConfigError, match=r"^\[models\.agent\] weights: unknown key$"):
        load(run_toml(tmp_path, **{"lora_rank = 32": 'weights = "tinker://w"'}), GRPO.Recipe)
    # The run reads no harness log for its turns, and `train` has no older name.
    with pytest.raises(ConfigError) as refused:
        load(
            run_toml(tmp_path, **{"concurrency = 2": "check_turns = true", "train =": "dataset ="}),
            GRPO.Recipe,
        )
    assert set(refused.value.problems) == {
        "[rollout] check_turns: unknown key",
        "[data] dataset: unknown key",
        "[data] train: field required",
    }
    with pytest.raises(ConfigError, match=r"^\[data\] train: a dataset name or a list of them$"):
        load(run_toml(tmp_path, **{'train = "four"': "train = 4"}), GRPO.Recipe)


#: A run.toml as it was written before each model was a table of its own.
OLD = """[agent]
model = "Qwen/Qwen3-8B"
harness = "pi@0.85.1"

[data]
train = "four"
batch_size = 2
group_size = 2

[rollout]
renderer = "qwen3"

[recipe]
steps = 2
learning_rate = 2e-5
"""


def test_a_run_toml_from_before_the_model_tables_is_refused_naming_where_each_key_moved(
    tmp_path: Path,
) -> None:
    (tmp_path / "run.toml").write_text(OLD, encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        load(tmp_path)
    assert set(refused.value.problems) == {
        "[agent]: unknown table: it moved, to [models.<role>] tables, one per model, and its "
        "harness to a key of the recipe",
        "[models]: table required",
        "[data] group_size: unknown key: it moved, to a key of the recipe's own, under [recipe]",
        "[rollout] renderer: unknown key: it moved, to [models.<role>] renderers",
        "[recipe] learning_rate: unknown key: it moved, to a key of each [models.<role>] the "
        "recipe trains",
    }


async def test_a_model_is_used_once_the_run_binds_it_to_what_it_runs_on(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService]
) -> None:
    home = run_toml(tmp_path, **_table("teacher", f'model = "{TEACHER}"'))
    directory, config = open_run(home, root=tmp_path / "runs", trainer=OPD_FILE)
    trainer = trainer_class(directory)(config, directory)
    agent, teacher = trainer.models["agent"], trainer.models["teacher"]
    with pytest.raises(RuntimeError, match="not connected yet"):
        await agent.logprobs([])
    connected = connect(config, directory, trainer.models.all, trainer.logs.spend)
    assert [(one.model, one.trains) for one in connected.sessions] == [
        (MODEL, True),
        (TEACHER, False),
    ], "each model on Tinker opens a session of its own, the trained one's a training client"
    assert agent.endpoint is not None and teacher.endpoint is not None
    assert connected.proxy is not None and list(connected.proxy.lanes) == ["agent", "teacher"], (
        "a lane for each, named by its role"
    )
    document = teacher.endpoint.document
    assert (document["name"], document["model"]) == ("teacher", TEACHER)
    assert "weights" not in document, "its base model, until the run points it"
    with pytest.raises(RuntimeError, match="already open"):
        teacher.training = True


async def test_a_providers_agent_is_rolled_out_by_its_harness_and_never_trained(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    proxy, service = fakes
    trials = harbor(FakeTrials(default={"reward": 1.0, "tokens": (100, 40, 10)}))
    claude = {'model = "Qwen/Qwen3-8B"': 'model = "claude-sonnet-5-5"\nprovider = "anthropic"'}
    refused = r"^\[models\.agent\]: the recipe trains claude-sonnet-5-5, and anthropic serves it"
    await _refused(fakes, run_toml(tmp_path, **claude, **ONE_STEP), GRPO, refused)
    assert trials.configs == []

    class Measured(Trainer):
        def __init__(self, config: Config, directory: Path) -> None:
            super().__init__(config, directory)
            self.agent = self.models["agent"]

        async def step(self) -> None:
            groups = await self.rollout(
                self.draw(), model=self.agent, harness="pi", attempts=2, modules=None
            )
            with pytest.raises(ValueError, match="the recipe does not train it"):
                await self.update(self.agent, groups)

    home = run_toml(tmp_path, **claude, **ONE_STEP, **PLAIN)
    directory = await train(home, tmp_path / "runs", Measured)
    assert service.calls == [] and proxy.placed == [], "no Tinker session and no proxy"
    named = [one.agent.model_name for one in trials.configs]
    assert named == ["anthropic/claude-sonnet-5-5"] * 4, "the harness calls the provider"
    [job] = list(files.read(directory / files.JOBS))
    assert job["backend"] == "api" and job["graded"] == 4
    spent = files.read_json(directory / files.COSTS)["tokens"]
    assert spent == {
        "anthropic": {"claude-sonnet-5-5": {"prefill": 240, "cache": 160, "sample": 40}}
    }
    saved = list(files.read(directory / files.CHECKPOINTS))
    assert [(c["tag"], c["training_state"]) for c in saved] == [("step-1", {}), ("final", {})], (
        "no weights to save, but a state to go on from"
    )
    (row,) = rows(directory)
    assert row["trained"] is False

    class Taught(Measured):
        def __init__(self, config: Config, directory: Path) -> None:
            super().__init__(config, directory)
            self.teacher = self.models["teacher"]

    taught = {**claude, **ONE_STEP, **PLAIN, **_table("teacher", f'model = "{TEACHER}"')}
    await train(run_toml(tmp_path, **taught), tmp_path / "runs", Taught)
    assert service.calls == [("sampling", TEACHER, None)], "its own session, alone"


def test_a_recipe_folder_runs_with_the_trainer_beside_its_run_toml(tmp_path: Path) -> None:
    home, runs = run_toml(tmp_path), tmp_path / "runs"
    with pytest.raises(ValueError, match="holds no trainer.py: a recipe is its run.toml and the"):
        open_run(home, root=runs)
    (home / "trainer.py").write_bytes((RECIPES / "dapo" / "trainer.py").read_bytes())
    with pytest.raises(ConfigError, match=r"\[recipe\] clip_low: field required"):
        open_run(home, root=runs)
    assert not runs.exists(), "a refused recipe opens no run"
    beside, _ = open_run(run_toml(tmp_path, *DAPO), root=runs)
    assert trainer_class(beside).__name__ == "DAPOTrainer"
    named, _ = open_run(run_toml(tmp_path) / "run.toml", root=runs, trainer=OPD_FILE)
    assert trainer_class(named).__name__ == "OPDTrainer", "a trainer named outright wins"


async def test_a_trainer_that_writes_no_step_is_refused_as_a_file_and_as_a_class(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService]
) -> None:
    idle = tmp_path / "idle" / "trainer.py"
    idle.parent.mkdir()
    idle.write_text("from shipyard import Trainer\n\n\nclass Idle(Trainer):\n    pass\n")
    no_step = r"Idle writes no step: a recipe writes `async def step`$"
    with pytest.raises(ValueError, match=no_step):
        trainer_in(idle)
    with pytest.raises(ValueError, match=no_step):
        open_run(run_toml(tmp_path), root=tmp_path / "runs", trainer=idle)
    assert not (tmp_path / "runs").exists(), "a refused recipe opens no run"

    class Idle(Trainer):
        pass

    await _refused(fakes, run_toml(tmp_path, **PLAIN), Idle, f"^{no_step}")


def _recipe(folder: Path, bonus: float) -> Path:
    """Write a recipe folder whose trainer imports a file beside it. Return the trainer."""
    folder.mkdir(parents=True)
    (folder / "helpers.py").write_text(f"BONUS = {bonus}\n")
    (folder / "trainer.py").write_text(
        "from shipyard import Trainer\n\nfrom .helpers import BONUS\n\n\n"
        "class Helped(Trainer):\n    bonus = BONUS\n\n"
        "    async def step(self) -> None:\n        pass\n"
    )
    return folder / "trainer.py"


def test_a_recipe_imports_the_files_beside_its_trainer_each_folder_its_own(
    tmp_path: Path,
) -> None:
    one, two = _recipe(tmp_path / "one", 0.25), _recipe(tmp_path / "two", 0.5)
    assert (trainer_in(one).bonus, trainer_in(two).bonus) == (0.25, 0.5)


def test_a_run_keeps_its_recipes_place_and_a_resume_runs_the_code_as_it_is(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    trainer = _recipe(tmp_path / "recipe", 0.25)
    directory, _ = open_run(run_toml(tmp_path, **PLAIN), root=tmp_path / "runs", trainer=trainer)
    assert not (directory / files.TRAINER).exists(), "the code stays in the recipe's folder"
    assert files.read_json(directory / files.RUN)["recipe"]["trainer"] == str(trainer.resolve())
    files.append(directory / files.CHECKPOINTS, Checkpoint("step-1", 1).row())
    reopened(directory)
    assert "changed since the run started" not in caplog.text
    (trainer.parent / "helpers.py").write_text("BONUS = 0.75\n")
    reopened(directory)
    assert "changed since the run started" in caplog.text, "said, and the run goes on"
    shutil.rmtree(trainer.parent)
    with pytest.raises(ValueError, match="which is gone"):
        reopened(directory)


@pytest.mark.parametrize(
    "recipe", ["grpo", "dapo", "dapo-async", "rft-async", "opd", "gepa", "grpo-gepa"]
)
def test_each_recipes_run_toml_sets_exactly_the_keys_its_trainer_declares(
    recipe: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        made = trainer_in(RECIPES / recipe / "trainer.py")
    except ModuleNotFoundError as missing:
        pytest.skip(f"{recipe} needs {missing.name}")
    load(RECIPES / recipe, made.Recipe)
    # And names the models its trainer reads, a rate for each it trains, on a dataset at hand.
    monkeypatch.chdir(tmp_path)
    dataset(tmp_path / "tasks", "four", "a")
    config = load(RECIPES / recipe, made.Recipe, {"data.train": "four"})
    with made(config, tmp_path / "run") as trainer:
        trainer.check()


class Signalling:
    """Fake trial runner that sends this process `signum`, as `kill`, a scheduler or a closed
    terminal would, and waits as a trial in flight does."""

    def __init__(self, signum: int) -> None:
        self.signum = signum

    async def __call__(self, config: Any) -> None:
        os.kill(os.getpid(), self.signum)
        await asyncio.sleep(5)


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_run_sent_sigterm_or_sighup_unwinds_closes_what_it_opened_and_records_the_stop(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor, name: str
) -> None:
    proxy, service = fakes
    signum = getattr(signal, name)
    harbor(Signalling(signum))
    before = signal.getsignal(signum)
    stopped = CliRunner().invoke(
        app, ["run", str(run_toml(tmp_path)), str(GRPO_FILE), "--root", str(tmp_path / "r")]
    )
    assert stopped.exit_code == 130, stopped.output
    assert f"stopped: {name}" in stopped.output
    assert signal.getsignal(signum) is before, "the shell's handler is back"
    (directory,) = (tmp_path / "r").iterdir()
    note = files.read_json(directory / files.RUN)["process"]
    assert note["failed"] is True and note["error"] == f"stopped: {name}"
    assert proxy.stopped == 1, "the proxy, and its tunnel, are stopped"
    assert service.closed and service.closed[-1][0] == "interrupted"


def test_the_cli_runs_a_config_with_its_trainer_and_refuses_to_resume_with_no_checkpoint(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    harbor(Alternating())
    runner, home, runs = CliRunner(), run_toml(tmp_path, **ONE_STEP), tmp_path / "r"
    alone = runner.invoke(app, ["run", str(home), "--root", str(runs)])
    assert alone.exit_code == 1 and "holds no trainer.py" in alone.output, alone.output
    done = runner.invoke(app, ["run", str(home), str(GRPO_FILE), "--root", str(runs)])
    assert done.exit_code == 0, done.output
    (directory,) = runs.iterdir()
    assert files.read_json(directory / files.RUN)["process"]["failed"] is False
    empty = runs / "empty"
    empty.mkdir()
    (empty / files.CONFIG).write_text((directory / files.CONFIG).read_text())
    refused = runner.invoke(app, ["resume", str(empty)])
    assert refused.exit_code == 1 and "has no checkpoint 'last'" in refused.output
