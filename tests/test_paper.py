"""Tests for `paper/`: each of the paper's configs sets exactly the keys its trainer declares, and
names the models its trainer reads, on a dataset at hand; the arms that have no tests of their
own train as they should; and the task lists split the tasks as `tasks/README.md` says."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from shipyard import load
from shipyard.run.data import Lender, tasks
from shipyard.run.directory import trainer_in
from tests.fakes import FakeProxy, Harbor, Scripted, dataset
from tests.runs import ONE_STEP, rows, run_toml, train
from tests.service import FakeService
from tests.test_grpo_gepa import CAREFUL, SEED, Rounds

PAPER = Path(__file__).parents[1] / "paper"
CONFIGS = sorted([*PAPER.glob("train/*/run.toml"), *PAPER.glob("eval/*.toml")])


def test_the_paper_has_its_three_arms_and_five_rows() -> None:
    assert [str(one.relative_to(PAPER)) for one in CONFIGS] == [
        "eval/base-lora.toml",
        "eval/base-think-lora.toml",
        "eval/gepa-lora.toml",
        "eval/il-80.toml",
        "eval/rl-80.toml",
        "train/gepa/run.toml",
        "train/grpo/run.toml",
        "train/grpo-gepa/run.toml",
    ]


def test_the_task_lists_keep_the_test_tasks_out_of_training() -> None:
    listed = {
        name: (PAPER / "tasks" / f"{name}.txt").read_text(encoding="utf-8").split()
        for name in ("tmax-train", "tmax-test", "tmax-test-64")
    }
    sizes = {name: len(set(one)) for name, one in listed.items()}
    assert sizes == {"tmax-train": 199, "tmax-test": 100, "tmax-test-64": 64}
    assert all(len(one) == len(set(one)) for one in listed.values()), "each task once"
    train, test, measured = (set(one) for one in listed.values())
    assert not train & test and measured <= test


@pytest.mark.parametrize("config", CONFIGS, ids=lambda one: str(one.relative_to(PAPER)))
def test_each_paper_config_sets_exactly_the_keys_its_trainer_declares(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        made = trainer_in(config.parent / "trainer.py")
    except ModuleNotFoundError as missing:
        pytest.skip(f"{config.parent.name} needs {missing.name}")
    load(config, made.Recipe)
    monkeypatch.chdir(tmp_path)
    dataset(tmp_path / "tasks", "four", "a")
    loaded = load(config, made.Recipe, {"data.train": "four", "data.test": "four"})
    assert loaded.modules is not None, "every row and arm carries modules"
    with made(loaded, tmp_path / "run") as trainer:
        trainer.check()


GRPO_ARM = PAPER / "train" / "grpo" / "trainer.py"
GEPA_ARM = PAPER / "train" / "gepa" / "trainer.py"
#: The arms' harnesses and modules, in the tests' config.
HARNESSES = {'harness = "pi@0.85.1"': 'harnesses = ["pi@0.85.1"]'}
MODULES = {"[models.agent]": 'modules = "modules"\n\n[models.agent]'}
REFLECTOR = {
    "[data]": '[models.reflector]\nmodel = "claude-sonnet-5-5"\nprovider = "anthropic"\n\n[data]'
}


def advantages(service: FakeService) -> list[float]:
    """The advantages the updates sent, at every token that has one, in order."""
    return sorted(
        value
        for one in service.client.sent
        if "advantages" in one.loss_fn_inputs
        for value in one.loss_fn_inputs["advantages"].tolist()
        if value
    )


async def test_the_rl_arm_trains_each_trial_on_its_reward_less_its_groups_mean(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    """One worker hands two groups over, each a solved and a failed trial: GRPO's advantage is
    the reward less the group's mean, not scaled by its spread, at every sampled token."""
    _, service = fakes
    keys = ("substeps = 1", "clip_low = 0.2", "clip_high = 0.28", "in_flight = 1")
    home = run_toml(tmp_path, *keys, **ONE_STEP, **HARNESSES)
    lender = Lender(tasks("four", root=tmp_path / "tasks"), 2, 0)
    first, second = (lender.draw(1)[0].name for _ in range(2))
    harbor(Scripted({first: [1.0, 0.0], second: [1.0, 0.0]}))
    directory = await train(home, tmp_path / "runs", GRPO_ARM)
    assert advantages(service) == pytest.approx([-0.5] * 4 + [0.5] * 4, abs=1e-4)
    (row,) = rows(directory)
    assert row["trained"] and row["loss"] == "ppo"
    assert (row["groups"], row["pi_trials"], row["pi_reward_mean"]) == (2, 4, 0.5)


async def test_the_gepa_arm_keeps_a_rewrite_that_does_better_on_the_held_out_tasks(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    """One proposal: the reflector reads the seed's failures off the held-out task and writes
    a careful prompt, which scores 0.75 there against the seed's 0.5, and is kept as best."""
    pytest.importorskip("gepa")
    trials = harbor(Rounds(CAREFUL))
    keys = (
        'reflector_harness = "pi"',
        "budget = 6",
        "minibatch = 2",
        "pareto = 1",
        "limits = { prompt = 200 }",
        "reflect_attempts = 8",
    )
    home = run_toml(
        tmp_path, *keys, **{"steps = 2": "steps = 1"}, **HARNESSES, **MODULES, **REFLECTOR
    )
    (home / "modules").mkdir()
    (home / "modules" / "PROMPT.md").write_text(f"{SEED}\n", encoding="utf-8")
    directory = await train(home, tmp_path / "runs", GEPA_ARM)
    best = (directory / "modules" / "best" / "PROMPT.md").read_text(encoding="utf-8")
    assert best.strip() == CAREFUL
    (row,) = rows(directory)
    assert (row["candidates"], row["reflections"], row["best_score"]) == (2, 1, 0.75)
    arm = importlib.import_module(trainer_in(GEPA_ARM).__module__)
    _, held = arm.split(tasks("four", root=tmp_path / "tasks"), 1, seed=0)
    (task,) = trials.handed
    index = (task / "environment" / "attempts" / "INDEX.md").read_text(encoding="utf-8")
    read = {line.split(" | ")[1] for line in index.splitlines() if ".md | " in line}
    assert read and read.isdisjoint(one.name for one in held)


async def test_a_row_trains_nothing_and_measures_the_test_set_through_each_harness(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    _, service = fakes
    harbor(Scripted({}))
    home = run_toml(
        tmp_path,
        **ONE_STEP,
        **{"group_size = 2": "attempts = 2"},
        **{'harness = "pi@0.85.1"': 'harnesses = ["pi@0.85.1", "opencode@1.19.6"]'},
        **{'train = "four"': 'train = "four"\ntest = "four"'},
    )
    directory = await train(home, tmp_path / "runs", PAPER / "eval" / "trainer.py")
    assert not [one for one in service.client.sent if "advantages" in one.loss_fn_inputs]
    *_, row = rows(directory)
    assert (row["step"], row["eval_graded"], row["eval_reward_mean"]) == (1, 16, 1.0)
    (line,) = [
        json.loads(one) for one in (directory / "evaluations.jsonl").read_text().splitlines()
    ]
    assert line == {
        "step": 1,
        "pi": {"reward_mean": 1.0, "graded": 8},
        "opencode": {"reward_mean": 1.0, "graded": 8},
    }
