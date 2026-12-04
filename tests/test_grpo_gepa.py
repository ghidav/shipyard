"""Tests for the paper's grpo-gepa trainer (`paper/train/grpo-gepa`): dapo-async's loop with
GRPO's scoring and a clipped loss, and rounds of reflection beside the steps. A round's reflector
reads the failed trials off the held-out tasks and rewrites the prompt, and the rewrite is kept
only if the agent does better carrying it on the held-out tasks, on the same weights."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from shipyard import Trainer
from shipyard.jobs.modules import PROMPT
from shipyard.run import files
from shipyard.run.data import tasks
from shipyard.run.directory import open_run, trainer_in
from tests.fakes import FakeProxy, Harbor, write_result
from tests.runs import rows, run_toml, train
from tests.service import FakeService

TRAINER = Path(__file__).parents[1] / "paper" / "train" / "grpo-gepa" / "trainer.py"
#: The recipe's `reflect.py`, as its trainer imports it.
REFLECT = importlib.import_module(trainer_in(TRAINER).__module__.rpartition(".")[0] + ".reflect")
TRAINED = importlib.import_module(trainer_in(TRAINER).__module__)

#: The prompt the agent starts from, and the rewrites the fake reflector may write.
SEED, CAREFUL, SLOPPY = "Solve the task.", "Be careful: check the answer.", "Be sloppy."
#: Three steps of two groups of two, one at a time, and a round after the second, which the
#: third waits for; two of the four tasks held out, checked twice each.
KEYS = (
    "substeps = 1",
    "clip_low = 0.2",
    "clip_high = 0.28",
    "in_flight = 1",
    'reflector_harness = "pi"',
    "reflect_every = 2",
    "limits = { prompt = 200 }",
    "held_out = 2",
    "check_attempts = 2",
)
#: Its harnesses, its modules and its reflector, in the tests' config.
REPLACED = {
    "steps = 2": "steps = 3",
    'harness = "pi@0.85.1"': 'harnesses = ["pi@0.85.1"]',
    "[models.agent]": 'modules = "modules"\n\n[models.agent]',
    "[data]": '[models.reflector]\nmodel = "claude-sonnet-5-5"\nprovider = "anthropic"\n\n[data]',
}


def config(tmp_path: Path, *keys: str) -> Path:
    """Write the recipe's config over the four tasks, its keys replaced by `keys` of the same
    name, with the prompt `SEED` in its modules."""
    named = {one.split(" = ")[0] for one in keys}
    home = run_toml(
        tmp_path, *(one for one in KEYS if one.split(" = ")[0] not in named), *keys, **REPLACED
    )
    (home / "modules").mkdir(exist_ok=True)
    (home / "modules" / "PROMPT.md").write_text(f"{SEED}\n", encoding="utf-8")
    return home


class Rounds:
    """Fake trial runner. An agent's trial scores by the prompt it carries and how many trials of
    its task its job has run: carrying the seed, 1, 0, 1, 0; a careful prompt, 1, 0.5, 1, 0.5; a
    sloppy one, 0. A reflector's trial notes the task it was handed and writes `answer`, which
    its tests keep."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.handed: list[Path] = []
        self.agents = 0
        self.counts: dict[tuple[str, str], int] = {}

    async def __call__(self, config: Any) -> None:
        trial = Path(config.trials_dir) / config.trial_name
        task = Path(str(config.task.path))
        if (task / "environment" / REFLECT.MODULE).is_file():
            self.handed.append(task)
            write_result(trial, reward=1.0, tokens=(100, 0, 10))
            (trial / "verifier").mkdir(exist_ok=True)
            (trial / "verifier" / REFLECT.MODULE).write_text(self.answer, encoding="utf-8")
            return
        self.agents += 1
        template = (config.agent.kwargs or {}).get("prompt_template_path")
        said = Path(template).read_text(encoding="utf-8").lower() if template else ""
        key = (str(config.trials_dir), task.name)
        n = self.counts[key] = self.counts.get(key, 0) + 1
        if "careful" in said:
            reward = 1.0 if n % 2 else 0.5
        elif "sloppy" in said:
            reward = 0.0
        else:
            reward = float(n % 2)
        write_result(trial, reward=reward)


def finished(directory: Path) -> Any:
    """The state the run's final checkpoint saved."""
    saved = list(files.read(directory / files.CHECKPOINTS))
    return trainer_in(TRAINER).State.model_validate(files.read_json(directory / saved[-1]["state"]))


def rounds(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / "reflections.jsonl").read_text().splitlines()]


async def test_a_round_keeps_a_rewrite_that_does_better_on_the_held_out_tasks(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    trials = harbor(Rounds(CAREFUL))
    directory = await train(config(tmp_path), tmp_path / "runs", TRAINER)
    state = finished(directory)
    assert state.modules is not None and state.modules.texts[PROMPT].strip() == CAREFUL
    assert (state.rewrites, state.kept) == (1, 1)
    (tried,) = state.tried
    assert {key: tried[key] for key in ("step", "kept", "old", "new", "trials")} == {
        "step": 2,
        "kept": True,
        "old": 0.5,
        "new": 0.75,
        "trials": 4,
    }, "after step 2, the held-out tasks twice each carrying the seed, then the rewrite"
    assert tried["texts"] == {PROMPT: CAREFUL}
    kept = directory / "modules" / "kept-001" / "PROMPT.md"
    assert kept.read_text(encoding="utf-8").strip() == CAREFUL
    # The reflector read the failures of the tasks the check does not hold out.
    held = TRAINED.held_out(tasks("four", root=tmp_path / "tasks"), 2, seed=0)
    (task,) = trials.handed
    assert task == directory / "reflections" / "0002" / PROMPT
    index = (task / "environment" / "attempts" / "INDEX.md").read_text(encoding="utf-8")
    read = {line.split(" | ")[1] for line in index.splitlines() if ".md | " in line}
    assert read and read.isdisjoint(one.name for one in held)
    instruction = (task / "instruction.md").read_text(encoding="utf-8")
    assert "at most 200 characters" in instruction and "/workspace/tried/" not in instruction
    (line,) = rounds(directory)
    assert (line["started"], line["rewrote"], line["kept"]) == (2, True, True)
    jobs = list(files.read(directory / files.JOBS))
    assert {(job["purpose"], job["role"]) for job in jobs} == {
        ("training", "agent"),
        ("check", "agent"),
        ("reflection", "reflector"),
    }
    *_, last = rows(directory)
    assert (last["check_old"], last["check_new"], last["check_kept"]) == (0.5, 0.75, 1), (
        "the last step waited for the round, and its row holds what the round found"
    )
    assert last["loss"] == "ppo" and last["kept"] == 1


@pytest.mark.parametrize(
    ("answer", "rewrites", "checked"),
    [(SLOPPY, 1, True), ("Be careful. " * 20, 0, False)],
    ids=["worse on the held-out tasks", "over its limit"],
)
async def test_a_round_drops_a_rewrite_that_does_worse_or_runs_over_its_limit(
    tmp_path: Path,
    fakes: tuple[FakeProxy, FakeService],
    harbor: Harbor,
    answer: str,
    rewrites: int,
    checked: bool,
) -> None:
    harbor(Rounds(answer))
    directory = await train(config(tmp_path), tmp_path / "runs", TRAINER)
    state = finished(directory)
    assert state.modules is not None and state.modules.texts[PROMPT].strip() == SEED
    assert (state.rewrites, state.kept) == (rewrites, 0)
    assert not (directory / "modules" / "kept-001").exists()
    (line,) = rounds(directory)
    assert line["rewrote"] is checked and line.get("kept", False) is False
    purposes = {job["purpose"] for job in files.read(directory / files.JOBS)}
    assert ("check" in purposes) is checked, "a rewrite over its limit is never checked"


async def test_a_run_that_cannot_hold_out_its_tasks_stops_before_any_rollout(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    trials = harbor(Rounds(CAREFUL))
    with pytest.raises(ValueError, match="held_out: hold out fewer than the 4 tasks"):
        await train(config(tmp_path, "held_out = 4"), tmp_path / "runs", TRAINER)
    assert trials.agents == 0


def test_a_module_needs_a_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    home = config(tmp_path, "limits = { other = 100 }")
    directory, loaded = open_run(home, root=tmp_path / "runs", trainer=TRAINER)
    made: type[Trainer] = trainer_in(TRAINER)
    with pytest.raises(ValueError, match="limits: give each module its most characters: prompt"):
        made(loaded, directory)


def test_the_reflector_reads_many_tasks_each_through_another_harness_and_the_earlier_rewrites(
    tmp_path: Path,
) -> None:
    def failed(task: str, harness: str) -> dict[str, Any]:
        return {
            "task": task,
            "instruction": f"Solve {task}.",
            "harness": harness,
            "ended": "ran out of time",
            "reward": 0.0,
            "transcript": "[agent]\nls",
            "tests": "1 failed\nFAILED test_answer",
        }

    found = [failed("a", "pi"), failed("a", "pi"), failed("a", "opencode"), failed("b", "pi")]
    chosen = REFLECT.picked(found, 3, 2)
    assert [(one["task"], one["harness"]) for one in chosen] == [
        ("a", "pi"),
        ("b", "pi"),
        ("a", "opencode"),
    ], "each task's first in turn, then its second, through another harness"
    tried = [{"step": 3, "kept": False, "old": 0.5, "new": 0.25, "trials": 8, "text": SLOPPY}]
    task = REFLECT.reflection(tmp_path / "t", PROMPT, SEED, chosen, 300, tried=tried)
    instruction = (task / "instruction.md").read_text(encoding="utf-8")
    assert "3 failed attempts by the agent at 2 different tasks" in instruction
    assert "at most 300 characters" in instruction and "/workspace/tried/" in instruction
    history = (task / "environment" / "tried" / "01-rejected.md").read_text(encoding="utf-8")
    assert "scored 0.250 carrying this text, against 0.500" in history and SLOPPY in history
    index = (task / "environment" / "attempts" / "INDEX.md").read_text(encoding="utf-8")
    assert "| 01.md | a | pi | ran out of time |" in index and "FAILED test_answer |" in index
    tests = (task / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "-le 300 ]" in tests
