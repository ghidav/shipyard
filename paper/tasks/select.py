"""Write datasets of TMax tasks as folders of links into tasks/tmax-13k-v1.1. Run it from the
directory that holds tasks/ and the run's jobs/.

    python paper/tasks/select.py sample NAME PER_CELL SEED COMPLEXITIES [SKIP ...]
        NAME: PER_CELL tasks for each domain and each of COMPLEXITIES (comma-separated, of
        short, moderate, complex and intricate), drawn from the tasks a strong model was shown
        to solve (`validation_status = "validated"`), skipping the tasks of the datasets SKIP.

    python paper/tasks/select.py split RUN TEST_SIZE SEED
        tmax-train and tmax-test: the tasks of RUN's jobs that the model solved some of the time,
        a mean reward of 0.25 to 0.75 over at least 4 trials, every one graded, split at random
        within each domain so that tmax-test holds TEST_SIZE of them. Every task's rewards are
        written to baseline.json beside this file.
"""

from __future__ import annotations

import json
import random
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

TASKS = Path("tasks")
SOURCE = TASKS / "tmax-13k-v1.1"


def validated() -> dict[tuple[str, str], list[str]]:
    """Return the validated tasks by (domain, the first word of their complexity)."""
    cells: dict[tuple[str, str], list[str]] = defaultdict(list)
    for folder in sorted(SOURCE.glob("task_*")):
        meta = tomllib.loads((folder / "task.toml").read_text(encoding="utf-8"))["metadata"]
        if meta["validation_status"] == "validated" and not meta["known_verifier_defect"]:
            cells[meta["domain"], meta["task_complexity"].split()[0]].append(folder.name)
    return cells


def link(name: str, chosen: list[str]) -> None:
    into = TASKS / name
    into.mkdir()
    for task in chosen:
        (into / task).symlink_to(Path("..") / SOURCE.name / task)
    print(f"{into}: {len(chosen)} tasks")


def sample(name: str, per_cell: int, seed: int, complexities: list[str], skip: list[str]) -> None:
    taken = {p.name for other in skip for p in (TASKS / other).iterdir()}
    rng = random.Random(seed)
    chosen: list[str] = []
    for (_, complexity), tasks in sorted(validated().items()):
        if complexity in complexities:
            free = [task for task in tasks if task not in taken]
            chosen += rng.sample(free, per_cell)
    link(name, sorted(chosen))


def rewards(run: str) -> dict[str, list[float | None]]:
    """Return each task's rewards in `run`'s jobs, None for a trial its verifier did not grade."""
    found: dict[str, list[float | None]] = defaultdict(list)
    for result in Path("jobs").glob(f"{run}-*/*/result.json"):
        trial = json.loads(result.read_text(encoding="utf-8"))
        graded = (trial.get("verifier_result") or {}).get("rewards") or {}
        found[trial["task_name"].split("/")[-1]].append(graded.get("reward"))
    return found


def split(run: str, test_size: int, seed: int) -> None:
    found = rewards(run)
    record = Path(__file__).with_name("baseline.json")
    record.write_text(json.dumps({"run": run, "rewards": found}, indent=1, sort_keys=True))
    band: dict[str, list[str]] = defaultdict(list)
    for task, got in sorted(found.items()):
        if len(got) >= 4 and None not in got and 0.25 <= sum(got) / len(got) <= 0.75:
            meta = tomllib.loads((SOURCE / task / "task.toml").read_text(encoding="utf-8"))
            band[meta["metadata"]["domain"]].append(task)
    total = sum(len(tasks) for tasks in band.values())
    print(f"{len(found)} tasks measured, {total} with a mean reward of 0.25 to 0.75")
    rng = random.Random(seed)
    train: list[str] = []
    test: list[str] = []
    for _, tasks in sorted(band.items()):
        rng.shuffle(tasks)
        held = round(len(tasks) * test_size / total)
        test += tasks[:held]
        train += tasks[held:]
    link("tmax-train", sorted(train))
    link("tmax-test", sorted(test))


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    if sys.argv[1] == "sample":
        name, per_cell, seed, complexities, *skip = sys.argv[2:]
        sample(name, int(per_cell), int(seed), complexities.split(","), skip)
