"""GEPA's reflection as a Harbor task, as `recipes/gepa`'s `reflect.py`, in its wide form: the
reflector is given failed attempts at many different tasks, an index to find its way through
them, the earlier rewrites of the module with what became of each, and a limit on the characters
of the module it writes, which the task's tests enforce. Read from a few tasks, a reflector
writes those tasks' fixes into the module (their paths, tools and error messages), which grows at
every round and helps on no other task."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from shipyard import Trial

#: The file the module's text is in, in the task's workspace and, once its tests ran, in the
#: trial's `verifier/`.
MODULE = "module.md"
#: Where the tests keep a module that ran over its limit, to be read afterwards; it is not used.
OVER = "over-limit.md"
#: The image the reflector's harness is installed in: a plain Python one, as Harbor's tasks use.
IMAGE = "ghcr.io/laude-institute/t-bench/python-3-13:20250620"
#: Seconds the reflector may take to rewrite a module.
REFLECTION_SECONDS = 1800.0

INSTRUCTION = """\
You are improving `{name}`, one of the modules an agent carries into its tasks. Its text is \
in /workspace/{module}.

/workspace/attempts/ holds {count} failed attempts by the agent at {tasks} different tasks: \
each file has the task, the harness the agent ran through, how the attempt ended, the reward \
it earned (1 is solved, 0 failed), what the agent did, and what the task's tests printed. \
/workspace/attempts/INDEX.md lists them, with how each one ended (the agent has a fixed time \
for a task, and some attempts ran out of it) and its tests' last line. They are too many to \
read end to end: use the index and your tools to look across them.

The agent will meet other tasks than these, of the same kinds, and what you write has to help \
it there. Work out which causes of failure recur across different tasks. Then rewrite \
/workspace/{module} so the agent does better:

- Write only what would have changed the outcome in several of these tasks. Leave out what \
belongs to one task: its paths, file names, tools, numbers and error messages.
- The whole text must be at most {limit} characters: check with `wc -m /workspace/{module}`. A \
longer text is thrown away. The agent reads it in every task, so each sentence has to earn its \
place.
- Keep what works, and keep the module's format (a skill keeps its frontmatter).
{tried}
Write the whole new text to /workspace/{module}, in place of the old.
"""

#: Added to the instruction when the module has been rewritten before.
TRIED = """
/workspace/tried/ holds the {count} earlier rewrite{s} of this module, each with what became of \
it. A rewrite is checked on tasks held out from you: the agent carrying it against the agent \
carrying the text it replaced, on the same weights, and it is kept only if the agent does \
better. A rejected rewrite made the agent do worse, or no better. Do not write one again in \
other words: work out what in it could have cost the agent (what it made the agent spend its \
time on, what it took for granted), and take another direction, or change less.
"""

TASK = f"""\
version = "1.0"

[verifier]
timeout_sec = 60.0

[agent]
timeout_sec = {REFLECTION_SECONDS}

[environment]
build_timeout_sec = 600.0
cpus = 1
memory_mb = 2048
storage_mb = 2048
"""

DOCKERFILE = f"""\
FROM {IMAGE}
COPY . /workspace
WORKDIR /workspace
CMD ["sleep", "infinity"]
"""

TESTS = """\
#!/bin/bash
# Keep what the reflector wrote where the run reads it, and reward a module that is there and
# within its limit of characters. One over the limit is kept aside, and not used.
mkdir -p /logs/verifier
size=$(python3 -c "print(len(open('/workspace/{module}', encoding='utf-8').read()))" \\
  2>/dev/null || echo 0)
echo "characters: $size, limit: {limit}"
if [ "$size" -gt 0 ] && [ "$size" -le {limit} ]; then
  cp /workspace/{module} /logs/verifier/{module}
  echo 1 > /logs/verifier/reward.txt
else
  [ "$size" -gt 0 ] && cp /workspace/{module} /logs/verifier/{over}
  echo 0 > /logs/verifier/reward.txt
fi
"""


def reflection(
    into: Path,
    name: str,
    text: str,
    attempts: Sequence[Mapping[str, Any]],
    limit: int,
    tried: Sequence[Mapping[str, Any]] = (),
) -> Path:
    """Write the task that asks the reflector to rewrite module `name`, whose text is `text`, in
    at most `limit` characters, from the agent's failed `attempts` (`failure`'s). `tried` are the
    module's earlier rewrites, oldest first, each its `text`, whether it was `kept`, and the
    held-out scores `new` (carrying it) and `old` (carrying the text it replaced), with the
    `trials` a side and the `step` its round started at: the reflector is shown them, so that it
    does not write a rejected one again."""
    into.mkdir(parents=True)
    shown = TRIED.format(count=len(tried), s="" if len(tried) == 1 else "s") if tried else ""
    instruction = INSTRUCTION.format(
        name=name,
        module=MODULE,
        count=len(attempts),
        tasks=len({attempt["task"] for attempt in attempts}),
        limit=limit,
        tried=shown,
    )
    (into / "instruction.md").write_text(instruction, encoding="utf-8")
    (into / "task.toml").write_text(TASK, encoding="utf-8")
    environment = into / "environment"
    (environment / "attempts").mkdir(parents=True)
    (environment / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (environment / MODULE).write_text(text, encoding="utf-8")
    if tried:
        (environment / "tried").mkdir()
    for at, one in enumerate(tried, 1):
        became = "kept" if one["kept"] else "rejected"
        (environment / "tried" / f"{at:02d}-{became}.md").write_text(
            history(at, one), encoding="utf-8"
        )
    index = [
        "# The attempts\n",
        "| File | Task | Harness | How it ended | KB | The tests' last line |",
        "|---|---|---|---|---|---|",
    ]
    for at, attempt in enumerate(attempts, 1):
        body = written(attempt)
        (environment / "attempts" / f"{at:02d}.md").write_text(body, encoding="utf-8")
        index.append(listed(f"{at:02d}.md", attempt, len(body)))
    (environment / "attempts" / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    tests = into / "tests"
    tests.mkdir()
    (tests / "test.sh").write_text(
        TESTS.format(module=MODULE, over=OVER, limit=limit), encoding="utf-8"
    )
    (tests / "test.sh").chmod(0o755)
    return into


def history(at: int, one: Mapping[str, Any]) -> str:
    """Return an earlier rewrite, the `at`-th, as the file the reflector reads."""
    became = "kept" if one["kept"] else "rejected"
    return (
        f"# Rewrite {at}: {became}\n\n"
        f"On the held-out tasks the agent scored {one['new']:.3f} carrying this text, against "
        f"{one['old']:.3f} carrying the text it replaced ({one['trials']} trials a side), "
        f"checked after step {one['step']} of the agent's training.\n\n"
        f"# The text\n\n{one['text']}\n"
    )


def listed(file: str, attempt: Mapping[str, Any], size: int) -> str:
    """Return the index's row for one attempt."""
    tests = [line.strip() for line in str(attempt["tests"]).splitlines() if line.strip()]
    return (
        f"| {file} | {cell(attempt['task'], 80)} | {attempt['harness']} | {attempt['ended']} | "
        f"{size / 1000:.0f} | {cell(tests[-1] if tests else '', 160)} |"
    )


def cell(text: str, most: int) -> str:
    """Return `text` as a cell of the index: no column bar, at most `most` characters."""
    return text.replace("|", "/")[:most]


def written(attempt: Mapping[str, Any]) -> str:
    """Return one attempt as the file the reflector reads."""
    return (
        f"# The task\n\n{attempt['task']}\n\n{attempt['instruction']}\n\n"
        f"# The harness\n\n{attempt['harness']}\n\n"
        f"# How it ended\n\n{attempt['ended']}\n\n"
        f"# The reward\n\n{attempt['reward']:.3f}\n\n"
        f"# What the agent did\n\n{attempt['transcript']}\n\n"
        f"# What the tests printed\n\n{attempt['tests']}\n"
    )


def rewritten(trial: Trial) -> str | None:
    """Return the module the reflector wrote in `trial`, or None if it wrote none or one over
    its limit."""
    try:
        text = (trial.dir / "verifier" / MODULE).read_text(encoding="utf-8")
    except OSError:
        return None
    return text if text.strip() else None


def ended(trial: Trial) -> str:
    """Return how a trial ended, for the index: in time, out of time, or on an error."""
    info = getattr(trial.result, "exception_info", None)
    kind = getattr(info, "exception_type", None)
    if kind is None:
        return "finished"
    return "ran out of time" if kind == "AgentTimeoutError" else "stopped on an error"


def failure(trial: Trial) -> dict[str, Any]:
    """Return a failed trial as the attempt the reflector reads."""
    return {
        "task": trial.task.name,
        "instruction": trial.instruction,
        "harness": trial.harness.bare,
        "ended": ended(trial),
        "reward": trial.reward or 0.0,
        "transcript": trial.transcript,
        "tests": trial.test_output,
    }


def picked(attempts: Sequence[Mapping[str, Any]], most: int, per_task: int) -> list[Any]:
    """Return at most `most` of `attempts` for breadth: at most `per_task` of a task, each
    through another harness, the tasks in the order they are first met and taken in turn."""
    by_task: dict[str, list[Mapping[str, Any]]] = {}
    for attempt in attempts:
        of = by_task.setdefault(attempt["task"], [])
        if len(of) < per_task and all(one["harness"] != attempt["harness"] for one in of):
            of.append(attempt)
    chosen: list[Mapping[str, Any]] = []
    for turn in range(per_task):
        for of in by_task.values():
            if turn < len(of) and len(chosen) < most:
                chosen.append(of[turn])
    return chosen
