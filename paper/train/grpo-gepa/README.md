# GRPO with GEPA (`grpo-gepa`), the paper's interleaved arm

GRPO on the weights, with rounds of GEPA's reflection ([Agrawal et al., 2025](https://arxiv.org/abs/2507.19457)) on the prompt and skills the agent carries beside the updates. The weights learn in [`dapo-async`](../../../recipes/dapo-async/)'s loop, with GRPO's scoring (each reward less its group's mean) and `ppo` clipped asymmetrically; each group runs through the next of `harnesses` in turn.

After every `reflect_every`-th step but the last, a round starts beside the steps, so the training does not wait for it. The reflector reads the trials that failed since the last round, many tasks wide, and rewrites each module within its limit of characters, shown the earlier rounds' rewrites and what became of them (`reflect.py`). The rewrite is kept only if the agent does better carrying it on `held_out` training tasks the reflector never reads, against the modules carried, on the same weights; the groups that start after take it. The run keeps each kept rewrite as `modules/kept-<n>/`, each round's tasks under `reflections/<step>/`, and a line for each round in `reflections.jsonl`.

| | |
| --- | --- |
| **Models** | `[models.agent]`: `Qwen/Qwen3.8-27B` on Tinker, thinking off, trained; through `pi`, `opencode` and `openhands-sdk`, `[recipe] harnesses`; `[models.reflector]`: the model that rewrites the modules, Claude through `claude-code` |
| **Data** | `tmax-train`: 80 steps of 6 groups, 16 trials each; a round after every 10th step, each checked on 32 held-out tasks, 2 trials a task and harness on each side |
| **Modules** | [`../../modules/seed`](../../modules/seed/): the prompt and the `finishing-a-terminal-task` skill every arm starts from |
| **Sandbox** | Modal |
| **Needs** | `TINKER_API_KEY`, `ANTHROPIC_API_KEY` (the reflector's harness); a Modal login for the sandboxes (`uvx modal setup`), and `cloudflared` or a running Docker for the tunnel that carries their calls to this machine |
| **`[recipe]`** | `harnesses`, `group_size`, `substeps`, `clip_low`, `clip_high`, `reflector_harness`, `reflect_every`, `limits` (the most characters of each module, by name), `held_out`; `reflect_attempts` (optional: unset, 48), `per_task` (optional: unset, 2), `check_attempts` (optional: unset, 2), `in_flight` (optional: unset, half again the groups `[rollout] sandboxes` holds), `max_lag` (optional: unset, any lag), `test_group_size` (optional: unset, `group_size`) |

```sh
shipyard run paper/train/grpo-gepa
```

Each step's row adds `lag_mean`, `lag_max` and `stale`, as `dapo-async`'s; `<harness>_trials` and `<harness>_reward_mean` for each harness; `rewrites` and `kept` so far, and `reflecting`, whether a round is under way; and, once a round has checked a rewrite, `check_old`, `check_new` and `check_kept`. With a `[data] test`, each harness's test reward goes to `evaluations.jsonl`.

## What ran

`run.toml` holds the settings of the run behind the il-80 row, `grpo-gepa-async-wide-27b__s2w9GzM` (2 Dec 2026), as if on Tinker ([`../../README.md`](../../README.md) says what that leaves out). The row measures its step-80 weights carrying the second rewrite it kept, [`../../modules/il-80`](../../modules/il-80/). `trainer.py` and `reflect.py` are that run's code, tidied to be read; besides the server's plumbing they differ from it in these ways:

- **The check's harnesses.** The run checked a rewrite through `pi` and `opencode` only (`check_harnesses`, 128 trials a side); this trainer checks through every harness the agent trains through (192 a side with the three).
- **Left out.** The run dropped sequences that held images (a limit of the SkyRL server's vLLM), and could seed the reflector's history from a `tried.json`.
- **Small changes.** An attempt names its task and harness in fields of its own, where the run put them in a prefix and read them back with a regex; attempts are grouped by task folder, not instruction text; the trainer drops a rewrite over its limit itself, not only the task's tests; the unused `check_tasks` is gone; three stacked trainer classes are one, and two `reflect.py` variants are one.
