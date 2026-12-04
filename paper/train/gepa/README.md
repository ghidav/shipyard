# GEPA, wide (`gepa`), the paper's GEPA arm

GEPA's search ([Agrawal et al., 2025](https://arxiv.org/abs/2507.19457)) over the prompt and skills the agent carries, through the `gepa` library, with no weight update. A candidate is scored by rolling the agent out through every harness at once carrying it: one set of modules has to serve every harness. Every proposal rewrites every module and is scored on `pareto` held-out training tasks, GEPA's test on its minibatch always passing, as those few tasks tell little about others. The reflector reads many tasks' failed attempts off the held-out tasks, with an index, and rewrites each module within its limit of characters (`reflect.py`, as [`../grpo-gepa`](../grpo-gepa/)'s). The best candidate is kept as `modules/best/`.

| | |
| --- | --- |
| **Models** | `[models.agent]`: `Qwen/Qwen3.8-27B` on Tinker, thinking off, never trained; through `pi` and `opencode`, `[recipe] harnesses`; `[models.reflector]`: the model that rewrites the modules, Claude through `claude-code` |
| **Data** | `tmax-train`: 32 tasks held out, 2 trials a task and harness a candidate; a budget of 288 task evaluations, 4 proposals |
| **Modules** | [`../../modules/seed`](../../modules/seed/): the prompt and the `finishing-a-terminal-task` skill every arm starts from |
| **Sandbox** | Modal |
| **Needs** | `TINKER_API_KEY`, `ANTHROPIC_API_KEY` (the reflector's harness); the `gepa` extra (`shipyard-rl[gepa]`); a Modal login for the sandboxes (`uvx modal setup`), and `cloudflared` or a running Docker for the tunnel that carries their calls to this machine |
| **`[recipe]`** | `harnesses`, `group_size`, `reflector_harness`, `budget`, `minibatch`, `limits` (the most characters of each module, by name), `reflect_attempts`; `pareto` (optional: unset, two thirds of the tasks), `per_task` (optional: unset, 2) |

```sh
shipyard run paper/train/gepa
```

The run's row adds `candidates`, `best_score`, `task_evaluations` and `reflections`. With a `[data] test`, each harness's test reward goes to `evaluations.jsonl`.

## What ran

`run.toml` holds the settings of the run behind the gepa-lora row, `gepa-wide-27b__HR7jHXY` (2 Dec 2026), as if on Tinker ([`../../README.md`](../../README.md) says what that leaves out). The row measures the base model carrying the modules it found best, [`../../modules/gepa-lora`](../../modules/gepa-lora/). `trainer.py` is that run's code, tidied to be read: the two stacked trainer classes and two adapters it was built from are one of each; an attempt names its task and harness in fields of its own, where the run marked the harness in a prefix; and a module with no limit stops the run before the search, where the run would have failed at its first proposal.
