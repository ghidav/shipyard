# GRPO with GEPA (`grpo-gepa`)

GRPO on the weights, with rounds of GEPA's reflection ([Agrawal et al., 2025](https://arxiv.org/abs/2507.19457)) on the prompt and skills the agent carries (`modules/`) beside the updates. The weights learn in [`dapo-async`](../dapo-async/)'s loop, with GRPO's scoring (each reward less its group's mean) and `ppo` clipped asymmetrically; each group runs through the next of `harnesses` in turn.

After every `reflect_every`-th step but the last, a round starts beside the steps, so the training does not wait for it. The reflector reads the trials that failed since the last round, many tasks wide, and rewrites each module within its limit of characters, shown the earlier rounds' rewrites and what became of them (`reflect.py`). The rewrite is kept only if the agent does better carrying it on `held_out` training tasks the reflector never reads, against the modules carried, on the same weights; the groups that start after take it. The run keeps each kept rewrite as `modules/kept-<n>/`, each round's tasks under `reflections/<step>/`, and a line for each round in `reflections.jsonl`.

| | |
| --- | --- |
| **Models** | `[models.agent]`: `Qwen/Qwen3.5-9B` on Tinker, trained; through `pi`, `[recipe] harnesses`; `[models.reflector]`: the model that rewrites the modules, Claude through `claude-code` |
| **Data** | `reasoning-gym-easy`: 10 steps of 8 groups, 8 trials each, 9 groups rolling out; a round after steps 3, 6 and 9, each checked on 16 held-out tasks, 2 trials a task on each side |
| **Sandbox** | Modal (set `[rollout] sandbox = "docker"` to run trials on this machine) |
| **Needs** | `TINKER_API_KEY`, `ANTHROPIC_API_KEY` (the reflector's harness); a Modal login for the sandboxes (`uvx modal setup`), and `cloudflared` or a running Docker for the tunnel that carries their calls to this machine |
| **`[recipe]`** | `harnesses`, `group_size`, `substeps`, `clip_low`, `clip_high`, `reflector_harness`, `reflect_every`, `limits` (the most characters of each module, by name), `held_out`; `reflect_attempts` (optional: unset, 48), `per_task` (optional: unset, 2), `check_attempts` (optional: unset, 2), `in_flight` (optional: unset, half again the groups `[rollout] sandboxes` holds), `max_lag` (optional: unset, any lag), `test_group_size` (optional: unset, `group_size`) |

```sh
uvx harbor@0.24.0 datasets download reasoning-gym-easy -o tasks
shipyard run recipes/grpo-gepa
```

Each step's row adds `lag_mean`, `lag_max` and `stale`, as `dapo-async`'s; `<harness>_trials` and `<harness>_reward_mean` for each harness; `rewrites` and `kept` so far, and `reflecting`, whether a round is under way; and, once a round has checked a rewrite, `check_old`, `check_new` and `check_kept`.

`run.toml` holds every setting; `trainer.py` holds the algorithm, step by step, and the rounds.
