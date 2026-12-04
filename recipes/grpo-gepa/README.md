# GRPO with GEPA (`grpo-gepa`)

[`grpo`](../grpo/)'s updates on the weights, with [`gepa`](../gepa/)'s search over the prompt and skills the agent carries (`modules/`) between them, as BetterTogether ([Soylu et al., 2024](https://arxiv.org/abs/2407.10930)) alternates prompt optimization and fine-tuning. A search runs before the first step (`search_first`), before every `search_every`-th step after it, and after the last step's update (`search_last`): it starts from the modules the run carries, scores its candidates on the weights served then, and the best it finds on its held-out tasks is carried from then on, by the updates' rollouts and the test set's. Each search keeps its modules in the run as `modules/step-<n>/` (`modules/last/` for the one after the last step), and its state and the reflector's tasks under `gepa/step-<n>/`.

| | |
| --- | --- |
| **Models** | `[models.agent]`: `Qwen/Qwen3.5-9B` on Tinker, trained; through `pi`, `[recipe] harness`; `[models.reflector]`: the model that rewrites the modules, Claude through `claude-code` |
| **Data** | `reasoning-gym-easy`: 10 steps of 8 tasks, 8 trials each; searches before steps 1 and 6 and after step 10, each at most 150 task evaluations of 2 trials, 30 tasks held out |
| **Sandbox** | Modal (set `[rollout] sandbox = "docker"` to run trials on this machine) |
| **Needs** | `TINKER_API_KEY`, `ANTHROPIC_API_KEY` (the reflector's harness); a Modal login for the sandboxes (`uvx modal setup`), and `cloudflared` or a running Docker for the tunnel that carries their calls to this machine; the `gepa` extra: `uv tool install "shipyard-rl[gepa]"` |
| **`[recipe]`** | `harness`, `group_size`, `reflector_harness` (a name, or a table with `name`, `env` and `kwargs`), `search_every`, `budget`, `search_group_size`, `minibatch`; `search_first` (optional: unset, true), `search_last` (optional: unset, false), `test_group_size` (optional: unset, `group_size`), `pareto` (optional: unset, two thirds of the tasks) |

```sh
uvx harbor@0.24.0 datasets download reasoning-gym-easy -o tasks
shipyard run recipes/grpo-gepa
```

Other schedules are settings: `search_every = 0` searches once and then trains (GEPA, then GRPO), and `search_first = false`, `search_every = 0`, `search_last = true` trains and then searches the trained weights (GRPO, then GEPA). A search's row keys start with `search_` (`last_search_` after the last step): `seed_score` and `best_score`, the mean reward on the held-out tasks of the modules it started from and of those it keeps; `changed`, whether it kept new ones; `candidates`, `task_evaluations` and `reflections`.

`run.toml` holds every setting; `trainer.py` holds the algorithm, step by step, and the search; `reflect.py` is `gepa`'s.
