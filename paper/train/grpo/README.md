# Clipped GRPO, asynchronous (`grpo`), the paper's RL arm

GRPO on the weights in [`dapo-async`](../../../recipes/dapo-async/)'s loop: workers keep groups rolling out, each one task through the next of `harnesses` in turn, and each step trains on the next batch's worth to finish with rewards that differ, while the next ones sample. A trial's advantage is its reward less its group's mean, so it is compared only with trials of the same task through the same harness; no reward is shaped. The update is `ppo`, clipped asymmetrically, and a group more than `max_lag` updates behind is left out, its task going out again.

| | |
| --- | --- |
| **Models** | `[models.agent]`: `Qwen/Qwen3.8-27B` on Tinker, thinking off, trained; through `pi`, `opencode` and `openhands-sdk`, `[recipe] harnesses` |
| **Data** | `tmax-train`: 80 steps of 6 groups, 16 trials each |
| **Modules** | [`../../modules/seed`](../../modules/seed/): the prompt and the `finishing-a-terminal-task` skill every arm starts from |
| **Sandbox** | Modal |
| **Needs** | `TINKER_API_KEY`; a Modal login for the sandboxes (`uvx modal setup`), and `cloudflared` or a running Docker for the tunnel that carries their calls to this machine |
| **`[recipe]`** | `harnesses`, `group_size`, `substeps`, `clip_low`, `clip_high`; `in_flight` (optional: unset, half again the groups `[rollout] sandboxes` holds), `max_lag` (optional: unset, any lag), `test_group_size` (optional: unset, `group_size`) |

```sh
shipyard run paper/train/grpo
```

Each step's row adds `lag_mean`, `lag_max` and `stale`, and `<harness>_trials` and `<harness>_reward_mean` for each harness. With a `[data] test`, each harness's test reward goes to `evaluations.jsonl`.

## What ran

`run.toml` holds the settings of the run behind the rl-80 row, `grpo-async-27b__xEZE53A` (29 Nov 2026), as if on Tinker ([`../../README.md`](../../README.md) says what that leaves out); the row measures its step-80 weights. `trainer.py` is that run's code, tidied to be read: the same algorithm, with each group's harness read from its trials rather than carried beside it.
