# The paper's runs

The recipes and settings of the runs behind the paper's table, kept apart from [`recipes/`](../recipes/README.md), the maintained set `shipyard init` copies. Every arm trains or searches on Qwen3.8-27B (thinking off) over `tmax-train`, its trials through `pi`, `opencode` and `openhands-sdk` (GEPA's through the first two) for 900 s each, starting from the same prompt and skill; every row measures one model and set of modules on `tmax-test-64` through `pi` and `opencode`, 8 trials a task and harness.

| Row | Trained by | Measured by | Weights | Modules |
| --- | --- | --- | --- | --- |
| base-lora | | [`eval/base-lora.toml`](eval/base-lora.toml) | base | [`seed`](modules/seed/) |
| rl-80 | [`train/grpo`](train/grpo/): clipped GRPO, rollouts overlapping updates | [`eval/rl-80.toml`](eval/rl-80.toml) | step 80 | [`seed`](modules/seed/) |
| gepa-lora | [`train/gepa`](train/gepa/): GEPA's search with the wide reflection | [`eval/gepa-lora.toml`](eval/gepa-lora.toml) | base | [`gepa-lora`](modules/gepa-lora/), the search's best |
| il-80 | [`train/grpo-gepa`](train/grpo-gepa/): GRPO with rounds of reflection beside the updates | [`eval/il-80.toml`](eval/il-80.toml) | step 80 | [`il-80`](modules/il-80/), the last rewrite kept |
| base-think-lora | | [`eval/base-think-lora.toml`](eval/base-think-lora.toml) | base, thinking on | [`seed`](modules/seed/) |

```sh
shipyard run paper/train/grpo-gepa          # an arm
shipyard run paper/eval/il-80.toml          # a row, once its from_checkpoint names the arm's step-80 weights
```

`modules/` holds the seed every arm starts from, and the modules the gepa-lora and il-80 rows carried, as their runs wrote them. A row with trained weights names them in `[models.agent] from_checkpoint`: the `sampler` path of the step-80 row in its arm's `checkpoints.jsonl`. `tmax-train` and `tmax-test-64` are TMax tasks (`tmax-13k-v1.1`) the base model solved some of the time, split at random within each domain by `experiments/paper-tmax/select.py`, which is not here yet.

## What ran

The runs were made from `experiments/paper-tmax` in the SkyRL fork, between 29 November and 3 December 2026. The code here is theirs, tidied to be read and quoted, and set out as if it ran on Tinker:

- **The server.** The runs trained and sampled the 27B on a SkyRL server that speaks Tinker's API, through `base_url`; these configs leave the model to Tinker. With it go two patches for that server: `skyrl_one_version.py`, which held new weights back while an evaluation measured the ones served (the server serves a model's newest weights under any of its names), and the eval trainer's loading of a training state into a fresh LoRA, as the server could not sample an old checkpoint by name. Here a row samples its checkpoint's sampler weights.
- **The base rows.** On the server a LoRA sampled about 40% slower than the base model, and a trial that times out scores 0, so base-lora and base-think-lora sampled the base model through a fresh LoRA, which computes what the base model does. On Tinker they sample the base model.
- **`openhands-sdk`.** The runs imported `openhands_dial.py`, which connected Harbor's `openhands-sdk` agent to the proxy and had it send the model's reasoning back with each turn. shipyard has no profile for that agent yet, so the arms that train through it need one before they run.
- **Each harness's test reward.** The fork's trainers added it to the row as `eval_<harness>_reward_mean` from `evaluate`; this shipyard writes an evaluation's row from its groups alone, so each trainer here writes each harness's to `evaluations.jsonl`, and the row holds them together.

Each arm's `README.md` says what else its code changed. The rows of 1 December (base-lora, rl-80) were measured by earlier copies of the eval config, `final2-27b/seed` and `final3-27b/seed`; the rows of 3 December by `final4-27b`.
