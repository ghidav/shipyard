# The paper's rows (`eval`)

One trainer that trains nothing, and a config for each row of the paper's table. A row takes one step, which does nothing, and evaluates after it: every task of `tmax-test-64` is rolled out 8 times through `pi` and through `opencode`, carrying the row's modules, on the weights `[models.agent] from_checkpoint` names, or on the base model's.

| | |
| --- | --- |
| **Models** | `[models.agent]`: `Qwen/Qwen3.8-27B` on Tinker, never trained: the base model, or an arm's step-80 weights |
| **Data** | `tmax-test-64`, as both the training and the test set; 8 trials a task and harness |
| **Sandbox** | Modal |
| **Needs** | `TINKER_API_KEY`; a Modal login for the sandboxes (`uvx modal setup`), and `cloudflared` or a running Docker for the tunnel that carries their calls to this machine |
| **`[recipe]`** | `harnesses`, `attempts` |

```sh
shipyard run paper/eval/base-lora.toml
shipyard run paper/eval/rl-80.toml --models.agent.from_checkpoint <the step-80 sampler path of the grpo run>
```

`rl-80.toml` and `il-80.toml` name their arm's weights by a placeholder: set `from_checkpoint` to the `sampler` path of the step-80 row in that run's `checkpoints.jsonl`. The run's evaluation row holds the mean reward over both harnesses as `eval_reward_mean`, and `evaluations.jsonl` holds each harness's mean reward and graded trials.

`trainer.py` is the fork's `eval-27b/trainer.py` without its SkyRL plumbing: there a row loaded a training state into a fresh LoRA, and a base row sampled through a fresh LoRA too ([`../README.md`](../README.md)).
