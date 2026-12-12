# Quickstart

This page takes one run from an empty directory to a trained checkpoint. The run is one step of the `grpo` recipe: Qwen3.5-9B on Tinker, eight Reasoning Gym tasks with eight trials each, and the trials in Modal's sandboxes. It took five minutes.

The output on this page is copied from real sessions, not written by hand. Long lines are joined, `...` marks what was cut, and the working directory is shown as `~/quickstart`.

## Requirements

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/). The model trains and samples on [Tinker](https://thinkingmachines.ai/tinker/), so you need a Tinker API key, and the trials run in [Modal](https://modal.com)'s sandboxes, so you need a Modal account. The sandboxes reach the model through a Cloudflare tunnel that your machine opens, so install [`cloudflared`](https://github.com/cloudflare/cloudflared) or keep Docker running.

## Install

```sh
uv tool install shipyard-rl
shipyard --version
```

```text
shipyard-rl 0.3.0, harness-proxy 0.2.0
```

## Set up a directory

A run reads its keys from `.env` and its tasks from `tasks/` in the directory you start it in, and writes its runs there. `shipyard init` copies the built-in recipes into `./recipes` and writes `.env.example`:

```sh
mkdir quickstart && cd quickstart
shipyard init
```

```text
copied recipes/: dapo, dapo-async, gepa, grpo, opd, rft-async
wrote .env.example

next:
  cp .env.example .env                              # your keys
  uvx modal setup                                   # your Modal login, for the recipes' sandboxes
  uvx harbor@0.24.0 datasets download reasoning-gym-easy -o tasks
  shipyard run recipes/dapo                         # each recipe's README.md says what it needs
```

Every line of `.env.example` is commented out. Copy it to `.env`, then uncomment `TINKER_API_KEY` and set it. Modal keeps its own login:

```sh
cp .env.example .env
uvx modal setup
```

The recipes train on Reasoning Gym's easy split. Harbor downloads it into `tasks/`, one directory per task:

```sh
uvx harbor@0.24.0 datasets download reasoning-gym-easy -o tasks
```

```text
Installed 92 packages in 193ms
Downloading dataset: reasoning-gym-easy@latest
  288/288 Downloading tasks... ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 0:00:16 0:00:00

Successfully downloaded 288 task(s)
```

## Check the run

`--dry` prints the config as the run would read it, then runs the checks the run makes before it opens anything. Nothing is started and nothing is billed:

```sh
shipyard run recipes/grpo --dry
```

```text
# recipes/grpo/run.toml, as GRPOTrainer reads it

# modules = none

[models.agent]
model = "Qwen/Qwen3.5-9B"
provider = "tinker"
# base_url = none
# api_key_env = none
# from_checkpoint = none
renderers = ["qwen3_5"]
learning_rate = 2e-05
lora_rank = 32
restore_optimizer = false
sampler_replicas = 1
# seed = none
max_context = 65536
temperature = 1.0
top_p = 1.0
top_k = -1
max_tokens = 8192
fill_context = false

...

[recipe]
steps = 10
evaluate_every = 0
grade_timeouts = false
harness = { name = "pi@0.85.1", env = {}, kwargs = {} }
group_size = 8
# test_group_size = none

...

checked: no run was made; the keys and logins it needs are set, not tried
```

`recipes/grpo/run.toml` sets four keys of `[models.agent]`: the model, its learning rate, LoRA rank and `max_tokens`. The others are defaults, apart from two the run works out: `renderers`, which the Tinker cookbook recommends for the model, and `max_context`, which Tinker reports. The last line says that the keys and the Modal login the run needs are set.

## Run one step

The recipe runs ten steps. Any key of the config can be set for one run as `--table.key VALUE`, so this run stops after the first:

```sh
shipyard run recipes/grpo --recipe.steps 1
```

```text
run grpo__99meW8H in ~/quickstart/runs, trained by GRPOTrainer
ServiceClient initialized for session 1c3badc6-2b85-5c3e-aef8-95f3d7efedd8
TrainingClient initialized for model 1c3badc6-2b85-5c3e-aef8-95f3d7efedd8:train:0
proxy serving agent on port 58933 as 127.0.0.1
the proxy at https://lock-distance-ricky-fallen.trycloudflare.com answers (tunnel)
lane agent serves Qwen/Qwen3.5-9B
step 1 of 1: reward 0.656, 64 of 64 trials graded, 4 of 8 groups with nothing to train, trained on 114k tokens in 33 s, kl 0; took 3.2 min
checkpoint final: states/step-1.json
run grpo__99meW8H finished at step 1: 572k tokens of Qwen/Qwen3.5-9B on tinker; 64 trials in modal over 57.2 min; its rows are in ~/quickstart/runs/grpo__99meW8H/metrics.jsonl
  grpo__99meW8H-0000 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 64/64 0 masked 0:02:37
```

The first lines open the run. The Tinker clients start a session for the model. The proxy starts on this machine, and the tunnel gives it a public address. Each trial runs the harness, Pi, in a Modal sandbox, and every model call it makes goes through the proxy, which records the token ids and logprobs of each reply. The update trains on exactly those tokens.

The bar at the bottom is the step's Harbor job: 64 trials, none masked. A trial that a sandbox or API error cut short is masked, so it is left out instead of being counted as a failure.

The step line sums up the step. The mean reward over the 64 trials was 0.656. GRPO gives each trial its reward less its group's mean, so a group whose eight trials all scored the same has nothing to train, and four of the eight groups did. The update trained on the other four groups' sequences, 114k tokens, in 33 seconds. `kl` is how far the trainer's logprobs drifted from the ones the sampler gave. On the first step both come from the same weights.

The last line totals what the run used: 572k tokens on Tinker, and 57.2 minutes of sandbox time summed over the 64 trials. On the clock, the run took 5 minutes.

## Outputs

The run's directory is under `runs/`, and its Harbor job is under `jobs/`. The repository keeps both, as this run wrote them, in [`examples/quickstart-run/`](https://github.com/ghidav/shipyard/tree/main/examples/quickstart-run):

```text
runs/grpo__99meW8H/checkpoints.jsonl
runs/grpo__99meW8H/costs.json
runs/grpo__99meW8H/jobs.jsonl
runs/grpo__99meW8H/metrics.jsonl
runs/grpo__99meW8H/proxy.log
runs/grpo__99meW8H/requests.jsonl
runs/grpo__99meW8H/run.json
runs/grpo__99meW8H/run.toml
runs/grpo__99meW8H/states/step-1.json
runs/grpo__99meW8H/usage.jsonl
```

| File | Holds |
| --- | --- |
| `run.toml` | the config it ran with, `--recipe.steps 1` included |
| `run.json` | the trainer it ran, a fingerprint of the recipe, and when the process started and finished |
| `metrics.jsonl` | a row per step |
| `jobs.jsonl` | a row per Harbor job: its trials, how many were graded or masked, and the weights that answered |
| `requests.jsonl` | a row per model call: its tokens, cached tokens, stop reason, sampling time and weights |
| `usage.jsonl`, `costs.json` | the tokens and sandbox time each job and update used, and their totals |
| `checkpoints.jsonl`, `states/` | a row per checkpoint, and the run's state at it |
| `proxy.log` | the proxy's and the tunnel's log |

The step's row in `metrics.jsonl` has more than the console line:

```sh
jq . runs/grpo__99meW8H/metrics.jsonl
```

```text
{
  "at": "2026-12-05T00:24:03.846174+00:00",
  "step": 1,
  "trained": true,
  "jobs": [
    "grpo__99meW8H-0000"
  ],
  "groups": 8,
  "trials": 64,
  "graded": 64,
  "masked": 0,
  "uniform": 4,
  "sequences": 33,
  "train_tokens": 114415,
  "reward_mean": 0.65625,
  "reward_spread": 0.21848181675640255,
  "sampled_mean": 1579.71875,
  "kl_v1": 0.0,
  "kl_v2": 0.0,
  "entropy": 0.5163429379463196,
  "learning_rate": 0.00002,
  "substeps": 1,
  "loss": "importance_sampling",
  "update_seconds": 33.014
}
```

`uniform` counts the groups with nothing to train, and `sampled_mean` is the mean number of tokens the model sampled in a graded trial.

Each trial keeps a directory in the job, such as `jobs/grpo__99meW8H-0000/reasoning-gym-algebra-intermedia__6pBuQVC/`. Harbor writes the task's verdict in `verifier/reward.txt` and the agent's trajectory in `agent/trajectory.json`. Beside it, `agent/records.json` holds what the proxy recorded, in the same ATIF format: every message the model read, and each reply's token ids, logprobs and the weights that answered it.

## The checkpoint

The config saves every ten steps (`[checkpoints] every = 10`), and every run also saves when it ends, as `final`:

```sh
jq . runs/grpo__99meW8H/checkpoints.jsonl
```

```text
{
  "at": "2026-12-05T00:24:08.596889+00:00",
  "tag": "final",
  "step": 1,
  "state": "states/step-1.json",
  "training_state": {
    "agent": "tinker://1c3badc6-2b85-5c3e-aef8-95f3d7efedd8:train:0/weights/final"
  },
  "sampler_weights": {
    "agent": "tinker://1c3badc6-2b85-5c3e-aef8-95f3d7efedd8:train:0/sampler_weights/final"
  },
  "ttl_hours": null
}
```

The trained model stays on Tinker. `sampler_weights` is the path Tinker samples it from. `training_state` is the path to train on from: a new run starts there when `[models.agent] from_checkpoint` names it, for example `--models.agent.from_checkpoint tinker://1c3badc6-2b85-5c3e-aef8-95f3d7efedd8:train:0/weights/final`.

To train for longer, raise `steps` in `recipes/grpo/run.toml`. [Recipes](recipes.md) compares the other recipes, and [Architecture](architecture.md) explains what happened in the step above.
