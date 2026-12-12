<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ghidav/shipyard/main/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/ghidav/shipyard/main/assets/logo.png" alt="shipyard" width="460">
  </picture>
</p>

Post-training framework for AI agents on Harbor tasks.

The documentation is at [ghidav.github.io/shipyard](https://ghidav.github.io/shipyard/). Its [Quickstart](https://ghidav.github.io/shipyard/quickstart/) takes one step of `grpo` from install to a trained checkpoint, with the output of a real run.

## Installation

Requires **Python 3.12+** and [uv](https://github.com/astral-sh/uv):

```sh
uv tool install shipyard-rl
```

A model on Together, Baseten or Fireworks needs the extra of that name, such as `uv tool install "shipyard-rl[fireworks]"`.

## Quickstart

The recipes train on [Tinker](https://thinkingmachines.ai/tinker/) and run their trials in [Modal](https://modal.com)'s sandboxes, whose calls reach the model through a Cloudflare tunnel this machine opens: install [`cloudflared`](https://github.com/cloudflare/cloudflared), or keep Docker running.

```sh
shipyard init                                                    # copy the recipes and .env.example here
cp .env.example .env                                             # then set TINKER_API_KEY in .env
uvx modal setup                                                  # log in to Modal, or set its keys in .env
uvx harbor@0.24.0 datasets download reasoning-gym-easy -o tasks  # the recipes' tasks, in tasks/reasoning-gym-easy/
shipyard run recipes/grpo --recipe.steps 1                       # the run writes runs/grpo__<id>/
```

The last command runs one step of `recipes/grpo`, as the docs' [Quickstart](https://ghidav.github.io/shipyard/quickstart/) does. That step took 5 minutes on 5 December 2026, and [`examples/quickstart-run/`](examples/quickstart-run/) holds the files it wrote. Without `--recipe.steps 1`, a recipe runs all its steps: as shipped, `recipes/dapo` takes about 1 h 45 min and costs about $20, $15 of Tinker and $5 of Modal, measured in November 2026.

> [!IMPORTANT]
> Add `--dry` to see every setting the run would use, defaults included, and to check the run without starting it: the checks it makes before it opens anything, and the keys, logins, datasets and tunnel it needs here.

> [!TIP]
> For anything longer than a smoke test, start the run on a cloud VM rather than a laptop, for example in US East, and inside `tmux` so it outlives your SSH session. Every model call passes through the proxy on the machine that started the run, and that machine uploads each update's training data, so a laptop's distance, uplink and sleep slow or stall the whole run.

## Customizing


- **Settings:** a recipe's settings can be updated in its `run.toml` (model, harnesses, data, learning rate, LoRA rank, ...); you can overwrite them using `--table.key VALUE` on `shipyard run`.
- **Providers:** a model trains and samples on Tinker by default; `provider = "together"`, `"baseten"` or `"fireworks"` in its `[models.<role>]` trains it there instead, with that extra installed and its key (`TOGETHER_API_KEY`, `BASETEN_API_KEY`, `FIREWORKS_API_KEY`) in `.env`. Baseten and Fireworks run on shared capacity, billed by the token, so nothing bills while idle (see [`models/`](src/shipyard/models/README.md)).
- **Rules:** a check on each tool call the agent makes: a yes/no question a decision model answers, or a regex. Define rules in a `rules.toml` beside a task's `task.toml` or beside `run.toml`, and turn them on by name in `[proxy] rules`; `[proxy] rules_model` names the decision model on OpenRouter (`OPENROUTER_API_KEY`). A call that breaks a rule is flagged on its record; under a rule with `block = true`, one scoring at least its `threshold` (0.5 unless the rule sets its own) reaches the harness as a command that prints the rule's `reason` and fails (see [ADR 0004](docs/adr/0004-rules.md)).
- **Algorithm:** a recipe defines a `trainer.py` where it subclasses `Trainer` and writes `step` from the primitives `draw`, `rollout` and `update`, giving the sequences their advantages in between; the core holds no algorithm of its own (see [`src/shipyard`](src/shipyard/README.md)). `update` trains with Tinker's built-in losses, importance sampling, PPO, CISPO, DRO and cross-entropy, or with a loss of the recipe's own, any differentiable function of the logprobs of the sampled tokens, on every provider.
- **Recipes:** GRPO, DAPO (also with its rollouts overlapping its updates), rejection-sampling fine-tuning, on-policy distillation and GEPA, in [`recipes/`](recipes/README.md).
- **Paper:** the trainers and configs of the paper's runs, its three arms and the rows of its table, in [`paper/`](paper/README.md). Its [`train/grpo-gepa`](paper/train/grpo-gepa/) arm rewrites the agent's prompt and skills in rounds beside the GRPO updates of its weights.
- **Skills:** [`skills/`](skills/) teaches a coding agent to write a recipe (`custom-recipes`) and to write and test rules (`custom-rules`). `npx skills add ghidav/shipyard` installs them in your project.

The trainer updates on exactly what the agent sampled: `harness-proxy` serves the model to the harnesses, and records every call's token ids and logprobs. Each trial it served keeps `agent/records.json` beside Harbor's `trajectory.json`, in ATIF: every message the model read, and each reply's token ids, logprobs and the weights that answered it, and, under rules, what they made of its tool calls.

## Layout

```
src/shipyard/            the Trainer API, with models/, jobs/ and run/
packages/harness-proxy/  serves the agent to its harnesses, and records every call
recipes/                 the built-in recipes
paper/                   the paper's runs: its arms, its eval, a config per table row and its tasks
examples/quickstart-run/ the files one run of the Quickstart wrote
skills/                  skills for coding agents: writing recipes, and writing and testing rules
```

## License

Apache-2.0. See [LICENSE](LICENSE).
