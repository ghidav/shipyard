# Recipes

`shipyard init` copies six recipes into `./recipes`. Each is a folder with a `run.toml`, a `trainer.py` and a `README.md` that says what the recipe needs. As shipped, they all train `Qwen/Qwen3.5-9B` on Tinker, on Reasoning Gym's easy split, through the `pi` harness, with the trials in Modal's sandboxes. Any of that can be changed in the config.

## Choosing one

[`grpo`](https://github.com/ghidav/shipyard/tree/main/recipes/grpo) is the place to start. Each step is one rollout and one update, and every call of a step is answered by the same weights. Each trial's advantage is its reward less its group's mean. That leaves nothing to train in a group whose trials all scored the same, so on tasks the agent almost always solves, or almost always fails, most of a step's trials go unused. In the [Quickstart](quickstart.md) run, four of the eight groups were like that.

[`dapo`](https://github.com/ghidav/shipyard/tree/main/recipes/dapo) keeps rolling out batches until it has a batch's worth of groups whose rewards differ, so each update trains on a full batch even when many groups are uniform. It also normalizes the rewards within each group, penalizes replies that run close to the end of the token budget, and clips PPO's ratio asymmetrically. Pick it over `grpo` when many groups come back uniform, or when replies often run out of room.

[`dapo-async`](https://github.com/ghidav/shipyard/tree/main/recipes/dapo-async) is `dapo` with its rollouts overlapping its updates. In a synchronous step, the update waits for the slowest trial while finished sandboxes sit idle. Here, workers keep groups rolling out, and each step trains on the groups in the order they finished while the next ones sample. The price is lag: a group's calls can straddle an update, and `max_lag` leaves out the groups that fall too far behind. Pick it when trials are long and uneven. It is also the loop to copy for an asynchronous recipe of your own ([ADR 0003](https://github.com/ghidav/shipyard/blob/main/docs/adr/0003-async-loops-live-in-recipes.md) says why the core has none).

[`rft-async`](https://github.com/ghidav/shipyard/tree/main/recipes/rft-async) is rejection-sampling fine-tuning: cross-entropy on the trials that solved their task, and on nothing else. With a `[models.teacher]`, the teacher samples and the agent learns from the teacher's successes. Without one, the agent learns from its own. Pick it when a stronger model solves tasks your agent does not. The teacher has to share the agent's tokenizer and renderer, since the agent trains on the teacher's token ids.

[`opd`](https://github.com/ghidav/shipyard/tree/main/recipes/opd) is on-policy distillation. The agent samples, and a teacher scores every token it sampled: each token's advantage is the teacher's logprob less the agent's. That is a signal on every token, where the other recipes have one reward per trial. The rewards are logged but not trained on. The teacher needs the agent's tokenizer, and it opens a Tinker session of its own that is never trained.

[`gepa`](https://github.com/ghidav/shipyard/tree/main/recipes/gepa) trains no weights. It searches over the prompt and skills the agent carries, with a reflector model rewriting them from the agent's attempts. Since nothing is trained, the agent can be a model you can only call, such as Claude through `claude-code`. The best candidate is kept in the run as `modules/best/`, and a later run starts from it when its config's top-level `modules` key names that folder. It needs the `gepa` extra, `uv tool install "shipyard-rl[gepa]"`.

The recipes and configs behind the paper's table are in [`paper/`](https://github.com/ghidav/shipyard/tree/main/paper), kept apart from the six that `init` copies.

## Changing one

Every setting is in the recipe's `run.toml`. To change one for a single run, give it on the command line as `--table.key VALUE`:

```sh
shipyard run recipes/grpo --recipe.steps 1 --data.batch_size 4
```

`--dry` prints the config as the run would read it, with every default and the values the run works out itself, so it is the quickest way to see what a change does. The [configuration reference](reference/configuration.md) lists every key. A model on another provider needs only a change to its `[models.<role>]` table, as [Providers](providers.md) shows.

## Writing your own

A recipe subclasses `Trainer` and writes `step` from `draw`, `rollout` and `update`, with its own scoring in between, as `grpo`'s trainer does on [How it works](how-it-works.md#a-recipe-is-a-config-and-a-trainer). It declares the `[recipe]` keys it reads in a `Recipe` class, and what a resume must restore in a `State` class. It reads the models it uses in `__init__` and marks the ones it trains with `training = True`. Copy the shipped recipe closest to your algorithm and change it. The recipes' [README](https://github.com/ghidav/shipyard/tree/main/recipes#writing-one) covers the rest. For a coding agent, the `custom-recipes` skill teaches the same, and `npx skills add ghidav/shipyard` installs it in your project.

## A loss of your own

`update` takes one of Tinker's losses by name: `importance_sampling`, `ppo`, `cispo`, `dro` or `cross_entropy`. It also takes a function, for any objective that is a differentiable function of the logprobs of the sampled tokens. The function gets the datums of one training pass, and the logprobs the model being trained gives their target tokens. It returns a scalar to minimize, and metrics of it. This one is the policy gradient written by hand:

```python
import torch


def reinforce(data, logprobs):
    terms = [
        -(one.loss_fn_inputs["advantages"].to_torch() * scored).sum()
        for one, scored in zip(data, logprobs, strict=True)
    ]
    return torch.stack(terms).sum(), {"sequences": float(len(data))}
```

A recipe passes it to `update`:

```python
await self.update(self.agent, groups, loss=reinforce)
```

Each datum's `loss_fn_inputs` holds, at each position, `target_tokens`, `logprobs` (the sampler's, which a ratio is taken against), `advantages` and `mask`. The logprobs the function gets are 0 off the targets. The loss's metrics go in the step's row, each as `loss_<name>`. A loss of your own takes no `loss_config`, so it holds its own settings, as `functools.partial` does. It costs one forward pass more than Tinker's built-in losses, and it runs on every provider.
