# Architecture

A run trains a model on what it did as an agent. Each step, the recipe takes a few tasks and runs the agent on each of them several times, inside the harness it will be used in. Every attempt is graded by the task's own tests, and the model trains on the tokens it sampled. This page follows one step of the `grpo` recipe through the code.

[![One step of the grpo recipe. shipyard run reads run.toml and trainer.py. The trainer rolls tasks out on Harbor, where each sandbox holds the task, the modules and the harness. The harness calls harness-proxy, which samples from the Training API and records the tokens and logprobs. The rewards and the token records make the groups, which the trainer scores and passes to update, and the Training API's trainer updates the weights the sampler serves. Harbor's jobs, the proxy's requests and the Training API's usage are logged in the run's directory.](images/architecture.svg)](images/architecture.svg)

The numbers in the figure follow a step in order: the run starts, the agent samples its rollouts, the groups come back and are scored, the model is updated, and the step is logged.

## Config and trainer

The recipe's config is `recipes/grpo/run.toml`:

```toml
--8<-- "recipes/grpo/run.toml"
```

Its trainer is `recipes/grpo/trainer.py`:

```python
--8<-- "recipes/grpo/trainer.py"
```

The config names the models by role, such as `[models.agent]`, the tasks in `[data]`, how the trials run in `[rollout]`, and the recipe's own keys in `[recipe]`, which the trainer declares in its `Recipe` class. `shipyard run` checks the config against that class before anything opens, so a missing or misspelled key stops the run at once. The [configuration reference](reference/configuration.md) lists every key.

The trainer holds the algorithm and nothing else. `Trainer`, which it subclasses, runs the loop around it. It opens the models and the proxy, calls `step` once per step, and evaluates on schedule. It also saves checkpoints, writes the run's rows, and closes everything when the run ends or fails.

## draw, rollout, update

A recipe's `step` makes three calls.

`draw()` gives out the next batch of tasks. The run's lender holds the training tasks and gives them out in a seeded order, each pass over them shuffled again. A task stays out until its group completes. A recipe may put a task back, so it is given out again before new ones, or retire it, so it is given out no more. What the lender has given out is part of the run's state, so a resume carries on from the same place.

`rollout(tasks, model=..., harness=..., attempts=...)` runs the model on each task `attempts` times, as one Harbor job, and returns a group per task. Each trial starts a sandbox from the task's image, installs the harness, and runs the agent on the task's instruction. When the agent stops, the task's tests run, and their reward is the trial's verdict. A trial whose sandbox, grader or model server failed is masked: it has no reward, and nothing trains on it, since its outcome says nothing about the agent.

Between the two, the recipe scores the groups: it gives each sequence its advantages. GRPO gives each trial its reward less its group's mean, and skips a group whose trials all scored the same, since it has nothing to teach. Most recipes differ mainly in how they score.

`update(model, groups)` trains the model on every sequence that has advantages, then publishes its new weights, so the calls that start after it sample them. It trains with one of Tinker's losses, `importance_sampling` by default, or with a loss the recipe writes itself (see [Custom losses](recipes.md#custom-losses)).

## Model calls

The harness calls the model the way it would call OpenAI's or Anthropic's API. Each call goes to harness-proxy, a model server that the run starts on its own machine. A sandbox elsewhere, such as Modal's, reaches it through a Cloudflare tunnel.

The proxy renders the conversation into tokens with the model's renderer and samples the reply from the model's session. It records the reply's token ids and logprobs, and the weights that answered. When the trial ends, the run closes it on the proxy and takes those records, which become the trial's sequences.

The proxy makes the update exact. A harness sends the whole conversation with every call, as text, and tokenizing a past reply again does not always give back the tokens the model sampled. So when a call's history quotes one of the proxy's own replies, the proxy bridges the call: it builds the prompt from the tokens it sampled for that reply, not from its text. The sequence an update trains on then holds exactly what the model read and wrote, and the logprobs it is compared against are the sampler's own. Where the history cannot be bridged, for example because the harness changed the reply, the proxy renders it afresh, and a call whose prompt does not extend the earlier tokens starts a new sequence. A trial has more than one sequence when its harness runs sub-agents or compacts its history.

The [harness-proxy](harness-proxy.md) page says more about the proxy, the records it keeps and the rules it can check.

## Weights, lag and evaluation

Each call takes the weights its model published last when the call starts. In `grpo`, a step's rollout finishes before its update starts, so every call of a step is answered by the same weights. A recipe that overlaps its rollouts with its updates, such as `dapo-async`, has groups whose calls straddle an update. `model.lag(group)` says how many times the model has published new weights since the oldest ones that answered the group, and the recipe decides what to do with a group that lags too far.

With a test set in `[data] test`, the run evaluates every `[recipe] evaluate_every` steps and after the last. The recipe's `evaluate` rolls the test tasks out, every call answered by the weights being measured, and nothing trains on them. The evaluation gets a row of its own in `metrics.jsonl`, its fields prefixed `eval_`.

## Checkpoints and resume

The run saves a checkpoint every `[checkpoints] every` steps and when it ends. A checkpoint is the run's state, together with each trained model's training state and sampler weights, and `checkpoints.jsonl` has a row for each one. `shipyard resume runs/<run>` starts a new run from the last checkpoint, or from the one `--tag` names, and the lender gives out the tasks that were out first. To start a new run from a trained model instead, name its training state in `[models.<role>] from_checkpoint`.
