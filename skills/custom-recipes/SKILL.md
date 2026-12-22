---
name: custom-recipes
description: Shipyard recipes: the run.toml config and the Trainer subclass whose step a run takes, written from draw, rollout and update and the recipe's own scoring. Use when post-training a model with shipyard, or writing or changing a recipe.
---

# Custom recipes

A **recipe** is a folder of two files: `run.toml`, the **config** holding every setting of a run, and `trainer.py`, defining one `Trainer` subclass that holds the algorithm. `shipyard run <folder>` checks the config against the trainer before anything opens, runs it, and writes the run to `runs/<folder>__<id>/`.

Start from the shipped recipe closest to your algorithm; `shipyard init` copies them into `./recipes`, each a worked example:

| Recipe | Algorithm | Shows |
| --- | --- | --- |
| `grpo` | RL on the tests' rewards: each reward less its group's mean | the plain `step` and `score` |
| `dapo` | RL with rewards normalized per group, every prompt weighing the same | `substeps`, a clipped loss, scaling advantages per group |
| `dapo-async` | `dapo` with its rollouts overlapping its updates | an asynchronous loop: workers under `spawn`, a queue, groups taken in the order they finished, a staleness rule on `lag` |
| `rft-async` | rejection-sampling fine-tuning: cross-entropy on correct rollouts, the agent's own or a teacher's | `loss="cross_entropy"`, one model sampling for another, weights as a mean over the kept tokens |
| `opd` | on-policy distillation: each token's advantage is the teacher's logprob less the agent's | a second model, scored with `logprobs` |
| `gepa` | a search over the prompt and skills, no weight update | modules, a model asked for text through a Harbor task (`reflect.py`) |

## run.toml

| Table | Holds |
| --- | --- |
| `modules` (a top-level key) | a folder of `PROMPT.md` and `skills/<name>/SKILL.md`, relative to the config, that every trial carries |
| `[models.<role>]` | one table per model the recipe reads, by **role** (`agent`, `teacher`, ...): `model`; `provider`, `tinker` (default), `together`, `baseten` or `fireworks`, which a run can train, or an API such as `anthropic`, which it only calls; `from_checkpoint`; `renderers`; for a model the recipe trains, `learning_rate` (required), `warmup`, `lora_rank`, and `seed`, its adapter's, or a list of them, which starts a run for each, together; on Together, `sampler_replicas`, the model's own (0 for one only scored); sampling: `temperature`, `max_tokens`, `max_context`, ... |
| `[data]` | `train` and `test`, dataset names: folders of Harbor tasks under `./tasks`; `batch_size`, tasks a step; `seed` |
| `[rollout]` | how trials run: `sandbox` (`docker` on this machine, or a cloud one such as `modal`), `concurrency` (trials sampling at once), `sandboxes` (trials alive at once, getting ready or running tests while others sample), `timeout`, `setup_timeout`, `secrets` |
| `[recipe]` | `steps`, `substeps`, `evaluate_every`, `grade_timeouts`, and the trainer's own keys, such as its `harness` and `group_size` |
| `[checkpoints]` | `every` this many steps; `ttl_hours` a save lives |
| `[logging.wandb]` | `project`, `entity` |

- Every table refuses keys it does not know, and a key that moved says where to. `shipyard run` lists every problem in the config before anything opens, so its message answers what a key may be. Every key, with a comment on each, is in `shipyard/config.py` in the installed package.
- Any key can be set for one run: `shipyard run recipes/mine --data.batch_size 2 --recipe.steps 1`. The run's own `run.toml` keeps the overrides, so a resume does too.
- A harness is `"pi@0.85.1"`, a name pinned at a version, or a table with `name`, `env`, `kwargs` and `user`.
- `user = { model = "anthropic/claude-haiku-5-5", max_turns = 10 }` in a harness's table gives its trials a simulated user: that model reads the task's instruction as its own private goal and talks to the harness, which sees only its messages, until it is satisfied or has sent `max_turns`. The model is named as litellm names it and called from this machine, with its provider's key. The harness must be one Harbor can resume, such as `pi`, `claude-code` or `opencode`, and the tasks have one step. Each trial keeps the conversation in `conversation.json`.
- `[rollout.secrets]` leases per-trial credentials: `NAME = "POOL"` gives each trial in flight one value of this machine's variable `POOL` (values separated by commas or whitespace) as `NAME`, in its sandbox and its verifier, so no more trials run at once than `POOL` holds.

## Trainer

```python
from collections.abc import Sequence
from pathlib import Path

from shipyard import Config, Group, Harness, Trainer


class MyTrainer(Trainer):
    class Recipe(Trainer.Recipe):
        harness: Harness  # no default: run.toml must set it, under [recipe]
        group_size: int
        coef: float = 1.0

    class State(Trainer.State):
        solved: dict[str, int] = {}  # each field has a default

    def __init__(self, config: Config, directory: Path) -> None:
        super().__init__(config, directory)
        self.agent = self.models["agent"]  # [models.agent]
        self.agent.training = True  # this run trains it
        self.teacher = self.models["teacher"]  # [models.teacher], only scored with

    async def step(self) -> None:
        groups = await self.rollout(
            self.draw(),
            model=self.agent,
            harness=self.recipe.harness,
            attempts=self.recipe.group_size,
            modules=self.state.modules,
        )
        await self.score(groups)
        await self.update(self.agent, groups)

    async def score(self, groups: Sequence[Group]) -> None: ...
```

- `trainer.py` defines one `Trainer` subclass. Its folder loads as a package, so helper files beside it import relatively: `from .helpers import shaped`.
- `Recipe` declares the recipe's own `[recipe]` keys. A nested table such as `[recipe.reflector_harness]` is a field typed by a pydantic model, as gepa's `reflector_harness: Harness`.
- The recipe writes `step`, and `evaluate(self, tasks) -> list[Group]` when the config has `[data] test`; `score` is the recipe's own method, called from its `step`. The run refuses a trainer missing either.
- Read every model the config names in `__init__`, as `self.models[role]`, and set `training = True` there on each one the recipe trains: the run refuses a model the recipe never reads, a model in training with no `learning_rate`, and `training` set once the run has opened the model.
- On the trainer: `self.recipe`, the `[recipe]` table as your `Recipe`; `self.config`, the whole `run.toml`; `self.state`, your `State`; `self.models`; `self.lender.train` and `.test`, every task path.
- The run does the rest. It opens each model and the proxy, calls `step` `[recipe] steps` times, evaluates the test set every `evaluate_every` steps from step 0 and after the last, checkpoints every `[checkpoints] every` steps and at the end, and writes a row per step, and one per evaluation at the step whose weights it measured, to `metrics.jsonl`. An evaluation runs beside the next step's `update`, every call of its trials on the weights it measures, so `update` is where a recipe's step lets it run; on Together, which serves one version, `update` serves its new weights once the evaluation has finished.

## The primitives

### draw

`self.draw()` returns the next batch: `[data] batch_size` task paths, shuffled once per pass over the tasks with `[data] seed`; `self.draw(1)` one task. A task is out until a rollout returns its group, and the state keeps what is out, so a resumed run gives those first and goes on in the same order. `self.lender.back(task)` gives a task out again before new ones; `self.lender.retire(task)` gives it out no more, as for one the agent always solves.

Override it for a curriculum: return any list of task directories, such as some of `self.lender.train`, and keep what the choice reads (counts, scores) in your `State`. A task's instruction is readable before any rollout, at `task / "instruction.md"`.

### rollout

`await self.rollout(tasks, model=..., harness=..., attempts=..., modules=...)` runs `model` on each task `attempts` times through `harness`, in Harbor sandboxes, as one job, and returns a `Group` per task, in order. Each group holds `attempts` **trials**, each graded by the task's tests.

- `modules=`: `self.state.modules` for the run's own prompt and skills, `None` for none, or any `Modules`.
- `renderer=`: one of the model's `renderers`; a model with several must be given one.
- `purpose=`: the job's label: `training` unless `evaluate` makes the rollout, or one you name.
- A recipe that wants several harnesses or renderers runs several rollouts, at once with `asyncio.gather`, and puts their groups together as it means them.
- Any model the run holds can be rolled out, a provider's model through its harness with the harness's own credentials. To ask a model for text, write a Harbor task (`instruction.md`, `task.toml`, `environment/`, `tests/`) whose tests copy what the model wrote into the trial's `verifier/`, roll it out, and read it back from `trial.dir / "verifier"`: gepa's `reflect.py`.

Roll a batch out in one call, or one task a call from a loop of your own: shipyard keeps up to `[rollout] sandboxes` trials alive and `[rollout] concurrency` of them sampling, an evaluation's trials first, and raises once as many trials in a row as sample at once reached no model.

Each model call takes the weights the model published last when the call starts, so a trial that outlives an `update` is answered by the weights before it and after. `seq.weights` names the weights that answered each of a sequence's spans, and `model.lag(group)` counts the times the model published since the oldest weights that answered the group's graded trials: 0 for a group of the weights it serves now. A loop that overlaps rollouts with updates reads it to drop or down-weight stale groups.

A trial offers `reward`, `graded`, `sequences`, `sampled_tokens`, `instruction`, `transcript`, `steps` (Harbor's trajectory), `test_output`, `result` (Harbor's `result.json`, every key of the verifier's rewards under `verifier_result.rewards`) and `dir`. Its `transcript` includes the prompt and skills it carried, and `test_output` can print the tests' expected answers: filter both before a model reads them.

### score

Scoring sets the **advantages**: a number per target token of each sequence, which `update` trains on. A trial's **sequences** are the chains of model calls it made, as the token ids the model read and sampled; `seq.targets` are the positions it sampled. A sequence trains only once it has advantages.

- Per trial: `trial.set_advantage(x)` gives every target token of every sequence `x`. It rewrites them all, so call it before adding advantages of your own.
- Per token: `seq.advantages = tensor`, one value per target.
- From a model: `await model.logprobs(seqs)` returns each sequence's logprob at every target, as a tensor, for any model on Tinker, Together, Baseten or Fireworks the run holds; it reads the agent's token ids, so it shares the agent's tokenizer.
- From a group: `group.graded`, `group.rewards`, `group.reward_variance`, `group.centered_rewards`.
- `self.metrics["name"] = value` adds a number to this step's row.

### update

`await self.update(model, groups, loss=..., loss_config=...)` trains `model` on every sequence with advantages, then serves its new weights, which every call that starts from then on takes, an evaluation's excepted. It returns what it trained, or None when nothing was scored. Pass it every group the step took, the ones it drops included: the step's row counts what it was passed, scored or not.

- `loss`: `importance_sampling` (the default); `ppo` and `cispo`, which take `clip_low_threshold` and `clip_high_threshold`, bounds on the ratio itself such as 0.8 and 1.2; `dro`, which takes `beta`; `cross_entropy`, which weighs each target by its advantage: supervised fine-tuning, with advantage 1 on what to imitate.
- `loss` may also be a loss of your own, on every provider: a function `(data, logprobs) -> (loss, metrics)`, as Tinker's `forward_backward_custom` takes one, that returns a scalar to minimize, differentiable in `logprobs`. `data` holds a datum per sequence of the training pass, whose `loss_fn_inputs` hold, per position, `target_tokens`, `logprobs` (what the ratio is taken against: the sampler's), `advantages` and `mask` (1 at the targets); `logprobs` holds, per datum, the logprob the model being trained gives each position, 0 off the targets. It takes no `loss_config`: bind its settings with `functools.partial`. Its metrics go in the step's row as `loss_<name>`. Each pass costs a forward pass more than a built-in loss's.
- `[recipe] substeps`: optimizer steps per update, each on a share of the groups, whole groups each; the model's `learning_rate` and `warmup`; `ADAM = tinker.AdamParams(...)` as a class attribute.

A sequence-level ratio, as GSPO takes, is one no built-in loss has:

```python
def gspo(data, logprobs, eps=3e-4):
    """GSPO: a sequence's ratio is its tokens' mean, clipped as one, at its mean advantage."""
    ratios, advantages = [], []
    for datum, new in zip(data, logprobs, strict=True):
        inputs = {key: value.to_torch() for key, value in datum.loss_fn_inputs.items()}
        mask, tokens = inputs["mask"], inputs["mask"].sum().clamp(min=1)
        ratios.append(((new - inputs["logprobs"]) * mask).sum().div(tokens).exp())
        advantages.append((inputs["advantages"] * mask).sum() / tokens)
    ratio, advantage = torch.stack(ratios), torch.stack(advantages)
    clipped = ratio.clamp(1 - eps, 1 + eps)
    return -torch.min(ratio * advantage, clipped * advantage).sum(), {"ratio": ratio.mean().item()}

await self.update(self.agent, groups, loss=functools.partial(gspo, eps=4e-4))
```

Update each model in training once a step: each call takes its optimizer steps, serves new weights and advances the warmup. The loss sums over tokens, so a long sequence weighs more than a short one; to weigh every group the same, scale its advantages, as dapo's `step` does. The ratio is taken against the sampler's logprobs, which the proxy recorded as the model sampled. `cross_entropy` takes no ratio, so nothing is scored first: a model trains on another's sequences at the cost of the training pass alone, as `rft-async` does with a teacher's.

### spawn

`self.spawn(coroutine)` runs a coroutine as a task the run owns, beside the steps, and returns it: a worker that keeps rolling tasks out while the steps update, as an asynchronous loop needs, or any work a step awaits later. Spawn from `step`, once the run has started. `dapo-async` is the loop to copy: its first step spawns the workers, which hand their groups to the steps through a queue.

- If it raises, the run fails at once with its error, even while a step waits on what it would have handed over.
- When the run ends, it cancels the ones still running before the final checkpoint: their trials close, and the tasks they drew stay out, for a resume to give out first. A group a worker finished that no step passed to `update` is lost; its task comes back in a later pass.

## Additional information

### Graded and masked trials

A trial is **masked** when its outcome says nothing about the agent: the sandbox, the grader or the model's server failed, or Harbor cut it at its timeout (`[recipe] grade_timeouts = true` grades those instead). A masked trial has no reward and no sequences, and `group.graded`, `group.rewards` and the row's `graded` leave it out. A group can hold fewer graded trials than its attempts, or none, so compute group statistics, and counts per task, over its graded trials. The row's `trials`, `graded` and `masked` show how many each step lost.

### Recipe state and resuming

What a recipe learns across steps (a bank, a curriculum's counts, a search's best) lives in its `State` fields. Every checkpoint saves `self.state`, and `shipyard resume runs/<run>` starts a new run from the last checkpoint, `--tag step-<n>` from another. A field needs a default and a JSON value. A plain attribute starts empty again on a resume.

### Models

Every model comes from the config by role, as `self.models[role]`, and does nothing until the run starts and binds it; using one before raises "not connected yet". Its role names its lane in the proxy and its rows in `usage.jsonl`.

| Model | Runs on | `logprobs` | Trains |
| --- | --- | --- | --- |
| on Tinker, Together, Baseten or Fireworks | a session on its training service, served through its lane of the run's proxy | yes | while `training` |
| behind a provider's API, such as `provider = "anthropic"` | the provider's API, with its harness's own credentials | no | no |

- `trainable` says whether a run could train it: a base model or a training state on Tinker, Together, Baseten or Fireworks. Weights saved for sampling (`.../sampler_weights/...`) are served and scored as they are.
- `budget` is the most tokens one trial may sample, once the model is served.

### Modules

`modules` names a folder of `PROMPT.md` and `skills/<name>/SKILL.md`, which every trial carries into its harness. `Modules.read(folder)` reads one; `modules.texts` and `modules.with_texts({...})` read and replace their texts, raising `Inadmissible` for text a harness cannot be given; `self.keep(modules, "best")` writes them into the run; setting `self.state.modules` changes what the next rollouts carry.

### Task hooks

A task can carry a `hooks.py` beside its `task.toml`: code the run executes on this machine, outside the sandboxes, at events of each of the task's trials, such as setting up an outside system before the agent starts and tearing it down once the trial is done. Every recipe runs a task's hooks; the config names none.

- A hook is `async def <event>(event: TrialHookEvent)`, named after one of Harbor's trial events: `start`, `environment_start`, `agent_start`, `agent_end`, `verification_start`, `end` or `cancel`. Helpers start with `_`. Any other public function, or a hook that is not `async`, stops the run before anything opens.
- `event.config` is the trial's own Harbor config: its leased secrets are in `event.config.environment.env`, its folder is `Path(event.config.trials_dir) / event.config.trial_name`, and a value set in `event.config.verifier.env` reaches that trial's verifier alone, never its agent.
- Harbor's rules apply. A hook that raises at `start` skips `end`; one that raises at `environment_start` masks its trial, and `end` still runs, so set-up belongs there; one that raises at `end` leaves the grade as it was. A hook has no time limit of its own, so bound what it waits on.
- The run logs each hook it runs and how it ended.

### The step's row

`metrics.jsonl` holds a row per step, counting the groups the step passed to `update`, wherever they were rolled out: `trained`, `jobs` (the jobs they came from), `groups`, `trials`, `graded`, `masked`, `uniform` (groups with graded trials and nothing to train), `sequences`, `reward_mean`, `reward_spread`, `sampled_mean`, and the update's `train_tokens`, `kl_v1`, `kl_v2`, `entropy`, `learning_rate`, `substeps`, `loss` and `update_seconds`, and the metrics of a loss of your own as `loss_<name>`; a step that trained several models prefixes each one's update fields with its role. After an evaluation it holds `eval_` fields, and then `self.metrics`, which starts empty each step; a key that matches one of these is written as `recipe_<key>`.

`jobs.jsonl` holds a row per rollout, under the step it ran in, with `weights`: the weights that answered its calls, in the order the model published them. An evaluation's name the weights it measured.

### Checking a recipe

1. `shipyard run recipes/mine` refuses a wrong config, trainer or model before anything opens, listing every problem. Fix each until the run starts.
2. Run one small step, in the recipe's own sandboxes: `shipyard run recipes/mine --recipe.steps 1 --data.batch_size 2 --recipe.group_size 4`.

The recipe is checked when that run's `metrics.jsonl` holds one row with `graded` above 0 and `trained: true`. A row with `trained: false` and `uniform` equal to `groups` had nothing to learn, every group's rewards being equal: raise `group_size` or pick harder tasks, and run it again.
