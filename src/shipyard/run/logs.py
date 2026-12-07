from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean, pstdev
from typing import TYPE_CHECKING, Any

from shipyard.groups import Group
from shipyard.records import cached
from shipyard.run import files
from shipyard.run.costs import (
    UNKNOWN,
    Costs,
    billed_by,
    billed_tokens,
    counted,
    filed,
    reported,
    sandbox_seconds,
)

if TYPE_CHECKING:
    from harness_proxy.wire import Record
    from shipyard.config import Config
    from shipyard.groups import Trial
    from shipyard.jobs.engine import Job

#: Keys of a step's row, in order, before the recipe's own `metrics`. A key with no value is
#: left out.
ROW = (
    "step",
    "trained",
    "jobs",
    "groups",
    "trials",
    "graded",
    "masked",
    "uniform",
    "sequences",
    "train_tokens",
    "reward_mean",
    "reward_spread",
    "sampled_mean",
    "kl_v1",
    "kl_v2",
    "entropy",
    "learning_rate",
    "substeps",
    "loss",
    "update_seconds",
)
#: What an evaluation's fields are prefixed with in its own row.
EVAL = "eval_"


class Wandb:
    """The wandb run the rows and costs are mirrored to, grouped with the runs of its chain. It
    records no system metrics of the machine the run starts from."""

    def __init__(self, config: Config, directory: Path) -> None:
        try:
            import wandb
        except ImportError:
            raise ImportError("[logging.wandb] needs wandb: install shipyard-rl[wandb]") from None
        table = config.logging.wandb
        origin = files.read_json(directory / files.RUN).get("origin") or {}
        self.run = wandb.init(
            project=table.project,
            entity=table.entity,
            id=directory.name,
            name=directory.name,
            group=origin.get("first", directory.name),
            reinit="create_new",
            dir=directory,
            config=config.model_dump(mode="json"),
            # The machine the run starts from is someone's own: its metrics are not the run's.
            settings=wandb.Settings(x_disable_stats=True),
        )

    def log(self, row: Mapping[str, Any]) -> None:
        """Mirror a row's numbers at its step: a step's as they are, an evaluation's under
        `eval/`."""
        numbers = {
            (f"eval/{key.removeprefix(EVAL)}" if key.startswith(EVAL) else key): value
            for key, value in row.items()
            if isinstance(value, int | float) and key != "step"
        }
        if numbers:
            self.run.log(numbers, step=row["step"])

    def costs(self, costs: Costs) -> None:
        self.run.summary["costs"] = costs.to_dict()

    def close(self, error: BaseException | None) -> None:
        self.run.finish(exit_code=0 if error is None else 1)


class Logs:
    """The run's logs: the rows of its jobs, steps and requests, its usage ledger, and its costs."""

    def __init__(
        self,
        config: Config,
        directory: Path,
        *,
        step: Callable[[], int | None] = lambda: None,
    ) -> None:
        self.directory = Path(directory)
        #: The step a spend happens in, as the trainer counts it.
        self._step = step
        self.wandb = Wandb(config, self.directory) if config.logging.wandb is not None else None
        self.sandbox = config.rollout.sandbox
        self.jobs_dir = Path(config.rollout.jobs_dir)
        #: Tokens by provider and model, and sandbox seconds: the run's own.
        self.costs = Costs()
        self._next = 0

    def reserve(self) -> str:
        """Reserve the next job name, `<run>-NNNN`, by creating its directory."""
        name = f"{self.directory.name}-{self._next:04d}"
        try:
            (self.jobs_dir / name).mkdir(parents=True)
        except FileExistsError:
            raise FileExistsError(f"job {name} is taken: {self.jobs_dir / name} exists") from None
        self._next += 1
        return name

    def job(self, job: Job, endpoint: Any) -> None:
        """Write a judged job's row and its model calls' rows, and add its tokens to the costs.
        The row names the weights that answered the job's calls, in the order the model
        published them; none for a base model's calls or a provider's."""
        trials = job.trials
        served = any(one.records.recorded for one in trials)
        provider, model = endpoint.provider or UNKNOWN, endpoint.model or UNKNOWN
        if served:
            tokens, noted = billed_tokens(trials, provider, model)
        else:
            tokens, noted = reported(trials, billed_by(trials) or provider, model), {}
        timed, seconds = sandbox_seconds(trials)
        verdicts = [one.verdict for one in trials if one.verdict is not None]
        masked = Counter(one.mask for one in verdicts if one.mask is not None)
        exceptions = Counter(one.ended for one in verdicts if one.ended is not None)
        # What the job spent is in its `usage.jsonl` rows, filed under its name.
        row = {
            "job": job.name,
            "dir": str((self.jobs_dir / job.name).resolve()),
            "purpose": job.purpose,
            "role": job.role,
            **({"harness": job.harness.name} if job.harness is not None else {}),
            **({"renderer": job.renderer} if job.renderer is not None else {}),
            "trials": len(job.trials),
            "step": job.step,
            "tasks": len({one.task for one in job.trials}),
            **({"modules": job.modules.digest} if job.modules is not None else {}),
            "graded": sum(one.reward is not None for one in verdicts),
            "masked": sum(masked.values()),
            **({"masked_by": dict(masked)} if masked else {}),
            **({"exceptions": dict(exceptions)} if exceptions else {}),
            "backend": endpoint.kind or UNKNOWN,
            **({"weights": answered} if (answered := answering(trials, endpoint)) else {}),
            **{key: value for key, value in noted.items() if value},
        }
        files.append(self.directory / files.JOBS, row)
        for trial in (one for one in trials if one.records.recorded):
            reusable = trial.records.reusable
            for item in trial.records:
                call = request(job.name, trial, item, reusable.get(item.seq, 0))
                files.append(self.directory / files.REQUESTS, call)
        about = {"step": job.step, "role": job.role, "job": job.name}
        for billed, models in tokens.items():
            for name, counts in models.items():
                self._spent(about, billed, name, counts)
        ran = {"sandbox": self.sandbox, "trials": timed, "seconds": seconds}
        files.append(self.directory / files.USAGE, {**_known(about), **ran})
        self.costs.add_sandbox(self.sandbox, timed, seconds)
        self._write_costs()

    def spend(self, role: str, provider: str, model: str, /, **counts: int) -> None:
        """File the tokens `role` spent on a provider's model in the usage ledger and the costs."""
        if self._spent({"step": self._step(), "role": role}, provider, model, counts):
            self._write_costs()

    def _spent(
        self, about: Mapping[str, Any], provider: str, model: str, counts: Mapping[str, int]
    ) -> bool:
        """Append a row of tokens to the ledger and the costs; False when nothing was spent."""
        found = counted(counts)
        if not found:
            return False
        model = filed(provider, model)
        row = {**_known(about), "provider": provider, "model": model, **found}
        files.append(self.directory / files.USAGE, row)
        self.costs.add(provider, model, **found)
        return True

    def step(
        self,
        index: int,
        groups: Sequence[Group],
        updates: Mapping[str, Any],
        metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Write a step's row, and return it: its groups, its updates by role, and `metrics`.
        The update of the one model a step trained is written as it is; a step that trained
        several prefixes each one's fields with its role."""
        graded = [one for group in groups for one in group.graded]
        spreads = [pstdev(group.rewards) for group in groups if len(group.rewards) > 1]
        trained = {role: _fields(update) for role, update in updates.items()}
        row: dict[str, Any] = {
            "step": index,
            "trained": bool(trained),
            "jobs": list(dict.fromkeys(one.job for group in groups for one in group.trials)),
            "groups": len(groups),
            **tally(groups),
            "uniform": sum(1 for group in groups if group.graded and not group.is_scored),
            "reward_spread": fmean(spreads) if spreads else None,
            "sampled_mean": fmean(one.sampled_tokens for one in graded) if graded else None,
            **(next(iter(trained.values())) if len(trained) == 1 else {}),
        }
        kept = {key: value for key in ROW if (value := row.get(key)) is not None}
        if len(trained) == 1:  # the metrics of a loss of the recipe's own, after the row's
            kept |= {key: value for key, value in row.items() if key.startswith("loss_")}
        if len(trained) > 1:
            for role, fields in trained.items():
                kept |= {f"{role}_{key}": value for key, value in fields.items()}
        own = {(f"recipe_{key}" if key in kept else key): value for key, value in metrics.items()}
        written = {**kept, **own}
        self._row(written)
        return written

    def evaluation(self, evaluation: Any) -> dict[str, Any]:
        """Write an evaluation's row, and return it: what the test set came to, as `eval_`
        fields, at the step whose weights it measured. The run evaluates them beside the next
        step's update, so the row falls between that step's row and the next."""
        measured = {key: value for key, value in vars(evaluation).items() if key != "step"}
        row = {f"{EVAL}{key}": value for key, value in measured.items() if value is not None}
        written = {"step": evaluation.step, **row}
        self._row(written)
        return written

    def _row(self, row: Mapping[str, Any]) -> None:
        files.append(self.directory / files.METRICS, dict(row))
        if self.wandb is not None:
            self.wandb.log(row)

    def close(self, error: BaseException | None) -> None:
        """Finish the wandb run, if any. `error` is what stopped the trainer, or None."""
        if self.wandb is not None:
            self.wandb.close(error)

    def _write_costs(self) -> None:
        files.write_json(self.directory / files.COSTS, self.costs.to_dict())
        if self.wandb is not None:
            self.wandb.costs(self.costs)


def said(row: Mapping[str, Any], steps: int, seconds: float) -> str:
    """Return the line the console says a step with, from its row: what its trials came to and
    its update, of `steps` in all, taken in `seconds`. Its metrics.jsonl row holds the rest."""
    trials, graded = row.get("trials", 0), row.get("graded", 0)
    reward = row.get("reward_mean")
    parts = [
        f"reward {reward:.3f}" if reward is not None else "no trial graded",
        f"{graded} of {trials} trials graded",
    ]
    if row.get("masked"):
        parts.append(f"{row['masked']} masked")
    if row.get("uniform"):
        parts.append(f"{row['uniform']} of {row['groups']} groups with nothing to train")
    if row.get("train_tokens"):
        took = row.get("update_seconds")
        update = f" in {duration(took)}" if took is not None else ""
        parts.append(f"trained on {_count(row['train_tokens'])} tokens{update}")
    if row.get("kl_v1") is not None:
        parts.append(f"kl {row['kl_v1']:.2g}")
    return f"step {row['step']} of {steps}: {', '.join(parts)}; took {duration(seconds)}"


def evaluated(row: Mapping[str, Any]) -> str:
    """Return the line the console says an evaluation with, from its row."""
    reward = row.get(f"{EVAL}reward_mean")
    graded, trials = row.get(f"{EVAL}graded", 0), row.get(f"{EVAL}trials", 0)
    found = f"reward {reward:.3f}" if reward is not None else "no trial graded"
    masked = f", {row[f'{EVAL}masked']} masked" if row.get(f"{EVAL}masked") else ""
    return f"evaluation of step {row['step']}: {found}, {graded} of {trials} trials graded{masked}"


def spent(costs: Costs) -> str:
    """Return what `costs` came to, as the console says it at a run's end: the tokens of each
    provider's models, and each sandbox's trials and hours; `costs.json` holds them by kind."""
    found = [
        f"{_count(sum(counts.values()))} tokens of {model} on {provider}"
        for provider, models in costs.tokens.items()
        for model, counts in models.items()
    ]
    found += [
        f"{int(held['trials'])} trials in {name} over {duration(held['seconds'])}"
        for name, held in costs.sandboxes.items()
        if held.get("trials")
    ]
    return "; ".join(found) or "nothing"


def _count(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M"
    if tokens >= 10_000:
        return f"{tokens / 1_000:.0f}k"
    return f"{tokens:,}"


def duration(seconds: float) -> str:
    """Return `seconds` as a run's lines say a wait: in seconds, minutes or hours."""
    if seconds >= 5400:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 90:
        return f"{seconds / 60:.1f} min"
    return f"{seconds:.0f} s"


def _known(about: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in about.items() if value is not None}


def _fields(update: Any) -> dict[str, Any]:
    """Return an update's fields as a step's row holds them: all but its role, and those with a
    value; the metrics of a loss of the recipe's own each as `loss_<name>`."""
    fields = {
        key: value
        for key, value in vars(update).items()
        if key not in ("role", "loss_metrics") and value is not None
    }
    return fields | {f"loss_{key}": value for key, value in update.loss_metrics.items()}


def tally(groups: Sequence[Group]) -> dict[str, Any]:
    """Return what the groups' trials came to: how many ran, were graded and were masked, and
    the graded ones' mean reward, None when none was graded."""
    graded = [one for group in groups for one in group.graded]
    trials = sum(len(group.trials) for group in groups)
    return {
        "trials": trials,
        "graded": len(graded),
        "masked": trials - len(graded),
        "reward_mean": fmean(one.reward or 0.0 for one in graded) if graded else None,
    }


def answering(trials: Sequence[Trial], endpoint: Any) -> list[str]:
    """Return the weights that answered the trials' calls, each once, in the order `endpoint`'s
    model published them; a base model's calls name none."""
    found = {
        item.weights: None
        for one in trials
        if one.records.recorded
        for item in one.records
        if item.weights is not None
    }
    order = {weights: at for at, weights in enumerate(getattr(endpoint, "published", ()))}
    return sorted(found, key=lambda weights: order.get(weights, len(order)))


def request(job: str, trial: Trial, item: Record, reusable: int) -> dict[str, Any]:
    """Return the `requests.jsonl` row of one model call the proxy served the trial, with
    `reusable`, the prompt tokens a prefix cache could have read for it (`Records.reusable`)."""
    return {
        "job": job,
        "trial": trial.name,
        "call": item.seq,
        "prompt_tokens": len(item.prompt_token_ids),
        "cached_tokens": cached(item),
        "reusable_tokens": reusable,
        "completion_tokens": len(item.completion_token_ids),
        "stop_reason": item.stop_reason,
        "sample_ms": round(float(item.sample_ms), 1),
        "weights": item.weights,
        "request_id": item.request_id,
        "bridged": item.bridged,
        "error": item.error,
    }
