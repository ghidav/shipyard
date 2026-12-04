from __future__ import annotations

import asyncio
import functools
import logging
import os
from collections.abc import Callable, Mapping
from collections.abc import Sequence as Values
from dataclasses import dataclass, field
from statistics import fmean
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import tinker
import torch
from tinker import TensorData
from tinker_cookbook.supervised.common import (
    create_rightshifted_model_input_and_leftshifted_targets,
)

from harness_proxy.backends.tinker import reaching
from harness_proxy.wire import Picture, model_input

if TYPE_CHECKING:
    from shipyard.groups import Sequence

logger = logging.getLogger(__name__)

#: The provider of a model Tinker serves.
TINKER = "tinker"
#: Seconds served sampler weights live: long enough to outlast the batch sampled from them,
#: short enough that a crashed run's leftovers expire on their own.
SERVE_TTL = 12 * 3600
#: LoRA rank a new adapter opens at when `[models.<role>] lora_rank` sets none (Tinker's default).
DEFAULT_LORA_RANK = 32


def lora_rank(rank: int | None) -> int:
    """Return the LoRA rank a new adapter opens at: `rank`, else `DEFAULT_LORA_RANK`."""
    return DEFAULT_LORA_RANK if rank is None else int(rank)


#: What names a training state in a `tinker://` path, the one thing a run trains from. Any other
#: path holds weights saved for sampling, which a run samples and scores: Tinker names them
#: `.../sampler_weights/...`, and a SkyRL server `tinker://<model>/<name>`.
TRAINING_STATE = "/weights/"
#: Most scoring requests sent to one sampling client at once.
LOGPROB_CONCURRENCY = 16


@dataclass(frozen=True)
class Loss:
    """One of Tinker's losses: the inputs it reads beside `target_tokens`, and its settings."""

    reads: tuple[str, ...]
    settings: frozenset[str] = frozenset()


#: The ratio against the sampler's logprobs, and each target's advantage.
_RATIO = ("logprobs", "advantages")
_CLIPPED = frozenset({"clip_low_threshold", "clip_high_threshold"})
#: Tinker's losses, which Together trains with too. `cross_entropy` weighs each target token by
#: its advantage; the clip thresholds bound the ratio itself, as 0.8 and 1.2 do.
LOSSES: dict[str, Loss] = {
    "importance_sampling": Loss(_RATIO),
    "ppo": Loss(_RATIO, _CLIPPED),
    "cispo": Loss(_RATIO, _CLIPPED),
    "dro": Loss(_RATIO, frozenset({"beta"})),
    "cross_entropy": Loss(("weights",)),
}


#: A loss of the recipe's own, as Tinker's `forward_backward_custom` takes one: given the datums
#: of a training pass and the logprob the model being trained gives each of their targets,
#: return a scalar to minimize, differentiable in those logprobs, and metrics of it.
CustomLoss = Callable[
    [list[tinker.Datum], list[torch.Tensor]], tuple[torch.Tensor, Mapping[str, float]]
]


def check_loss(loss: str | CustomLoss, settings: Mapping[str, float] | None) -> None:
    """Raise `ValueError` unless `loss` is one of Tinker's and takes each of `settings`, or a
    loss of the recipe's own, which takes none: it holds its own."""
    if callable(loss):
        if settings:
            got = ", ".join(sorted(settings))
            raise ValueError(
                f"a loss of the recipe's own takes no loss_config; got {got}: hold them in the "
                "loss, as functools.partial does"
            )
        return
    known = LOSSES.get(loss)
    if known is None:
        raise ValueError(f"no loss {loss!r}: the losses are {', '.join(LOSSES)}")
    unknown = sorted(set(settings or {}) - known.settings)
    if unknown:
        takes = ", ".join(sorted(known.settings)) or "no settings"
        raise ValueError(f"the {loss} loss takes {takes}; got {', '.join(unknown)}")


def reads(loss: str | CustomLoss) -> tuple[str, ...]:
    """Return the inputs `loss` reads beside `target_tokens`. A loss of the recipe's own is
    handed every one, the logprobs its ratio would be taken against among them."""
    return LOSSES[loss].reads if isinstance(loss, str) else (*_RATIO, "mask")


def loss_name(loss: str | CustomLoss) -> str:
    """Return the name a step's row gives `loss`: Tinker's, or the function's own."""
    while isinstance(loss, functools.partial):
        loss = loss.func
    return loss if isinstance(loss, str) else getattr(loss, "__name__", type(loss).__name__)


def starts_from(checkpoint: str | None, *, trains: bool) -> None:
    """Raise `ValueError` unless a model's `from_checkpoint` fits the run: a training state for
    a model the recipe trains, weights saved for sampling for one it only serves."""
    if checkpoint is None:
        return
    state = TRAINING_STATE in checkpoint
    if trains and not state:
        raise ValueError(
            f"from_checkpoint: {checkpoint} holds weights saved for sampling, and training goes "
            "on from a training state: name the checkpoint's `weights` path"
        )
    if not trains and state:
        raise ValueError(
            f"from_checkpoint: a model the recipe does not train is served from weights saved "
            f"for sampling, and {checkpoint} is a training state: name a kept checkpoint's "
            "`sampler` path"
        )


def backend(base_url: str | None = None) -> str:
    """Return the provider a Tinker server's tokens are billed to: `tinker` for Thinking
    Machines' own, `tinker@<host>` for the one at `base_url`, or at TINKER_BASE_URL for None."""
    host = urlsplit(base_url or os.environ.get("TINKER_BASE_URL") or "").hostname
    return f"{TINKER}@{host}" if host else TINKER


def tagged(run: str) -> dict[str, str]:
    """Return the tags of the run's Tinker sessions, so Tinker shows which run each is."""
    return {"shipyard_run": run}


def service_client(metadata: dict[str, str] | None = None, **server: str) -> Any:
    """Return a `tinker.ServiceClient` tagged `metadata`, on the `server` named, as `reaching`
    gives it, or on the one the environment names."""
    return tinker.ServiceClient(user_metadata=metadata, **server)


class TinkerClient:
    """A model's Tinker session: its training client, created on `open` when the recipe trains
    the model, or else a sampling client on its weights, which scores it."""

    #: The backend it reaches, as a job's row names it.
    kind = TINKER
    #: Whether what it saves lives only the TTL it is given.
    expires = True

    def __init__(
        self,
        model: str,
        *,
        run: str | None = None,
        from_checkpoint: str | None = None,
        lora_rank: int | None = None,
        restore_optimizer: bool = False,
        trains: bool = True,
        seed: int | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        service: Any = None,
    ) -> None:
        """Raise `ValueError` for a `from_checkpoint` the run cannot start from, and for an
        `api_key_env` that names a variable not set."""
        starts_from(from_checkpoint, trains=trains)
        self.model = model
        #: The seed of a new adapter's first weights; None for the server's own.
        self.seed = seed
        #: The server it is on, one that speaks Tinker's API, and the variable that holds its
        #: key; None for each the environment names (TINKER_BASE_URL, TINKER_API_KEY).
        self.base_url, self.api_key_env = base_url, api_key_env
        #: Who its tokens are billed to: `tinker`, or `tinker@<host>`.
        self.provider = backend(base_url)
        self.from_checkpoint = from_checkpoint
        self.lora_rank = lora_rank
        self.restore_optimizer = restore_optimizer
        #: Whether the run trains the model, so `open` creates a training client.
        self.trains = trains
        self.metadata = tagged(run) if run else None
        self.service = (
            service
            if service is not None
            else service_client(self.metadata, **reaching(base_url, api_key_env))
        )
        self.client: Any = None
        #: What scores the model when no training client holds it: a sampling client on its
        #: weights, `from_checkpoint`'s or the base model's.
        self.scorer: Any = None

    async def context_length(self) -> int | None:
        """Return the model's context length as Tinker's capabilities say it, read as the
        proxy's lane reads it when it opens, which opens nothing; None when they do not say."""
        from harness_proxy.backends.tinker import context_of

        return await context_of(self.service, self.model)

    async def open(self) -> None:
        """Create the training client: a new LoRA on the model, or the checkpoint's weights.
        A run that does not train the model opens a sampling client on its weights instead."""
        metadata, service = self.metadata, self.service
        try:
            await _server_has(service, self.model, trains=self.trains)
            if not self.trains:
                self.scorer = await _sampler(service, self.from_checkpoint or self.model)
                return
            if self.from_checkpoint:
                resume = (
                    service.create_training_client_from_state_with_optimizer_async
                    if self.restore_optimizer
                    else service.create_training_client_from_state_async
                )
                self.client = await resume(self.from_checkpoint, user_metadata=metadata)
            else:
                # A seed is sent only when the model names one, as a server that speaks
                # Tinker's API may not take the key.
                seeded = {} if self.seed is None else {"seed": self.seed}
                self.client = await service.create_lora_training_client_async(
                    base_model=self.model,
                    rank=lora_rank(self.lora_rank),
                    user_metadata=metadata,
                    **seeded,
                )
        except BaseException as failed:
            self.service = None
            await _quietly_closed(service, failed)
            raise

    async def fit(
        self,
        parts: Values[Values[tinker.Datum]],
        adam: tinker.AdamParams,
        rate: float,
        loss_fn: str | Custom,
        loss_config: Mapping[str, float] | None,
    ) -> list[list[float]]:
        """Run a training pass and an optimizer step on each part in turn, at learning rate
        `rate`, and return each datum's logprobs; each part is submitted before the one before
        it is read, so Tinker runs them back to back. A loss of the recipe's own trains through
        `forward_backward_custom`: a forward pass reads the logprobs, the loss and its gradient
        are taken here, and a backward pass weighs each target by that gradient."""
        params = adam.model_copy(update={"learning_rate": rate})
        config = dict(loss_config or {}) or None

        async def submit(part: Values[tinker.Datum]) -> tuple[Any, Any]:
            if isinstance(loss_fn, Custom):
                forward = await self.client.forward_backward_custom_async(
                    [custom(one) for one in part], loss_fn.on(part)
                )
            else:
                forward = await self.client.forward_backward_async(
                    [sent(one, loss_fn) for one in part], loss_fn=loss_fn, loss_fn_config=config
                )
            return forward, await self.client.optim_step_async(params)

        trained: list[list[float]] = []
        pending = await submit(parts[0])
        for index in range(len(parts)):
            following = await submit(parts[index + 1]) if index + 1 < len(parts) else None
            forward, optim = pending
            trained.extend(await _forward(forward))
            await optim.result_async()
            if following is not None:
                pending = following
        return trained

    async def compute_logprobs(
        self, sequences: Values[Sequence]
    ) -> tuple[list[list[float]], dict[str, int]]:
        """Return each sequence's logprobs at its targets, and the tokens that took by kind:
        one `cross_entropy` pass of the training client, or the scorer's when there is none."""
        if self.scorer is not None:
            return await sampled(self.scorer, sequences)
        data: list[tinker.Datum] = []
        for one in sequences:
            read, target_tokens = shifted(one.tokens, one.images)
            weights = TensorData.from_torch(torch.ones(read.length))
            inputs = {"target_tokens": target_tokens, "weights": weights}
            data.append(tinker.Datum(model_input=read, loss_fn_inputs=inputs))
        future = await self.client.forward_async(data, loss_fn="cross_entropy")
        result = await future.result_async()
        out: list[list[float]] = []
        for one, row in zip(sequences, result.loss_fn_outputs, strict=True):
            scored = _floats(row["logprobs"])
            out.append([scored[at - 1] if at > 0 else 0.0 for at in one.targets])
        return out, {"train": sum(int(one.model_input.length) for one in data)}

    async def serving(self) -> dict[str, str]:
        """Return what the proxy samples through beyond its default: the server the model is on
        and the variable that holds its key, where its table names them."""
        named = {"base_url": self.base_url, "api_key_env": self.api_key_env}
        return {key: value for key, value in named.items() if value}

    async def publish(self, tag: str) -> str | None:
        """Save the weights for sampling as `tag`, kept `SERVE_TTL`, and return their path. With
        no training client, return the weights served as they are: `from_checkpoint`'s, or None
        for the base model."""
        if self.client is None:
            return self.from_checkpoint
        return await self.save_weights_for_sampler(tag, ttl_seconds=SERVE_TTL)

    async def save_weights_for_sampler(self, name: str, *, ttl_seconds: int | None) -> str:
        future = await self.client.save_weights_for_sampler_async(name, ttl_seconds=ttl_seconds)
        return str((await future.result_async()).path)

    async def save_state(self, name: str, *, ttl_seconds: int | None) -> str:
        future = await self.client.save_state_async(name, ttl_seconds=ttl_seconds)
        return str((await future.result_async()).path)

    async def load_state(self, path: str) -> None:
        """Load the weights and the optimizer state saved at `path`."""
        future = await self.client.load_state_with_optimizer_async(path)
        await future.result_async()

    async def close(self, status: str = "success", detail: str | None = None) -> None:
        """Finish the Tinker session with `status`; later calls do nothing."""
        service, self.service = self.service, None
        if service is not None:
            await finished(service, status, detail)


async def finished(service: Any, status: str = "success", detail: str | None = None) -> None:
    """Finish a Tinker session with `status`: one that will not finish is not a run failure."""
    try:
        await service.close(status, detail)
    except Exception:  # noqa: BLE001 - a session that will not finish is not a run failure
        logger.warning("could not finish the Tinker session", exc_info=True)


async def sampled(
    sampler: Any, sequences: Values[Sequence]
) -> tuple[list[list[float]], dict[str, int]]:
    """Return a sampling client's logprobs at each sequence's targets, and the tokens it took."""
    gate = asyncio.Semaphore(LOGPROB_CONCURRENCY)
    took = {"prefill": 0, "cache": 0, "sample": 0}

    async def one(sequence: Sequence) -> list[float]:
        prompt = model_input(sequence.tokens, sequence.images)
        async with gate:
            reply = await sampler.sample_async(
                prompt=prompt,
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True,
            )
        cache = min(int(reply.prompt_cache_hit_tokens or 0), prompt.length)
        took["prefill"] += prompt.length - cache
        took["cache"] += cache
        took["sample"] += sum(len(drawn.tokens) for drawn in reply.sequences)
        scored = list(reply.prompt_logprobs or [])
        if len(scored) != prompt.length:
            raise RuntimeError(
                f"the server scored {len(scored)} of a prompt's {prompt.length} tokens: Tinker "
                "gives a logprob per prompt token, the first None, and these could not be told "
                "apart from ones a token off"
            )
        return [float(scored[at] or 0.0) for at in sequence.targets]

    found = list(await asyncio.gather(*(one(sequence) for sequence in sequences)))
    return found, took


async def _sampler(service: Any, load: str) -> Any:
    """Return a sampling client in `service`'s session on a base model, or on the weights at a
    path such as `tinker://...`: a model's name holds no `://`."""
    if "://" in load:
        return await service.create_sampling_client_async(model_path=load)
    return await service.create_sampling_client_async(base_model=load)


def shifted(
    tokens: Values[int], images: Values[Picture] = ()
) -> tuple[tinker.ModelInput, TensorData]:
    """Shift a sequence by one into the model's input and its targets, as the cookbook does."""
    read, targets = create_rightshifted_model_input_and_leftshifted_targets(
        list(model_input(tokens, images).chunks)
    )
    return read, TensorData.from_torch(torch.tensor(targets))


def datum(
    sequence: Sequence, *, logprobs: Values[float] | None, advantages: Values[float]
) -> tinker.Datum:
    """Build a Tinker datum from a sequence, with an advantage per target token and the logprob
    its ratio is taken against, zero for None, which a loss that takes no ratio never reads;
    reproduced from tinker-cookbook's rl/data_processing.py (Apache-2.0)."""
    read, target_tokens = shifted(sequence.tokens, sequence.images)
    positions = sequence.targets
    if logprobs is None:
        logprobs = [0.0] * len(positions)
    if len(logprobs) != len(positions) or len(advantages) != len(positions):
        raise ValueError(
            f"{len(positions)} target(s) take {len(positions)} logprobs and advantages; got "
            f"{len(logprobs)} and {len(advantages)}"
        )
    width = read.length
    mask, logprob_at, advantage_at = [0.0] * width, [0.0] * width, [0.0] * width
    for at, position in enumerate(positions):
        if position == 0:
            continue  # the first token is read but not predicted; the cookbook drops it too
        mask[position - 1] = 1.0
        logprob_at[position - 1] = float(logprobs[at])
        advantage_at[position - 1] = float(advantages[at])
    return tinker.Datum(
        model_input=read,
        loss_fn_inputs={
            "target_tokens": target_tokens,
            "logprobs": TensorData.from_torch(torch.tensor(logprob_at)),
            "advantages": TensorData.from_torch(torch.tensor(advantage_at)),
            "mask": TensorData.from_torch(torch.tensor(mask)),
        },
    )


async def _forward(future: Any) -> list[list[float]]:
    result = await future.result_async()
    return [_floats(output["logprobs"]) for output in result.loss_fn_outputs]


def _floats(scored: Any) -> list[float]:
    found = scored.tolist() if hasattr(scored, "tolist") else list(scored)
    return [0.0 if one is None else float(one) for one in found]


def sent(datum: tinker.Datum, loss: str) -> tinker.Datum:
    """Return the datum as `loss` reads it: its targets and the loss's own inputs, each target's
    weight its advantage. The rest, such as `mask`, is used here and not sent."""
    held = {**datum.loss_fn_inputs, "weights": datum.loss_fn_inputs["advantages"]}
    inputs = {key: held[key] for key in ("target_tokens", *LOSSES[loss].reads)}
    return tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs)


def custom(datum: tinker.Datum) -> tinker.Datum:
    """Return the datum as a training pass of a loss of the recipe's own sends it: its targets
    at weight 0, as each provider's SDK fills in a datum of targets alone. The SDK reads their
    logprobs, then sends the loss's gradient in them as the weights; the rest stays here, for
    `Custom.on` to hand the loss."""
    zero = TensorData.from_torch(torch.zeros(datum.model_input.length))
    targets = datum.loss_fn_inputs["target_tokens"]
    return tinker.Datum(
        model_input=datum.model_input, loss_fn_inputs={"target_tokens": targets, "weights": zero}
    )


@dataclass
class Custom:
    """A loss of the recipe's own, as a training pass runs it on any provider: on the datums
    `update` made, and on logprobs at their targets alone. It keeps what each call measured."""

    loss: CustomLoss
    #: The metrics each call returned, in the order of the calls.
    metrics: list[dict[str, float]] = field(default_factory=list)

    def on(self, data: Values[tinker.Datum]) -> CustomLoss:
        """Return the loss as a provider's SDK calls it on one part, sent as `custom` sends
        it. Whatever datums the SDK hands it, which are `data` in the SDK's own types and
        stripped, the loss is handed `data`; and logprobs of 0 off each datum's `mask`, where a
        provider may score a token or leave it masked."""
        held = list(data)

        def called(
            stripped: Any, logprobs: list[torch.Tensor]
        ) -> tuple[torch.Tensor, dict[str, float]]:
            if len(logprobs) != len(held):
                raise ValueError(f"{len(held)} datums were sent and {len(logprobs)} scored")
            targeted = [
                torch.where(one.loss_fn_inputs["mask"].to_torch() > 0, scored, 0.0)
                for one, scored in zip(held, logprobs, strict=True)
            ]
            value, metrics = self.loss(held, targeted)
            measured = {key: float(one) for key, one in metrics.items()}
            self.metrics.append(measured)
            return value, measured

        return called

    def mean(self) -> dict[str, float]:
        """Return each metric's mean over the calls that measured it."""
        keys = dict.fromkeys(key for one in self.metrics for key in one)
        return {key: fmean(one[key] for one in self.metrics if key in one) for key in keys}


async def _server_has(service: Any, base_model: str, *, trains: bool = True) -> None:
    """Raise `ValueError` if the backend does not list `base_model`, or, when the run `trains`
    it, cannot train it."""
    try:
        caps = await service.get_server_capabilities_async()
        models = list(caps.supported_models or [])
    except Exception:  # noqa: BLE001 - a courtesy read, never worth failing a run over
        logger.debug("could not read the server capabilities", exc_info=True)
        return
    if not models:
        return
    found = next((one for one in models if one.model_name == base_model), None)
    if found is None:
        names = sorted(str(one.model_name) for one in models)
        raise ValueError(f"the backend does not serve {base_model!r}; it serves {', '.join(names)}")
    if trains and found.trainable is False:
        raise ValueError(
            f"{base_model!r} can be sampled but not trained; name the trainable variant as the "
            "model"
        )


async def _quietly_closed(service: Any, why: BaseException) -> None:
    """Close a session as errored after what it was opened for failed to open."""
    try:
        await service.close("errored", f"{type(why).__name__}: {why}")
    except Exception:  # noqa: BLE001 - the failure being reported is the caller's
        logger.warning("could not finish the Tinker session after a failed open", exc_info=True)
