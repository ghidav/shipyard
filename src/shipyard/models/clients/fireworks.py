from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from harness_proxy.backends.fireworks import (
    SAMPLER,
    STATE,
    Service,
    checkpoint,
    context_of,
    ended,
    named,
    path,
    wire_tokens,
)
from shipyard.models.clients.tinker import TinkerClient

#: The provider of a model Fireworks's training API serves.
FIREWORKS = "fireworks"


class FireworksClient(TinkerClient):
    """A model's session on Fireworks's shared trainer pool. Fireworks's SDK names its calls
    as Tinker's does, so this is Tinker's client on a service that answers as Tinker's: it
    opens a run of the model, by Fireworks's id of the one Hugging Face names `model`, and
    deletes its session when it closes, which frees the run's place among the account's."""

    kind = FIREWORKS
    #: Fireworks takes no lifetime for what a run saves: it keeps a training state about
    #: thirty days, on a schedule of its own.
    expires = False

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
        service: Any = None,
    ) -> None:
        """Raise `ValueError` for a `from_checkpoint` the run cannot start from. Nothing is
        asked of Fireworks until the session opens, or its context length is read."""
        super().__init__(
            model,
            run=run,
            from_checkpoint=from_checkpoint,
            lora_rank=lora_rank,
            restore_optimizer=restore_optimizer,
            trains=trains,
            seed=seed,
            service=service if service is not None else Runs(),
        )
        self.provider = FIREWORKS

    async def context_length(self) -> int | None:
        """Return the longest sequence Fireworks both samples and trains the model at, as the
        proxy's lane reads it when it opens; None when its catalog does not say."""
        return await context_of(self.service, self.model)

    async def serving(self) -> dict[str, str]:
        """Return what the proxy samples through: Fireworks's pool, on the model and on each
        `fireworks://` weights the run publishes."""
        return {"backend": FIREWORKS}


@dataclass
class Runs(Service):
    """Fireworks's pool as a service that also opens runs, as Tinker's service client opens
    training clients, all in one session, deleted when it closes."""

    #: The SDK's service client, whose session holds the runs; None until the first opens.
    client: Any = field(default=None, repr=False)

    async def create_lora_training_client_async(
        self,
        base_model: str,
        rank: int,
        user_metadata: dict[str, str] | None = None,
        seed: int | None = None,
    ) -> Trainer:
        """Open a run of a new LoRA on the model Hugging Face names `base_model`, by
        Fireworks's id of it, tagged with the shipyard run. `ValueError` for a model the pool
        does not train, before any session opens."""
        model = (await self.known(base_model)).id
        held = await self._session()
        return Trainer(
            await held.create_lora_training_client_async(
                base_model=model, rank=rank, seed=seed, user_metadata=user_metadata
            )
        )

    async def create_training_client_from_state_async(
        self, path: str, user_metadata: dict[str, str] | None = None
    ) -> Trainer:
        """Open a run on the weights of the training state at `path`, its optimizer fresh."""
        held = await self._session()
        return Trainer(
            await held.create_training_client_from_state_async(
                checkpoint(path), user_metadata=user_metadata
            )
        )

    async def create_training_client_from_state_with_optimizer_async(
        self, path: str, user_metadata: dict[str, str] | None = None
    ) -> Trainer:
        """Open a run on the weights and the optimizer of the training state at `path`."""
        held = await self._session()
        return Trainer(
            await held.create_training_client_from_state_with_optimizer_async(
                checkpoint(path), user_metadata=user_metadata
            )
        )

    async def _session(self) -> Any:
        """Return the SDK's service client, made once: off the loop, since making it asks
        Fireworks for the session."""
        if self.client is None:
            self.client = await asyncio.to_thread(self.opens)
        return self.client

    async def close(self, status: str = "success", detail: str | None = None) -> None:
        """Delete the session its runs are in, if one opened; later calls do nothing."""
        held, self.client = self.client, None
        if held is not None:
            await asyncio.to_thread(ended, held)


@dataclass
class Trainer:
    """Fireworks's training client, taking Tinker's datums and Adam settings as `TinkerClient`
    sends them, and naming what it saves as `fireworks://` paths."""

    client: Any

    async def forward_backward_async(
        self, data: Any, loss_fn: str, loss_fn_config: dict[str, float] | None = None
    ) -> Any:
        return await self.client.forward_backward_async(
            [wire_datum(one) for one in data], loss_fn, loss_fn_config
        )

    async def forward_backward_custom_async(self, data: Any, loss_fn: Any) -> Any:
        """Train with a loss of the recipe's own: Fireworks reads the logprobs in a forward
        pass, which is awaited here, then sends the loss's gradient in a backward pass."""
        return await self.client.forward_backward_custom_async(
            [wire_datum(one) for one in data], loss_fn
        )

    async def forward_async(self, data: Any, loss_fn: str) -> Any:
        return await self.client.forward_async([wire_datum(one) for one in data], loss_fn)

    async def optim_step_async(self, adam: Any) -> Any:
        return await self.client.optim_step_async(wire_adam(adam))

    async def save_state_async(self, name: str, ttl_seconds: int | None = None) -> Saved:
        """Save the training state as `name`. Fireworks takes no lifetime for it."""
        return Saved(await self.client.save_state_async(named(name)), STATE)

    async def save_weights_for_sampler_async(
        self, name: str, ttl_seconds: int | None = None
    ) -> Saved:
        """Save the weights for sampling as `name`. Fireworks takes no lifetime for them."""
        return Saved(await self.client.save_weights_for_sampler_async(named(name)), SAMPLER)

    async def load_state_with_optimizer_async(self, path: str) -> Any:
        return await self.client.load_state_with_optimizer_async(checkpoint(path))


@dataclass(frozen=True)
class Saved:
    """What a save is waited on through, as Tinker's future: its result names the checkpoint
    as a `fireworks://` path of its `kind`."""

    future: Any
    kind: str

    async def result_async(self) -> Named:
        return Named(path(str((await self.future.result_async()).path), self.kind))


@dataclass(frozen=True)
class Named:
    """A saved checkpoint, by its `fireworks://` path."""

    path: str


def wire_datum(datum: Any) -> Any:
    """Return a Tinker `Datum` as Fireworks's: the same tokens, and each loss input as a
    tensor of Fireworks's. ValueError for an image: a sampler of its takes text tokens, so
    none could have been sampled."""
    from fireworks.training.sdk import Datum, ModelInput

    return Datum(
        model_input=ModelInput.from_ints(wire_tokens(datum.model_input)),
        loss_fn_inputs={key: value.to_torch() for key, value in datum.loss_fn_inputs.items()},
    )


def wire_adam(adam: Any) -> Any:
    """Return Tinker `AdamParams` as Fireworks's: the fields are named alike."""
    from fireworks.training.sdk import AdamParams

    return AdamParams(**adam.model_dump())
