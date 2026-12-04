from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from harness_proxy.backends.baseten import SCOPE, Service, context_of, wire_input
from shipyard.models.clients.tinker import TinkerClient

logger = logging.getLogger(__name__)

#: The provider of a model Baseten's Loops serves.
BASETEN = "baseten"


class BasetenClient(TinkerClient):
    """A model's Loops session on Baseten. Loops names its calls as Tinker does, so this is
    Tinker's client on a service that answers as Tinker's: it opens a run of the model on
    Baseten's shared capacity, and deactivates it when the session closes."""

    kind = BASETEN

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
        asked of Baseten until the session opens, or its context length is read."""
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
        self.provider = BASETEN

    async def context_length(self) -> int | None:
        """Return the longest sequence the workspace may run the model at on shared capacity,
        as the proxy's lane reads it when it opens; None when Loops does not say."""
        return await context_of(self.service, self.model)

    async def serving(self) -> dict[str, str]:
        """Return what the proxy samples through: its own Loops session, on each `bt://`
        weights the run publishes."""
        return {"backend": BASETEN}


@dataclass
class Runs(Service):
    """A Loops session that also opens runs, as Tinker's service client opens training clients,
    and deactivates each when it closes."""

    #: The runs opened in the session, each a trainer to deactivate.
    runs: list[Trainer] = field(default_factory=list)

    async def create_lora_training_client_async(
        self,
        base_model: str,
        rank: int,
        user_metadata: dict[str, str] | None = None,
        seed: int | None = None,
    ) -> Trainer:
        """Open a run of a new LoRA on `base_model`, named after the shipyard run, on shared
        capacity: Loops refuses one it cannot serve there."""
        loops = await self.session()
        named = (user_metadata or {}).get("shipyard_run")
        made = await loops.create_lora_training_client_async(
            base_model=base_model, rank=rank, seed=seed, name=named, scope=SCOPE
        )
        return self._held(made)

    async def create_training_client_from_state_async(
        self, path: str, user_metadata: dict[str, str] | None = None
    ) -> Trainer:
        """Open a run on the weights of the training state at `path`, its optimizer fresh."""
        loops = await self.session()
        return self._held(await loops.create_training_client_from_state_async(path))

    async def create_training_client_from_state_with_optimizer_async(
        self, path: str, user_metadata: dict[str, str] | None = None
    ) -> Trainer:
        """Open a run on the weights and the optimizer of the training state at `path`."""
        loops = await self.session()
        return self._held(await loops.create_training_client_from_state_with_optimizer_async(path))

    def _held(self, made: Any) -> Trainer:
        trainer = Trainer(made)
        self.runs.append(trainer)
        return trainer

    async def close(self, status: str = "success", detail: str | None = None) -> None:
        """Deactivate each run opened and each sampler made. A run that will not stop is named
        in a warning, and is no failure of the caller's."""
        opened, self.runs = self.runs, []
        for one in opened:
            await _stopped(one.client)
        await super().close(status, detail)


async def _stopped(trainer: Any) -> None:
    try:
        await trainer.deactivate_async()
    except Exception:  # noqa: BLE001 - a run that will not stop is not the caller's failure
        logger.warning(
            "could not deactivate the Loops run %s: deactivate it by hand",
            getattr(trainer, "run_id", None),
            exc_info=True,
        )
    try:
        await trainer.aclose()
    except Exception:  # noqa: BLE001 - its connections close with the process
        logger.debug("could not close a Loops training client", exc_info=True)


@dataclass
class Trainer:
    """A Loops training client that takes Tinker's datums and Adam settings, as `TinkerClient`
    sends them. Its saves and loads are Loops's own, named and answered as Tinker's."""

    client: Any

    async def forward_backward_async(
        self, data: Any, loss_fn: str, loss_fn_config: dict[str, float] | None = None
    ) -> Any:
        return await self.client.forward_backward_async(
            [wire_datum(one) for one in data], loss_fn=loss_fn, loss_fn_config=loss_fn_config
        )

    async def forward_backward_custom_async(self, data: Any, loss_fn: Any) -> Any:
        """Train with a loss of the recipe's own: Loops reads the logprobs in a forward pass,
        which is awaited here, then sends the loss's gradient in a backward pass."""
        return await self.client.forward_backward_custom_async(
            [wire_datum(one) for one in data], loss_fn
        )

    async def forward_async(self, data: Any, loss_fn: str) -> Any:
        return await self.client.forward_async([wire_datum(one) for one in data], loss_fn=loss_fn)

    async def optim_step_async(self, adam: Any) -> Any:
        return await self.client.optim_step_async(wire_adam(adam))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)


def wire_datum(datum: Any) -> Any:
    """Return a Tinker `Datum` as Loops's: the same input, and each loss input as a tensor of
    Loops's."""
    from baseten.loops import Datum, TensorData

    return Datum(
        model_input=wire_input(datum.model_input),
        loss_fn_inputs={
            key: TensorData.from_torch(value.to_torch())
            for key, value in datum.loss_fn_inputs.items()
        },
    )


def wire_adam(adam: Any) -> Any:
    """Return Tinker `AdamParams` as Loops's: the fields are named alike."""
    from baseten.loops import AdamParams

    return AdamParams(**adam.model_dump())
