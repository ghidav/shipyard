from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from harness_proxy.chat import Refused

logger = logging.getLogger(__name__)

PREFIX = "bt://"
#: The variable that holds Baseten's key, which its SDK reads.
API_KEY_ENV = "BASETEN_API_KEY"
#: Where a trainer and a sampler run: Baseten's shared capacity, billed by the token, where an
#: idle one costs nothing. Loops otherwise falls back to deployments of the run's own, billed by
#: the GPU hour until each is deactivated, which a run that crashed would leave up.
SCOPE = "serverless"
#: The variable Loops's SDK reads the scope from, for each request that names none: a run
#: resumed from a checkpoint takes its scope from nowhere else.
SCOPE_ENV = "BASETEN_LOOPS_SCOPE"


async def connect(*, metadata: dict[str, str] | None, session: str | None) -> Service:
    """Open a Loops session of the proxy's own, with the key BASETEN_API_KEY holds.
    `ValueError` if it is not set."""
    service = Service()
    await service.session()
    return service


async def sampler(service: Service, base_model: str, weights: str | None) -> Sampler:
    """Return a sampling client on the `bt://` weights, or on the base model for None."""
    if weights is None:
        return await service.create_sampling_client_async(base_model=base_model)
    return await service.create_sampling_client_async(model_path=weights)


async def context_of(service: Service, base_model: str) -> int | None:
    """Return the longest sequence the workspace may run the model at, from Loops's
    capabilities; None on any error, and for a model it does not run on shared capacity, each
    logged with its reason."""
    try:
        caps = await service.get_server_capabilities_async()
        for model in caps.supported_models:
            if model.model_name == base_model:
                return model.max_context_length
        runs = ", ".join(sorted(one.model_name for one in caps.supported_models)) or "none"
        raise ValueError(
            f"Baseten does not run it on shared capacity for this workspace, which runs {runs}"
        )
    except Exception:  # noqa: BLE001 - the lane refuses, one way for any cause
        logger.warning("could not read the context length of %s", base_model, exc_info=True)
    return None


async def close(service: Service) -> None:
    """Deactivate the samplers the proxy made: its own shutdown was clean."""
    await service.close("success")


@dataclass(frozen=True)
class Supported:
    """A model Loops lists, as Tinker's capabilities name one. `trainable` is None: whether
    the workspace may train it on shared capacity is the server's to say when a run opens."""

    model_name: str
    max_context_length: int | None
    trainable: bool | None = None


@dataclass(frozen=True)
class Capabilities:
    supported_models: list[Supported]


@dataclass
class Service:
    """A Loops session that answers as Tinker's service client does: it makes samplers on a
    base model or on `bt://` weights, and deactivates each when it closes, since a sampler
    stays up until it is told to stop."""

    #: The Loops `ServiceClient`; None until the first request, since making one asks Baseten
    #: for a session. A test may pass a fake one.
    client: Any = None
    #: The Loops sampling clients made in the session, each a sampler to deactivate.
    samplers: list[Any] = field(default_factory=list)
    _opening: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    async def session(self) -> Any:
        """Return the Loops `ServiceClient`, made once, its every trainer and sampler on shared
        capacity. `ValueError` if BASETEN_API_KEY is not set, since the SDK would send its
        requests with no key, if BASETEN_LOOPS_SCOPE asks for another scope, or if the SDK is
        not installed."""
        async with self._opening:
            if self.client is None:
                if not os.environ.get(API_KEY_ENV):
                    raise ValueError(f"{API_KEY_ENV} is not set: it holds Baseten's key")
                asked = os.environ.setdefault(SCOPE_ENV, SCOPE)
                if asked != SCOPE:
                    raise ValueError(
                        f"{SCOPE_ENV} is {asked!r}, and a Baseten model runs on shared capacity "
                        f"alone here ({SCOPE!r}), where a run that crashed leaves nothing billing"
                    )
                try:
                    from baseten.loops import ServiceClient
                except ModuleNotFoundError as missing:
                    raise ValueError(
                        "a model on Baseten needs Baseten's Loops SDK: install the `baseten` "
                        "extra, shipyard-rl[baseten] or harness-proxy[baseten]"
                    ) from missing
                # Its constructor asks for the session over the network: off the loop.
                self.client = await asyncio.to_thread(ServiceClient)
            return self.client

    async def create_sampling_client_async(
        self, base_model: str | None = None, model_path: str | None = None
    ) -> Sampler:
        """Return a sampler on `base_model`, or on the `bt://` weights at `model_path`, on
        shared capacity: Loops refuses one it cannot serve there."""
        served = {"base_model": base_model} if model_path is None else {"model_path": model_path}
        loops = await self.session()
        made = await loops.create_sampling_client_async(**served, scope=SCOPE)
        self.samplers.append(made)
        return Sampler(made)

    async def get_server_capabilities_async(self) -> Capabilities:
        """Return the models the workspace may run on shared capacity, each with the longest
        sequence it may run it at, else the longest Baseten supports. One Loops lists for
        deployments of the run's own, or has not enabled for the workspace, is left out."""
        loops = await self.session()
        caps = await loops.get_server_capabilities_async()
        return Capabilities(
            [
                Supported(
                    one.model_name,
                    one.max_enabled_seq_len or one.max_seq_len or one.max_context_length or None,
                )
                for one in caps.supported_models
                if getattr(one, "serverless", True) and getattr(one, "enabled", True)
            ]
        )

    async def close(self, status: str = "success", detail: str | None = None) -> None:
        """Deactivate each sampler made and close its connections. One that will not stop is
        named in a warning, and is no failure of the caller's."""
        made, self.samplers = self.samplers, []
        await asyncio.gather(*(_stopped(one) for one in made))


async def _stopped(sampler: Any) -> None:
    try:
        await sampler.deactivate_async()
    except Exception:  # noqa: BLE001 - a sampler that will not stop is not the caller's failure
        logger.warning(
            "could not deactivate the Loops sampler %s: deactivate it by hand",
            getattr(sampler, "sampler_id", None),
            exc_info=True,
        )
    try:
        await sampler.aclose()
    except Exception:  # noqa: BLE001 - its connections close with the process
        logger.debug("could not close a Loops sampling client", exc_info=True)


@dataclass
class Sampler:
    """A sampling client on a Loops sampler, answering as Tinker's does."""

    client: Any

    async def sample_async(
        self,
        prompt: Any,
        num_samples: int,
        sampling_params: Any,
        include_prompt_logprobs: bool = False,
    ) -> Answer:
        try:
            given = wire_input(prompt)
        except ValueError as unsendable:
            raise Refused(str(unsendable)) from None
        found = await self.client.sample_async(
            prompt=given,
            num_samples=num_samples,
            sampling_params=wire_params(sampling_params),
            include_prompt_logprobs=include_prompt_logprobs,
        )
        return Answer(list(found.sequences), found.prompt_logprobs)


@dataclass(frozen=True)
class Answer:
    """A Loops sample as a trial reads it: Tinker's sequences and prompt logprobs. Loops's SDK
    says nothing of the prompt tokens its cache held, so none are counted as cached."""

    sequences: list[Any]
    prompt_logprobs: list[float | None] | None = None
    prompt_cache_hit_tokens: int = 0


def wire_input(model_input: Any) -> Any:
    """Return a Tinker `ModelInput` as Loops's; ValueError for a chunk Loops does not take:
    it reads tokens and inline images, each image with the tokens it stands for."""
    from baseten.loops import EncodedTextChunk, ImageChunk, ModelInput

    chunks: list[Any] = []
    for chunk in model_input.chunks:
        kind = getattr(chunk, "type", "encoded_text")
        if kind == "encoded_text":
            chunks.append(EncodedTextChunk(tokens=[int(token) for token in chunk.tokens]))
        elif kind == "image" and chunk.expected_tokens:
            chunks.append(
                ImageChunk(
                    data=chunk.data, format=chunk.format, expected_tokens=chunk.expected_tokens
                )
            )
        else:
            raise ValueError(
                "Baseten takes tokens and inline images of a known length, and this input "
                f"holds a {kind} chunk it cannot send"
            )
    return ModelInput(chunks=chunks)


def wire_params(params: Any) -> Any:
    """Return Tinker `SamplingParams` as Loops's: the fields are named alike."""
    from baseten.loops import SamplingParams

    stop = params.stop
    return SamplingParams(
        max_tokens=params.max_tokens,
        seed=params.seed,
        stop=stop if stop is None or isinstance(stop, str) else list(stop),
        temperature=params.temperature,
        top_k=params.top_k,
        top_p=params.top_p,
    )
