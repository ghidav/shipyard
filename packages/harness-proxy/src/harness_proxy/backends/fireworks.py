from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from harness_proxy import cookbook
from harness_proxy.chat import Refused

logger = logging.getLogger(__name__)

#: What marks weights as Fireworks's here. Fireworks names a checkpoint
#: `<account>/<run>/<name>`, with no scheme, so `path` gives it one: a run tells weights from a
#: model's name by it, and a lane refuses another backend's.
PREFIX = "fireworks://"
#: What a `fireworks://` path names its checkpoint as, the way Tinker's paths do: a training
#: state, which a run trains on from, or weights saved for sampling. Fireworks names both alike.
STATE, SAMPLER = "weights", "sampler_weights"
#: The variable that holds Fireworks's key.
API_KEY_ENV = "FIREWORKS_API_KEY"
#: Fireworks's API, and its shared trainer pool on it: a run or a sampler there bills by the
#: token and costs nothing idle. The SDK takes TINKER_BASE_URL for its own URL when it is given
#: none, so it is always given this one.
API = "https://api.fireworks.ai"
SERVERLESS = f"{API}/training/v1/serverless"
#: Fireworks's catalog of models, which says of each whether the shared pool trains it, what
#: it is named on Hugging Face, and Fireworks's own id of it, `accounts/fireworks/models/...`.
CATALOG = f"{API}/v1/accounts/fireworks/models"
#: Most models the catalog gives a page, and most pages read of it.
PAGE, PAGES = 200, 50
#: Where a catalog record names its model on Hugging Face.
HUGGING_FACE = "https://huggingface.co/"
#: Where a record gives the longest sequence Fireworks samples the model at, and trains it at.
CONTEXTS = ("contextLength", "trainingContextLength")
#: A checkpoint's name at Fireworks: lowercase letters, digits and hyphens.
UNNAMEABLE = re.compile(r"[^a-z0-9]+")


async def connect(*, metadata: dict[str, str] | None, session: str | None) -> Service:
    """Return what makes the lane's samplers. Nothing is asked of Fireworks until a sampler is
    made or the model's context is read. `ValueError` if FIREWORKS_API_KEY is not set."""
    key()
    return Service()


async def sampler(service: Service, base_model: str, weights: str | None) -> Sampler:
    """Return a sampler on the `fireworks://` weights, or on the model for None, which decodes
    a call's token-id stops with `base_model`'s tokenizer."""
    return await service.create_sampling_client_async(base_model=base_model, model_path=weights)


async def context_of(service: Service, base_model: str) -> int | None:
    """Return the longest sequence Fireworks both samples and trains the model at, from its
    catalog; None on any error, and for a model its shared pool does not train, each logged
    with its reason."""
    try:
        return (await service.known(base_model)).max_context_length
    except Exception:  # noqa: BLE001 - the lane refuses, one way for any cause
        logger.warning("could not read the context length of %s", base_model, exc_info=True)
    return None


async def close(service: Service) -> None:
    """Do nothing: a sampler needs no session once made, so the proxy holds none to end."""


def key() -> str:
    """Return Fireworks's key; `ValueError` if FIREWORKS_API_KEY is not set."""
    held = os.environ.get(API_KEY_ENV)
    if not held:
        raise ValueError(f"{API_KEY_ENV} is not set: it holds Fireworks's key")
    return held


def path(checkpoint: str, kind: str) -> str:
    """Return Fireworks's checkpoint, `<account>/<run>/<name>`, as a `fireworks://` path that
    says its `kind`, `STATE` or `SAMPLER`: `fireworks://<account>/<run>/<kind>/<name>`."""
    run, _, name = checkpoint.strip("/").rpartition("/")
    return f"{PREFIX}{run}/{kind}/{name}"


def checkpoint(path: str) -> str:
    """Return the checkpoint a `fireworks://` path names, as Fireworks's SDK takes it;
    `ValueError` for any other path."""
    parts = path.removeprefix(PREFIX).split("/")
    if not path.startswith(PREFIX) or len(parts) < 4 or parts[-2] not in (STATE, SAMPLER):
        raise ValueError(
            f"{path!r} is not a checkpoint on Fireworks: one is named "
            f"{PREFIX}<account>/<run>/{STATE}/<name>, or .../{SAMPLER}/<name>"
        )
    return "/".join([*parts[:-2], parts[-1]])


def named(tag: str) -> str:
    """Return `tag` as Fireworks names a checkpoint: in lowercase letters, digits and hyphens."""
    return UNNAMEABLE.sub("-", tag.lower()).strip("-") or "checkpoint"


def session() -> Any:
    """Open a session on Fireworks's shared trainer pool, with the key FIREWORKS_API_KEY
    holds: making the SDK's service client asks Fireworks for one. `ValueError` if the key is
    not set or the SDK is not installed."""
    held = key()
    try:
        from fireworks.training.sdk import FiretitanServiceClient
    except ModuleNotFoundError as missing:
        raise ValueError(
            "a model on Fireworks needs Fireworks's training SDK: install the `fireworks` "
            "extra, shipyard-rl[fireworks] or harness-proxy[fireworks]"
        ) from missing
    return FiretitanServiceClient(api_key=held, base_url=SERVERLESS)


def ended(opened: Any) -> None:
    """Delete a session and close its client at once, since a client left open on a deleted
    session goes on asking after it. Closing alone leaves the session, and a run of it its
    place among the account's, until Fireworks expires it. One that will not end is named in a
    warning, and is no failure of the caller's."""
    try:
        opened.delete_training_session()
    except Exception:  # noqa: BLE001 - a session that will not end is not the caller's failure
        logger.warning(
            "could not delete the Fireworks training session %s: it expires ten minutes after "
            "its last run ends",
            getattr(opened, "training_session_id", None),
            exc_info=True,
        )
    try:
        opened.close()
    except Exception:  # noqa: BLE001 - its connections close with the process
        logger.debug("could not close a Fireworks service client", exc_info=True)


@dataclass(frozen=True)
class Supported:
    """A model Fireworks's shared pool trains, as Tinker's capabilities name one: by its name
    on Hugging Face, which a run names it by too, beside Fireworks's own id of it."""

    model_name: str
    max_context_length: int | None
    trainable: bool | None = True
    #: Fireworks's id of the model, `accounts/fireworks/models/<name>`, which it is trained
    #: and sampled by.
    id: str = ""


@dataclass(frozen=True)
class Capabilities:
    supported_models: list[Supported]


def catalog() -> list[dict[str, Any]]:
    """Return Fireworks's record of every model of its catalog, page by page."""
    import httpx

    found: list[dict[str, Any]] = []
    asked: dict[str, Any] = {"pageSize": PAGE}
    with httpx.Client(headers={"Authorization": f"Bearer {key()}"}, timeout=60) as client:
        for _ in range(PAGES):
            reply = client.get(CATALOG, params=asked)
            reply.raise_for_status()
            body = reply.json()
            found.extend(body.get("models") or [])
            if not body.get("nextPageToken"):
                return found
            asked["pageToken"] = body["nextPageToken"]
    raise RuntimeError(f"Fireworks's catalog did not end within {PAGES} pages of {PAGE} models")


def pool(records: list[dict[str, Any]]) -> list[Supported]:
    """Return the models of `records` Fireworks's shared pool trains, each by its name on
    Hugging Face, with the shorter of the sequences it is sampled and trained at. One the
    catalog gives no such name is left out: no run could name it."""
    found: list[Supported] = []
    for one in records:
        on_hub = str(one.get("huggingFaceUrl") or "").removeprefix(HUGGING_FACE).strip("/")
        if not one.get("supportsServerlessTraining") or not on_hub:
            continue
        lengths = [int(one[key]) for key in CONTEXTS if one.get(key)]
        found.append(Supported(on_hub, min(lengths, default=None), True, str(one["name"])))
    return found


@dataclass
class Service:
    """Fireworks's shared trainer pool, answering as Tinker's service client does: it lists
    the models the pool trains, by the names a run gives them, and makes samplers on one of
    them or on `fireworks://` weights."""

    #: What opens a session on the pool; a test may pass a fake one's.
    opens: Callable[[], Any] = field(default=session, repr=False)
    #: The models the pool trains; None until its catalog is first read. A test may pass them.
    models: list[Supported] | None = field(default=None, repr=False)

    async def get_server_capabilities_async(self) -> Capabilities:
        """Return the models the pool trains, from Fireworks's catalog, read once."""
        if self.models is None:
            self.models = pool(await asyncio.to_thread(catalog))
        return Capabilities(self.models)

    async def known(self, base_model: str) -> Supported:
        """Return the model the pool trains that Hugging Face names `base_model`, which gives
        Fireworks's id of it: a run names a model by the one name, here as on any provider.
        `ValueError` if the pool trains none of that name, or several, so that the name does
        not say which."""
        models = (await self.get_server_capabilities_async()).supported_models
        found = [one for one in models if one.model_name == base_model]
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError(
                f"Fireworks trains {len(found)} models named {base_model} on Hugging Face, "
                f"{', '.join(one.id for one in found)}, and the name does not say which"
            )
        trains = ", ".join(sorted(one.model_name for one in models)) or "none"
        raise ValueError(
            f"Fireworks's shared pool trains no model named {base_model} on Hugging Face: it "
            f"trains {trains}"
        )

    async def create_sampling_client_async(
        self, base_model: str | None = None, model_path: str | None = None
    ) -> Sampler:
        """Return a sampler on the `fireworks://` weights at `model_path`, or else on the
        model Hugging Face names `base_model`, by Fireworks's id of it. It is made through a
        session of its own, deleted at once: a sampler needs none once made, so none is left
        to expire."""
        if model_path is not None:
            served = {"model_path": checkpoint(model_path)}
        else:
            served = {"base_model": (await self.known(base_model or "")).id}
        return Sampler(await asyncio.to_thread(self._sampler, served), base_model)

    def _sampler(self, served: dict[str, str]) -> Any:
        opened = self.opens()
        try:
            # The run bounds how many calls sample at once, as on every backend: the SDK's own
            # window would start each new sampler, one a publish, at eight.
            return opened.create_sampling_client(**served, backend_managed_concurrency=True)
        finally:
            ended(opened)

    async def close(self, status: str = "success", detail: str | None = None) -> None:
        """Do nothing: no session outlives the sampler it made."""


@dataclass
class Sampler:
    """A sampling client on Fireworks's shared pool, answering as Tinker's does, with the
    prompt tokens Fireworks's cache held."""

    #: The SDK's sampling client.
    client: Any
    #: The model's name on Hugging Face, whose tokenizer decodes a call's token-id stops:
    #: Fireworks stops on strings. None for a sampler never asked to stop on one.
    model: str | None = None

    async def sample_async(
        self,
        prompt: Any,
        num_samples: int,
        sampling_params: Any,
        include_prompt_logprobs: bool = False,
    ) -> Answer:
        try:
            tokens = wire_tokens(prompt)
            asked = wire_params(sampling_params, self.model)
        except ValueError as unsendable:
            raise Refused(str(unsendable)) from None
        if include_prompt_logprobs:
            asked["echo"] = True
        # The SDK's own `sample_async` drops what the server says of its cache. This is the
        # request it sends, kept whole, and read as it reads it.
        send = self.client.deployment_sampler.sample_with_prompt_tokens_result
        found = await asyncio.gather(*(send(tokens, **asked) for _ in range(num_samples)))
        drawn = [one for result in found for one in result.completions]
        held = [getattr(result.server_metrics, "cached_prompt_tokens", 0) for result in found]
        cached = max((int(one or 0) for one in held), default=0)
        scored = prompt_logprobs(drawn[0]) if include_prompt_logprobs and drawn else None
        return Answer([sequence(one) for one in drawn], scored, min(cached, len(tokens)))


@dataclass(frozen=True)
class Drawn:
    """One sampled sequence, as Tinker's: its tokens, each one's logprob under the settings it
    was sampled with, and why it stopped."""

    tokens: list[int]
    logprobs: list[float]
    stop_reason: str


@dataclass(frozen=True)
class Answer:
    """A Fireworks sample as a trial reads it: Tinker's sequences, prompt logprobs and cached
    prompt tokens."""

    sequences: list[Drawn]
    prompt_logprobs: list[float | None] | None = None
    prompt_cache_hit_tokens: int = 0


def sequence(completion: Any) -> Drawn:
    """Return one of the SDK's completions as a sampled sequence, as its own `sample_async`
    reads one: the tokens after the prompt, and each one's sampling logprob. An echoed
    completion carries the prompt's logprobs first, one fewer than its tokens."""
    tokens = [int(one) for one in completion.full_tokens[completion.prompt_len :]]
    scored = list(completion.sampling_logprobs or [])
    if completion.logprobs_echoed:
        start = max(completion.prompt_len - 1, 0)
        scored = scored[start : start + len(tokens)]
    if len(scored) != len(tokens) or any(one is None for one in scored):
        raise RuntimeError(
            f"Fireworks scored {sum(one is not None for one in scored)} of a completion's "
            f"{len(tokens)} tokens: a trial trains on the logprob of each"
        )
    stop_reason = "length" if completion.finish_reason == "length" else "stop"
    return Drawn(tokens, [float(one) for one in scored], stop_reason)


def prompt_logprobs(completion: Any) -> list[float | None]:
    """Return an echoed completion's logprob of each prompt token, None for the first, as
    Tinker gives them."""
    if not completion.prompt_len:
        return []
    raw = list(completion.inference_logprobs or [])
    start = completion.prompt_len - 1
    if not completion.logprobs_echoed or len(raw) < start:
        raise RuntimeError(
            f"Fireworks scored {len(raw)} of a prompt's {completion.prompt_len} tokens"
        )
    return [None, *raw[:start]]


def wire_tokens(model_input: Any) -> list[int]:
    """Return a Tinker `ModelInput` as the token ids Fireworks samples from; ValueError for an
    image: its sampler takes text tokens."""
    tokens: list[int] = []
    for chunk in model_input.chunks:
        if getattr(chunk, "type", "encoded_text") != "encoded_text":
            raise ValueError("Fireworks samples text tokens, and this input holds an image")
        tokens.extend(int(token) for token in chunk.tokens)
    return tokens


@cache
def stop_text(model: str, stop: int) -> str:
    """Return the text of a token-id stop, decoded with `model`'s tokenizer."""
    return str(cookbook.get_tokenizer(model).decode([stop], skip_special_tokens=False))


def wire_params(params: Any, model: str | None) -> dict[str, Any]:
    """Return Tinker `SamplingParams` as the SDK's sampler takes them, with each token's
    sampling logprob asked for. It stops on strings, so a token-id stop is sent as its text,
    decoded with the tokenizer of `model`, its name on Hugging Face; an unset `top_k`, below
    zero, is left out. ValueError for a token-id stop when no model is named."""
    found: dict[str, Any] = {
        "max_tokens": params.max_tokens if params.max_tokens is not None else 1024,
        "temperature": params.temperature,
        "logprobs": True,
    }
    if params.top_p is not None:
        found["top_p"] = params.top_p
    if params.top_k is not None and params.top_k >= 0:
        found["top_k"] = params.top_k
    if params.seed is not None:
        found["seed"] = params.seed
    stops = [params.stop] if isinstance(params.stop, str) else list(params.stop or ())
    if model is None and not all(isinstance(one, str) for one in stops):
        raise ValueError("Fireworks stops on strings, and no tokenizer decodes this token-id stop")
    if stops:
        found["stop"] = [
            one if isinstance(one, str) else stop_text(str(model), int(one)) for one in stops
        ]
    return found
