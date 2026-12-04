"""Tests for `shipyard.models.clients.fireworks`, a model's session on Fireworks's shared
trainer pool: Tinker's client on a service that answers as Tinker's, which opens a run of the
model by Fireworks's id of it and deletes its session when it closes; using fakes of the SDK's
clients."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tinker

sdk = pytest.importorskip("fireworks.training.sdk")

from fireworks.training.sdk._core.lib.public_interfaces.training_client import (  # noqa: E402
    TrainingClient as Trained,
)
from fireworks.training.sdk.sampling import (  # noqa: E402 - after the optional SDK is found
    SampledCompletion,
    SampledRequestResult,
    ServerMetrics,
)

from harness_proxy.backends.fireworks import pool  # noqa: E402
from proxies import MODEL  # noqa: E402
from shipyard.config import ModelTable  # noqa: E402
from shipyard.groups import Sequence, Trial  # noqa: E402
from shipyard.jobs.harnesses import Harness  # noqa: E402
from shipyard.model import Model  # noqa: E402
from shipyard.models.clients import CLIENTS, client_for  # noqa: E402
from shipyard.models.clients.fireworks import FIREWORKS, FireworksClient, Runs  # noqa: E402
from shipyard.models.clients.tinker import Custom, datum  # noqa: E402
from tests.test_losses import reinforce  # noqa: E402

TRIAL = Trial("j", Path("t"), Harness(name="pi"), Path("t"))
ID = "accounts/fireworks/models/qwen3-8b"
RUN = "acme/run-" + "0" * 32
STATE = f"fireworks://{RUN}/weights/step-3"
WEIGHTS = f"fireworks://{RUN}/sampler_weights/final-0a1b2c3d"
RECORD = {
    "name": ID,
    "huggingFaceUrl": f"https://huggingface.co/{MODEL}",
    "contextLength": 262144,
    "trainingContextLength": 131072,
    "supportsServerlessTraining": True,
}


@dataclass
class FakeFuture:
    value: Any

    async def result_async(self, timeout: float | None = None) -> Any:
        return self.value


@dataclass
class FakeRun:
    """Fake of the SDK's training client: scores every position `trained`, keeps each datum
    and Adam setting it is sent, and names what it saves as Fireworks does."""

    trained: float = -0.3
    calls: list[tuple[Any, ...]] = field(default_factory=list)
    sent: list[Any] = field(default_factory=list)

    def _scored(self, data: list[Any]) -> Any:
        rows = [
            {
                "logprobs": sdk.TensorData(
                    data=[self.trained] * one.model_input.length, dtype="float32"
                )
            }
            for one in data
        ]
        return FakeFuture(SimpleNamespace(loss_fn_outputs=rows, metrics={}))

    async def forward_backward_async(
        self, data: list[Any], loss_fn: str, loss_fn_config: Any = None
    ) -> Any:
        self.calls.append(("forward_backward", loss_fn, loss_fn_config))
        self.sent.extend(data)
        return self._scored(data)

    async def forward_async(self, data: list[Any], loss_fn: str, loss_fn_config: Any = None) -> Any:
        self.calls.append(("forward", loss_fn))
        self.sent.extend(data)
        return self._scored(data)

    async def optim_step_async(self, optim_params: Any) -> Any:
        self.calls.append(("optim_step", optim_params))
        return FakeFuture(SimpleNamespace(metrics=None))

    async def save_state_async(self, name: str) -> Any:
        self.calls.append(("save_state", name))
        return FakeFuture(SimpleNamespace(path=f"{RUN}/{name}"))

    async def save_weights_for_sampler_async(self, name: str) -> Any:
        self.calls.append(("save_weights_for_sampler", name))
        return FakeFuture(SimpleNamespace(path=f"{RUN}/{name}-0a1b2c3d"))

    async def load_state_with_optimizer_async(self, path: str) -> Any:
        self.calls.append(("load_state_with_optimizer", path))
        return FakeFuture(SimpleNamespace())


class Customized(FakeRun):
    """Fake training client that trains a custom loss by the SDK's own code, over its fake
    passes."""

    forward_backward_custom_async = Trained.forward_backward_custom_async
    _get_custom_loss_forward_data = Trained._get_custom_loss_forward_data
    #: What the SDK's futures run on; a pass awaited asynchronously needs none.
    holder = None


@dataclass
class FakeDeployment:
    """Fake of the SDK's `DeploymentSampler`: scores every prompt token -0.1, with one of them
    held in its server's cache."""

    asked: list[list[int]] = field(default_factory=list)

    async def sample_with_prompt_tokens_result(
        self, prompt_token_ids: list[int], **asked: Any
    ) -> SampledRequestResult:
        self.asked.append(list(prompt_token_ids))
        before = len(prompt_token_ids) - 1
        completion = SampledCompletion(
            text="",
            full_tokens=[*prompt_token_ids, 0],
            prompt_len=len(prompt_token_ids),
            finish_reason="length",
            inference_logprobs=[-0.1] * before + [-0.5],
            sampling_logprobs=[None] * before + [-0.5],
            logprobs_echoed=True,
        )
        return SampledRequestResult(
            [completion], ServerMetrics(cached_prompt_tokens=1), "request", 1, 0.0
        )


@dataclass
class FakeSession:
    """Fake of the SDK's service client: a session that opens `run` for each training client
    asked for and makes a sampler on `deployment`, keeping what it was asked in `calls`, and
    how it ended. `stuck` makes its deletion fail."""

    run: FakeRun = field(default_factory=FakeRun)
    deployment: FakeDeployment = field(default_factory=FakeDeployment)
    refusing: Exception | None = None
    stuck: bool = False
    training_session_id: str = "ts-1"
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    ended: list[str] = field(default_factory=list)

    def _opened(self, kind: str, **asked: Any) -> FakeRun:
        self.calls.append((kind, asked))
        if self.refusing is not None:
            raise self.refusing
        return self.run

    async def create_lora_training_client_async(self, **asked: Any) -> FakeRun:
        return self._opened("lora", **asked)

    async def create_training_client_from_state_async(self, path: str, **asked: Any) -> FakeRun:
        return self._opened("from_state", path=path, **asked)

    async def create_training_client_from_state_with_optimizer_async(
        self, path: str, **asked: Any
    ) -> FakeRun:
        return self._opened("from_state_with_optimizer", path=path, **asked)

    def create_sampling_client(self, **asked: Any) -> Any:
        self.calls.append(("sampler", asked))
        return SimpleNamespace(deployment_sampler=self.deployment)

    def delete_training_session(self) -> None:
        if self.stuck:
            raise RuntimeError("the session would not end")
        self.ended.append("deleted")

    def close(self) -> None:
        self.ended.append("closed")


def _client(
    fake: FakeSession | None = None, record: dict[str, Any] | None = None, **named: Any
) -> tuple[FireworksClient, FakeSession]:
    """A client on a fake session of a pool whose catalog holds `record`, or `RECORD`."""
    fake = fake or FakeSession()
    service = Runs(opens=lambda: fake, models=pool([record or RECORD]))
    return FireworksClient(MODEL, service=service, **named), fake


def _datum(tokens: int = 4) -> tinker.Datum:
    sequence = Sequence(tuple(range(1, tokens + 1)), ((tokens - 2, tokens),), None, (), TRIAL)
    return datum(sequence, logprobs=[-0.5, -0.5], advantages=[1.0, -1.0])


# --------------------------------------------------------------------- opening


def test_a_model_on_fireworks_is_one_a_run_trains_named_as_on_any_provider() -> None:
    table = ModelTable(model=MODEL, provider="fireworks")
    assert Model("agent", table).trainable and FIREWORKS in CLIENTS
    made = client_for(table, "r")
    assert isinstance(made, FireworksClient)
    assert (made.kind, made.provider, made.model) == ("fireworks", "fireworks", MODEL)
    assert made.metadata == {"shipyard_run": "r"} and not made.expires
    assert isinstance(made.service, Runs) and made.service.client is None, "no session yet"
    assert made.service.models is None, "and nothing read of Fireworks's catalog"
    with pytest.raises(ValueError, match="base_url and api_key_env name a server that speaks"):
        Model("agent", ModelTable(model=MODEL, provider="fireworks", base_url="https://x"))


async def test_the_context_is_what_fireworks_catalog_says_of_the_model() -> None:
    client, fake = _client()
    assert await client.context_length() == 131072, "what it trains at, not all it samples at"
    assert fake.calls == [], "read from the catalog, which opens nothing"


async def test_open_starts_a_run_of_fireworks_model_tagged_with_the_shipyard_run() -> None:
    client, fake = _client(run="r", lora_rank=16, seed=7)
    assert fake.calls == []
    await client.open()
    tagged = {"shipyard_run": "r"}
    assert fake.calls == [
        ("lora", {"base_model": ID, "rank": 16, "seed": 7, "user_metadata": tagged})
    ], "by Fireworks's id, not the name its tokenizer goes by"
    assert client.client.client is fake.run, "the SDK's training client, behind Tinker's calls"
    assert await client.serving() == {"backend": "fireworks"}
    client, fake = _client()
    await client.open()
    ((_, asked),) = fake.calls
    assert (asked["rank"], asked["seed"], asked["user_metadata"]) == (32, None, None)


async def test_open_from_a_state_path_restores_the_moments_only_if_asked() -> None:
    client, fake = _client(from_checkpoint=STATE)
    await client.open()
    assert fake.calls == [("from_state", {"path": f"{RUN}/step-3", "user_metadata": None})]
    client, fake = _client(from_checkpoint=STATE, restore_optimizer=True)
    await client.open()
    assert fake.calls[0][0] == "from_state_with_optimizer"
    assert fake.calls[0][1]["path"] == f"{RUN}/step-3", "the checkpoint as the SDK names it"
    with pytest.raises(ValueError, match="holds weights saved for sampling"):
        _client(from_checkpoint=WEIGHTS)


async def test_open_refuses_a_model_the_pool_does_not_train_and_leaves_no_session() -> None:
    other = {**RECORD, "huggingFaceUrl": "https://huggingface.co/other/model"}
    client, fake = _client(record=other)
    with pytest.raises(ValueError, match=f"does not serve '{MODEL}'; it serves other/model"):
        await client.open()
    assert fake.calls == [] and fake.ended == [], "no session was opened to end"
    unread = Runs(opens=lambda: fake, models=pool([other]))
    with pytest.raises(ValueError, match=f"trains no model named {MODEL} on Hugging Face"):
        await unread.create_lora_training_client_async(MODEL, 32)
    assert fake.calls == [] and unread.client is None, "nor is one for a run asked for outright"
    client, fake = _client(FakeSession(refusing=RuntimeError("the pool is out of capacity")))
    with pytest.raises(RuntimeError, match="out of capacity"):
        await client.open()
    assert client.service is None and fake.ended == ["deleted", "closed"], "its session is ended"


async def test_a_model_the_run_does_not_train_is_scored_through_a_sampler_of_its_own() -> None:
    client, fake = _client(trains=False, from_checkpoint=WEIGHTS)
    await client.open()
    asked = {"model_path": f"{RUN}/final-0a1b2c3d", "backend_managed_concurrency": True}
    assert fake.calls == [("sampler", asked)]
    assert fake.ended == ["deleted", "closed"], "a sampler needs no session once made"
    assert client.client is None and await client.publish("start") == WEIGHTS
    chained = Sequence((1, 2, 3, 4), ((2, 4),), None, (), TRIAL)
    found, tokens = await client.compute_logprobs([chained])
    assert found == [[-0.1, -0.1]] and fake.deployment.asked == [[1, 2, 3, 4]]
    assert tokens == {"prefill": 3, "cache": 1, "sample": 1}, "what Fireworks's cache held"
    await client.close()
    assert fake.ended == ["deleted", "closed"], "nothing more to end"
    client, fake = _client(trains=False)
    await client.open()
    assert fake.calls == [("sampler", {"base_model": ID, "backend_managed_concurrency": True})]


# -------------------------------------------------------------------- the step


async def test_a_step_reaches_fireworks_as_its_own_datums_and_adam_settings() -> None:
    client, fake = _client()
    await client.open()
    adam = tinker.AdamParams(beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1, grad_clip_norm=1.0)
    trained = await client.fit(
        [[_datum(), _datum(6)], [_datum()]], adam, 2e-5, "ppo", {"clip_low_threshold": 0.8}
    )
    assert trained == [pytest.approx([-0.3] * n) for n in (3, 5, 3)]
    kinds = [call[0] for call in fake.run.calls]
    assert kinds == ["forward_backward", "optim_step", "forward_backward", "optim_step"]
    assert fake.run.calls[0][1:] == ("ppo", {"clip_low_threshold": 0.8})
    for sent in fake.run.sent:
        assert isinstance(sent, sdk.Datum)
        assert set(sent.loss_fn_inputs) == {"target_tokens", "logprobs", "advantages"}
    first = fake.run.sent[0]
    assert first.model_input.to_ints() == [1, 2, 3]
    assert first.loss_fn_inputs["target_tokens"].data == [2, 3, 4]
    assert first.loss_fn_inputs["target_tokens"].dtype == "int64"
    assert first.loss_fn_inputs["advantages"].data == [0.0, 1.0, -1.0]
    assert first.loss_fn_inputs["logprobs"].data == [0.0, -0.5, -0.5]
    for params in (call[1] for call in fake.run.calls if call[0] == "optim_step"):
        assert isinstance(params, sdk.AdamParams)
        assert (params.learning_rate, params.beta1, params.beta2) == (2e-5, 0.9, 0.95)
        assert (params.eps, params.weight_decay, params.grad_clip_norm) == (1e-8, 0.1, 1.0)


async def test_a_loss_of_the_recipes_own_trains_through_fireworks_custom_pass() -> None:
    """The SDK's own code reads the logprobs and sends minus the loss's gradient as the
    weights: each target at its advantage, for the policy gradient."""
    client, fake = _client(FakeSession(run=Customized()))
    await client.open()
    adam = tinker.AdamParams(beta1=0.9, beta2=0.95, eps=1e-8)
    own = Custom(reinforce)
    trained = await client.fit([[_datum(), _datum(6)], [_datum()]], adam, 2e-5, own, None)
    assert trained == [pytest.approx([-0.3] * n) for n in (3, 5, 3)]
    kinds = [call[0] for call in fake.run.calls]
    assert kinds == ["forward", "forward_backward", "optim_step"] * 2
    read, backward = fake.run.sent[0], fake.run.sent[2]
    assert isinstance(read, sdk.Datum) and set(read.loss_fn_inputs) == {"target_tokens", "weights"}
    assert read.loss_fn_inputs["weights"].tolist() == [0.0, 0.0, 0.0]
    assert backward.loss_fn_inputs["weights"].tolist() == [0.0, 1.0, -1.0], "at its advantage"
    assert own.metrics == [{"sequences": 2.0, "total": 0.0}, {"sequences": 1.0, "total": 0.0}]


async def test_scoring_a_trained_model_is_one_cross_entropy_pass() -> None:
    client, fake = _client()
    await client.open()
    chained = Sequence((1, 2, 3, 4, 5), ((2, 3), (4, 5)), None, (), TRIAL)
    found, tokens = await client.compute_logprobs([chained])
    assert found == [[pytest.approx(-0.3), pytest.approx(-0.3)]] and tokens == {"train": 4}
    assert fake.run.calls == [("forward", "cross_entropy")]
    (sent,) = fake.run.sent
    assert sent.loss_fn_inputs["target_tokens"].data == [2, 3, 4, 5]
    assert sent.loss_fn_inputs["weights"].data == [1.0] * 4


# --------------------------------------------------------------- saves and the end


async def test_saves_take_no_lifetime_and_return_paths_that_say_their_kind() -> None:
    client, fake = _client()
    await client.open()
    published = await client.publish("sample-1")
    assert published == f"fireworks://{RUN}/sampler_weights/sample-1-0a1b2c3d"
    saved = await client.save_state("Step_1", ttl_seconds=604800)
    assert saved == f"fireworks://{RUN}/weights/step-1", "named as Fireworks names a checkpoint"
    await client.load_state(STATE)
    assert fake.run.calls == [
        ("save_weights_for_sampler", "sample-1"),
        ("save_state", "step-1"),
        ("load_state_with_optimizer", f"{RUN}/step-3"),
    ], "no ttl reaches the SDK, which refuses one"
    reopened, _ = _client(from_checkpoint=saved)
    assert reopened.from_checkpoint == saved, "a run trains on from the state it saved"
    with pytest.raises(ValueError, match="holds weights saved for sampling"):
        _client(from_checkpoint=published)


async def test_close_deletes_the_session_once_and_survives_one_that_will_not_end(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, fake = _client()
    await client.open()
    await client.close()
    await client.close("errored", "RuntimeError: late")
    assert fake.ended == ["deleted", "closed"] and client.service is None
    client, fake = _client(FakeSession(stuck=True))
    await client.open()
    with caplog.at_level(logging.WARNING, logger="harness_proxy.backends.fireworks"):
        await client.close()
    assert "could not delete the Fireworks training session ts-1" in caplog.text
    assert fake.ended == ["closed"]
