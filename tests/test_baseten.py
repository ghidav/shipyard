"""Tests for `shipyard.models.clients.baseten`, a model's Loops session on Baseten: Tinker's
client on a service that answers as Tinker's, which opens a run on shared capacity and
deactivates it when it closes; using a fake Loops SDK client."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tinker

loops = pytest.importorskip("baseten.loops")

from proxies import MODEL  # noqa: E402 - after the optional SDK is found
from shipyard.config import ModelTable  # noqa: E402
from shipyard.groups import Sequence, Trial  # noqa: E402
from shipyard.jobs.harnesses import Harness  # noqa: E402
from shipyard.model import Model  # noqa: E402
from shipyard.models.clients import CLIENTS, client_for  # noqa: E402
from shipyard.models.clients.baseten import BASETEN, BasetenClient, Runs  # noqa: E402
from shipyard.models.clients.tinker import SERVE_TTL, Custom, datum  # noqa: E402
from tests.test_losses import reinforce  # noqa: E402

TRIAL = Trial("j", Path("t"), Harness(name="pi"), Path("t"))
STATE = "bt://loops:r1/weights/step-3"


@dataclass
class FakeFuture:
    value: Any

    async def result_async(self, timeout: float | None = None) -> Any:
        return self.value


@dataclass
class FakeRun:
    """Fake Loops `TrainingClient`: scores every position `trained`, keeps each datum and
    Adam setting it is sent, and records how it was ended. `stuck` makes its deactivation
    fail, as a run Baseten will not stop does."""

    run_id: str = "r1"
    trained: float = -0.3
    stuck: bool = False
    calls: list[tuple[Any, ...]] = field(default_factory=list)
    sent: list[Any] = field(default_factory=list)
    ended: list[str] = field(default_factory=list)

    def _scored(self, data: list[Any], config: Any = None) -> Any:
        rows = [
            {"logprobs": loops.TensorData.from_list([self.trained] * one.model_input.length)}
            for one in data
        ]
        # Loops says so when it sums a pass's loss over the tokens, as a custom loss needs.
        summed = {"skip_token_normalization": 1.0} if config else {}
        return FakeFuture(SimpleNamespace(loss_fn_outputs=rows, metrics=summed))

    async def forward_backward_async(
        self, data: list[Any], loss_fn: str, loss_fn_config: Any = None
    ) -> Any:
        self.calls.append(("forward_backward", loss_fn, loss_fn_config))
        self.sent.extend(data)
        return self._scored(data)

    async def forward_async(self, data: list[Any], loss_fn: str, loss_fn_config: Any = None) -> Any:
        self.calls.append(("forward", loss_fn, *([loss_fn_config] if loss_fn_config else [])))
        self.sent.extend(data)
        return self._scored(data, loss_fn_config)

    async def optim_step_async(self, adam_params: Any) -> Any:
        self.calls.append(("optim_step", adam_params))
        return FakeFuture(SimpleNamespace(metrics=None))

    async def save_state_async(self, name: str, ttl_seconds: int | None = None) -> Any:
        self.calls.append(("save_state", name, ttl_seconds))
        return FakeFuture(SimpleNamespace(path=f"bt://loops:{self.run_id}/weights/{name}"))

    async def save_weights_for_sampler_async(
        self, name: str, ttl_seconds: int | None = None
    ) -> Any:
        self.calls.append(("save_weights_for_sampler", name, ttl_seconds))
        path = f"bt://loops:{self.run_id}/sampler_weights/{name}"
        return FakeFuture(SimpleNamespace(path=path, version=0))

    async def load_state_with_optimizer_async(self, path: str) -> Any:
        self.calls.append(("load_state_with_optimizer", path))
        return FakeFuture(SimpleNamespace(step=3))

    async def deactivate_async(self) -> None:
        if self.stuck:
            raise RuntimeError("the run would not stop")
        self.ended.append("deactivated")

    async def aclose(self) -> None:
        self.ended.append("closed")


class Customized(FakeRun):
    """Fake Loops run that trains a custom loss by Loops's own code, over its fake passes."""

    forward_backward_custom_async = loops.TrainingClient.forward_backward_custom_async
    _get_custom_loss_forward_data = loops.TrainingClient._get_custom_loss_forward_data


@dataclass
class FakeSampler:
    """Fake Loops sampling client on a standalone sampler: scores every prompt token -0.1."""

    sampler_id: str = "s1"
    asked: list[list[int]] = field(default_factory=list)
    ended: list[str] = field(default_factory=list)

    async def sample_async(self, **asked: Any) -> Any:
        found = asked["prompt"].to_ints()
        self.asked.append(found)
        scored = [None] + [-0.1] * (len(found) - 1)
        drawn = SimpleNamespace(tokens=[0], logprobs=[-0.5], stop_reason="length")
        return SimpleNamespace(sequences=[drawn], prompt_logprobs=scored)

    async def deactivate_async(self) -> None:
        self.ended.append("deactivated")

    async def aclose(self) -> None:
        self.ended.append("closed")


@dataclass
class FakeLoops:
    """Fake Loops `ServiceClient`: opens `run` for each training client asked for, makes
    `sampler` for each sampler, and lists `models`. What it was asked is kept in `calls`."""

    run: FakeRun = field(default_factory=FakeRun)
    sampler: FakeSampler = field(default_factory=FakeSampler)
    models: list[str] = field(default_factory=lambda: [MODEL])
    refusing: Exception | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def _opened(self, kind: str, **asked: Any) -> FakeRun:
        self.calls.append((kind, asked))
        if self.refusing is not None:
            raise self.refusing
        return self.run

    async def create_lora_training_client_async(self, **asked: Any) -> FakeRun:
        return self._opened("lora", **asked)

    async def create_training_client_from_state_async(self, path: str) -> FakeRun:
        return self._opened("from_state", path=path)

    async def create_training_client_from_state_with_optimizer_async(self, path: str) -> FakeRun:
        return self._opened("from_state_with_optimizer", path=path)

    async def create_sampling_client_async(self, **asked: Any) -> FakeSampler:
        self.calls.append(("sampler", asked))
        return self.sampler

    async def get_server_capabilities_async(self) -> Any:
        listed = [
            SimpleNamespace(
                model_name=name,
                max_enabled_seq_len=65536,
                max_seq_len=262144,
                max_context_length=262144,
            )
            for name in self.models
        ]
        return SimpleNamespace(supported_models=listed)


def _client(fake: FakeLoops | None = None, **named: Any) -> tuple[BasetenClient, FakeLoops]:
    fake = fake or FakeLoops()
    return BasetenClient(MODEL, service=Runs(client=fake), **named), fake


def _datum(tokens: int = 4) -> tinker.Datum:
    sequence = Sequence(tuple(range(1, tokens + 1)), ((tokens - 2, tokens),), None, (), TRIAL)
    return datum(sequence, logprobs=[-0.5, -0.5], advantages=[1.0, -1.0])


# --------------------------------------------------------------------- opening


def test_a_model_on_baseten_is_one_a_run_trains_and_asks_nothing_until_it_opens() -> None:
    table = ModelTable(model=MODEL, provider="baseten")
    assert Model("agent", table).trainable and BASETEN in CLIENTS
    made = client_for(table, "r")
    assert isinstance(made, BasetenClient) and (made.kind, made.provider) == ("baseten", "baseten")
    assert made.metadata == {"shipyard_run": "r"} and made.expires
    assert isinstance(made.service, Runs) and made.service.client is None, "no session yet"
    with pytest.raises(ValueError, match="base_url and api_key_env name a server that speaks"):
        Model("agent", ModelTable(model=MODEL, provider="baseten", base_url="https://x"))


async def test_the_context_is_loops_own_and_a_model_off_shared_capacity_says_why(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _ = _client()
    assert await client.context_length() == 65536, "what the workspace may run, not the most"
    client, _ = _client(FakeLoops(models=["other/model"]))
    with caplog.at_level(logging.WARNING, logger="harness_proxy.backends"):
        assert await client.context_length() is None
    (record,) = caplog.records
    assert record.args == (MODEL,), "a dry run finds the reason by the model's name"
    assert "which runs other/model" in str(record.exc_info[1])


async def test_open_starts_a_run_on_shared_capacity_named_after_the_shipyard_run() -> None:
    client, fake = _client(run="r", lora_rank=16, seed=7)
    assert fake.calls == []
    await client.open()
    assert fake.calls == [
        ("lora", {"base_model": MODEL, "rank": 16, "seed": 7, "name": "r", "scope": "serverless"})
    ]
    assert client.client.client is fake.run, "Loops's training client, behind Tinker's calls"
    assert await client.serving() == {"backend": "baseten"}
    client, fake = _client()
    await client.open()
    ((_, asked),) = fake.calls
    assert (asked["rank"], asked["seed"], asked["name"]) == (32, None, None)


async def test_open_from_a_state_path_restores_the_moments_only_if_asked() -> None:
    client, fake = _client(from_checkpoint=STATE)
    await client.open()
    assert fake.calls == [("from_state", {"path": STATE})]
    client, fake = _client(from_checkpoint=STATE, restore_optimizer=True)
    await client.open()
    assert fake.calls == [("from_state_with_optimizer", {"path": STATE})]
    with pytest.raises(ValueError, match="holds weights saved for sampling"):
        _client(from_checkpoint="bt://loops:r1/sampler_weights/final")


async def test_open_refuses_a_model_loops_does_not_list_and_leaves_no_run_up() -> None:
    client, fake = _client(FakeLoops(models=["other/model"]))
    with pytest.raises(ValueError, match=f"does not serve '{MODEL}'; it serves other/model"):
        await client.open()
    assert fake.calls == []
    client, fake = _client(FakeLoops(refusing=RuntimeError("serverless cannot run this model")))
    with pytest.raises(RuntimeError, match="serverless cannot run"):
        await client.open()
    assert client.service is None, "a failed open leaves no session to finish"


async def test_a_model_the_run_does_not_train_is_scored_through_a_sampler_of_its_own() -> None:
    weights = "bt://loops:r1/sampler_weights/final"
    client, fake = _client(trains=False, from_checkpoint=weights)
    await client.open()
    assert fake.calls == [("sampler", {"model_path": weights, "scope": "serverless"})]
    assert client.client is None and await client.publish("start") == weights
    chained = Sequence((1, 2, 3, 4), ((2, 4),), None, (), TRIAL)
    found, tokens = await client.compute_logprobs([chained])
    assert found == [[-0.1, -0.1]] and fake.sampler.asked == [[1, 2, 3, 4]]
    assert tokens == {"prefill": 4, "cache": 0, "sample": 1}, "Loops says nothing of its cache"
    await client.close()
    assert fake.sampler.ended == ["deactivated", "closed"]
    client, fake = _client(trains=False)
    await client.open()
    assert fake.calls == [("sampler", {"base_model": MODEL, "scope": "serverless"})]


# -------------------------------------------------------------------- the step


async def test_a_step_reaches_loops_as_its_own_datums_and_adam_settings() -> None:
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
        assert isinstance(sent, loops.Datum)
        assert set(sent.loss_fn_inputs) == {"target_tokens", "logprobs", "advantages"}
    first = fake.run.sent[0]
    assert first.model_input.to_ints() == [1, 2, 3]
    assert first.loss_fn_inputs["target_tokens"].data == [2, 3, 4]
    assert first.loss_fn_inputs["target_tokens"].dtype == "int64"
    assert first.loss_fn_inputs["advantages"].data == [0.0, 1.0, -1.0]
    assert first.loss_fn_inputs["logprobs"].data == [0.0, -0.5, -0.5]
    for params in (call[1] for call in fake.run.calls if call[0] == "optim_step"):
        assert isinstance(params, loops.AdamParams)
        assert (params.learning_rate, params.beta1, params.beta2) == (2e-5, 0.9, 0.95)
        assert (params.eps, params.weight_decay, params.grad_clip_norm) == (1e-8, 0.1, 1.0)


async def test_a_loss_of_the_recipes_own_trains_through_loops_custom_pass() -> None:
    """Loops's own code reads the logprobs, summed over the tokens, and sends minus the loss's
    gradient as the weights: each target at its advantage, for the policy gradient."""
    client, fake = _client(FakeLoops(run=Customized()))
    await client.open()
    adam = tinker.AdamParams(beta1=0.9, beta2=0.95, eps=1e-8)
    own = Custom(reinforce)
    trained = await client.fit([[_datum(), _datum(6)], [_datum()]], adam, 2e-5, own, None)
    assert trained == [pytest.approx([-0.3] * n) for n in (3, 5, 3)]
    kinds = [call[0] for call in fake.run.calls]
    assert kinds == ["forward", "forward_backward", "optim_step"] * 2
    assert fake.run.calls[0][1:] == ("cross_entropy", {"skip_token_normalization": True})
    assert fake.run.calls[1][1:] == ("cross_entropy", {"skip_token_normalization": True})
    read, backward = fake.run.sent[0], fake.run.sent[2]
    assert isinstance(read, loops.Datum) and set(read.loss_fn_inputs) == {
        "target_tokens",
        "weights",
    }
    assert read.loss_fn_inputs["weights"].data == [0.0, 0.0, 0.0]
    assert backward.loss_fn_inputs["weights"].data == [0.0, 1.0, -1.0], "each at its advantage"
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


async def test_saves_carry_their_ttl_and_return_loops_paths() -> None:
    client, fake = _client()
    await client.open()
    assert await client.publish("sample-1") == "bt://loops:r1/sampler_weights/sample-1"
    assert await client.save_state("step-1", ttl_seconds=604800) == "bt://loops:r1/weights/step-1"
    await client.load_state(STATE)
    assert fake.run.calls == [
        ("save_weights_for_sampler", "sample-1", SERVE_TTL),
        ("save_state", "step-1", 604800),
        ("load_state_with_optimizer", STATE),
    ]


async def test_close_deactivates_the_run_once_and_names_one_that_will_not_stop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, fake = _client()
    await client.open()
    await client.close()
    await client.close("errored", "RuntimeError: late")
    assert fake.run.ended == ["deactivated", "closed"] and client.service is None
    client, fake = _client(FakeLoops(run=FakeRun(run_id="r9", stuck=True)))
    await client.open()
    with caplog.at_level(logging.WARNING, logger="shipyard.models.clients.baseten"):
        await client.close()
    assert "could not deactivate the Loops run r9" in caplog.text
    assert fake.run.ended == ["closed"]
