"""Tests for the Baseten backend: a proxy that samples Loops checkpoints through samplers of its
own session, each answering as Tinker's sampling client does; using a fake Loops SDK client."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import tinker

pytest.importorskip("baseten.loops")

from harness_proxy.backends import baseten  # noqa: E402 - after the optional SDK is found
from harness_proxy.chat import Refused  # noqa: E402
from harness_proxy.client import Proxy  # noqa: E402
from harness_proxy.server import Lane, Server  # noqa: E402
from proxies import MODEL, FakeRenderer, ask, ids, opened, recorded, root  # noqa: E402

WEIGHTS = "bt://loops:r1/sampler_weights/sample-1"


@dataclass
class FakeSampler:
    """Fake Loops sampling client: answers `answer` as token ids, and keeps what it was asked.
    `stuck` makes its deactivation fail, as a sampler Baseten will not stop does."""

    answer: str = "hi"
    sampler_id: str = "s1"
    stuck: bool = False
    asked: list[dict[str, Any]] = field(default_factory=list)
    ended: list[str] = field(default_factory=list)

    async def sample_async(self, **asked: Any) -> Any:
        self.asked.append(asked)
        tokens = [ord(character) for character in self.answer]
        drawn = SimpleNamespace(tokens=tokens, logprobs=[-0.5] * len(tokens), stop_reason="stop")
        scored = [None, -0.25] if asked["include_prompt_logprobs"] else None
        return SimpleNamespace(sequences=[drawn] * asked["num_samples"], prompt_logprobs=scored)

    async def deactivate_async(self) -> None:
        if self.stuck:
            raise RuntimeError("the sampler would not stop")
        self.ended.append("deactivated")

    async def aclose(self) -> None:
        self.ended.append("closed")


@dataclass
class FakeLoops:
    """Fake Loops `ServiceClient`: makes a sampler for each request, kept in `made` beside what
    it was asked for, and lists `models` as its capabilities."""

    models: list[Any] = field(default_factory=list)
    made: list[tuple[dict[str, Any], FakeSampler]] = field(default_factory=list)
    stuck: bool = False

    async def create_sampling_client_async(self, **asked: Any) -> FakeSampler:
        sampler = FakeSampler(sampler_id=f"s{len(self.made) + 1}", stuck=self.stuck)
        self.made.append((asked, sampler))
        return sampler

    async def get_server_capabilities_async(self) -> Any:
        return SimpleNamespace(supported_models=self.models)


def listed(name: str, **lengths: int | bool | None) -> Any:
    """A model as Loops's capabilities list it, with the sequence lengths given."""
    known = {"max_enabled_seq_len": None, "max_seq_len": None, "max_context_length": None}
    return SimpleNamespace(model_name=name, **{**known, **lengths})  # serverless unless said


def on_baseten(loops: FakeLoops) -> Server:
    lane = Lane(
        name="agent",
        model=MODEL,
        renderer=FakeRenderer(),
        backend="baseten",
        max_tokens=64,
        max_context=4096,
        _service=baseten.Service(client=loops),
    )
    return Server(lanes=[lane], host="127.0.0.1", bind="127.0.0.1", control_token="ctl")


async def test_a_baseten_proxy_samples_each_weights_through_a_sampler_of_its_own() -> None:
    loops = FakeLoops()
    async with on_baseten(loops) as started:
        reply = await ask(started, "t1")
        assert reply.status_code == 200
        assert reply.json()["choices"][0]["message"]["content"] == "hi"
        token = await opened(started, "t2", weights=WEIGHTS)
        with pytest.raises(RuntimeError, match="is not a bt:// path"):
            proxy = Proxy(origin=root(started), control_token=started.control_token)
            await proxy.open("t3", weights="tinker://run/sampler_weights/sample-1")
        await ask(started, "t2", key=token)
        (first,), (second,) = recorded(started, "t1"), recorded(started, "t2")
    (base, on_base), (tuned, on_tuned) = loops.made
    assert base == {"base_model": MODEL, "scope": "serverless"}
    assert tuned == {"model_path": WEIGHTS, "scope": "serverless"}, "shared capacity alone"
    (asked,) = on_base.asked
    assert asked["prompt"].to_ints() == list(ids("go")) and asked["num_samples"] == 1
    assert type(asked["prompt"]).__module__.startswith("baseten.loops"), "Loops's own types"
    assert type(asked["sampling_params"]).__module__.startswith("baseten.loops")
    assert (first.weights, second.weights) == (None, WEIGHTS)
    assert first.completion_token_ids == ids("hi") and first.inference_logprobs == (-0.5, -0.5)
    assert first.cached_tokens == 0, "Loops's SDK reports no cached prompt tokens"
    assert first.stop_reason == "stop"
    assert on_base.ended == on_tuned.ended == ["deactivated", "closed"], "none is left up"


def test_a_prompt_and_its_sampling_settings_cross_as_loops_types() -> None:
    pictured = tinker.ModelInput(
        chunks=[
            tinker.types.EncodedTextChunk(tokens=[1, 2]),
            tinker.types.ImageChunk(data=b"png!", format="png", expected_tokens=3),
            tinker.types.EncodedTextChunk(tokens=[7]),
        ]
    )
    found = baseten.wire_input(pictured)
    kinds = [(type(chunk).__name__, chunk.length) for chunk in found.chunks]
    assert kinds == [("EncodedTextChunk", 2), ("ImageChunk", 3), ("EncodedTextChunk", 1)]
    assert found.chunks[1].data == b"png!" and found.chunks[1].format == "png"
    asked = tinker.SamplingParams(max_tokens=8, seed=3, stop=[90210], temperature=0.7, top_k=40)
    params = baseten.wire_params(asked)
    assert (params.max_tokens, params.seed, params.stop) == (8, 3, [90210]), "token-id stops too"
    assert (params.temperature, params.top_k, params.top_p) == (0.7, 40, 1.0)
    assert baseten.wire_params(tinker.SamplingParams(stop="</done>")).stop == "</done>"


async def test_baseten_refuses_an_image_of_no_known_length_before_it_samples() -> None:
    sampler = FakeSampler()
    unsized = SimpleNamespace(
        chunks=[
            tinker.types.EncodedTextChunk(tokens=[1, 2]),
            SimpleNamespace(type="image", data=b"png!", format="png", expected_tokens=None),
        ]
    )
    with pytest.raises(Refused, match="inline images of a known length"):
        await baseten.Sampler(sampler).sample_async(unsized, 1, tinker.SamplingParams())
    assert sampler.asked == []


async def test_a_scoring_request_gets_its_prompt_logprobs_and_no_cached_tokens() -> None:
    sampler = FakeSampler()
    prompt = tinker.ModelInput.from_ints([1, 2])
    params = tinker.SamplingParams(max_tokens=1)
    found = await baseten.Sampler(sampler).sample_async(
        prompt=prompt, num_samples=1, sampling_params=params, include_prompt_logprobs=True
    )
    assert found.prompt_logprobs == [None, -0.25] and found.prompt_cache_hit_tokens == 0
    assert [list(one.tokens) for one in found.sequences] == [list(ids("hi"))]


async def test_the_context_is_the_longest_sequence_the_workspace_may_run() -> None:
    loops = FakeLoops(
        models=[
            listed("a/enabled", max_enabled_seq_len=65536, max_seq_len=262144),
            listed("a/unsaid", max_seq_len=131072, max_context_length=131072),
            listed("a/old-server", max_context_length=40960),
            listed("a/nothing"),
            listed("a/own-gpus", max_enabled_seq_len=131072, serverless=False),
            listed("a/unapproved", max_seq_len=262144, serverless=True, enabled=False),
        ]
    )
    service = baseten.Service(client=loops)
    assert await baseten.context_of(service, "a/enabled") == 65536
    assert await baseten.context_of(service, "a/unsaid") == 131072
    assert await baseten.context_of(service, "a/old-server") == 40960
    assert await baseten.context_of(service, "a/nothing") is None
    assert await baseten.context_of(service, "a/unlisted") is None
    assert await baseten.context_of(service, "a/own-gpus") is None, "not on shared capacity"
    assert await baseten.context_of(service, "a/unapproved") is None, "not the workspace's"
    served = await service.get_server_capabilities_async()
    assert [one.model_name for one in served.supported_models][-1] == "a/nothing"


async def test_a_session_needs_baseten_key_and_runs_on_shared_capacity_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[str] = []

    class Session:
        def __init__(self) -> None:
            made.append("session")

    monkeypatch.setattr("baseten.loops.ServiceClient", Session)
    monkeypatch.delenv("BASETEN_API_KEY", raising=False)
    monkeypatch.delenv("BASETEN_LOOPS_SCOPE", raising=False)
    with pytest.raises(ValueError, match="BASETEN_API_KEY is not set"):
        await baseten.connect(metadata=None, session=None)
    monkeypatch.setenv("BASETEN_API_KEY", "k")
    monkeypatch.setenv("BASETEN_LOOPS_SCOPE", "dedicated")
    with pytest.raises(ValueError, match="shared capacity alone"):
        await baseten.connect(metadata=None, session=None)
    assert made == [], "nothing is asked of Baseten before both hold"
    monkeypatch.delenv("BASETEN_LOOPS_SCOPE")
    service = await baseten.connect(metadata={"shipyard_run": "r"}, session=None)
    assert isinstance(service.client, Session) and await service.session() is service.client
    assert made == ["session"], "one session, made once"
    import os

    assert os.environ["BASETEN_LOOPS_SCOPE"] == "serverless", "a resumed run reads it there"


async def test_closing_survives_a_sampler_that_will_not_stop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    loops = FakeLoops(stuck=True)
    service = baseten.Service(client=loops)
    await baseten.sampler(service, MODEL, None)
    with caplog.at_level(logging.WARNING, logger="harness_proxy.backends.baseten"):
        await baseten.close(service)
    assert "could not deactivate the Loops sampler s1" in caplog.text
    assert loops.made[0][1].ended == ["closed"] and service.samplers == []
