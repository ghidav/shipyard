"""Tests for the Fireworks backend: a proxy that samples the checkpoints of Fireworks's
serverless training, each through a sampler made in a session of its own and deleted at once,
answering as Tinker's sampling client does; using fakes of the SDK's clients and its own types
for what a request returns."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import tinker

sdk = pytest.importorskip("fireworks.training.sdk")

from fireworks.training.sdk.sampling import (  # noqa: E402 - after the optional SDK is found
    SampledCompletion,
    SampledRequestResult,
    ServerMetrics,
)

from harness_proxy.backends import fireworks  # noqa: E402
from harness_proxy.chat import Refused  # noqa: E402
from harness_proxy.client import Proxy  # noqa: E402
from harness_proxy.server import Lane, Server  # noqa: E402
from proxies import MODEL, FakeRenderer, ask, ids, opened, recorded, root  # noqa: E402

ID = "accounts/fireworks/models/qwen3-8b"
RUN = "acme/run-" + "0" * 32
WEIGHTS = f"fireworks://{RUN}/sampler_weights/sample-1-0a1b2c3d"
RECORD = {
    "name": ID,
    "huggingFaceUrl": f"https://huggingface.co/{MODEL}",
    "contextLength": 262144,
    "trainingContextLength": 131072,
    "supportsServerlessTraining": True,
}


@dataclass
class FakeDeployment:
    """Fake of the SDK's `DeploymentSampler`: answers `answer` after the prompt, as the SDK's
    own completion, with its server's count of the prompt tokens its cache held."""

    answer: str = "hi"
    cached: int | None = 3
    finish: str = "stop"
    asked: list[tuple[list[int], dict[str, Any]]] = field(default_factory=list)

    async def sample_with_prompt_tokens_result(
        self, prompt_token_ids: list[int], **asked: Any
    ) -> SampledRequestResult:
        self.asked.append((list(prompt_token_ids), asked))
        tokens = [ord(character) for character in self.answer]
        before = max(len(prompt_token_ids) - 1, 0) if asked.get("echo") else 0
        completion = SampledCompletion(
            text=self.answer,
            full_tokens=[*prompt_token_ids, *tokens],
            prompt_len=len(prompt_token_ids),
            finish_reason=self.finish,
            completion_len=len(tokens),
            inference_logprobs=[-0.25] * before + [-0.4] * len(tokens),
            sampling_logprobs=[None] * before + [-0.5] * len(tokens),
            logprobs_echoed=bool(asked.get("echo")),
        )
        metrics = ServerMetrics(
            prompt_tokens=len(prompt_token_ids), cached_prompt_tokens=self.cached
        )
        return SampledRequestResult([completion], metrics, "request", 1, 0.0)

    async def sample_with_prompt_tokens(
        self, prompt_token_ids: list[int], n: int = 1, **asked: Any
    ) -> list[SampledCompletion]:
        """What the SDK's own `sample_async` calls, for the test that reads as it does."""
        return (await self.sample_with_prompt_tokens_result(prompt_token_ids, **asked)).completions

    def close(self) -> None:
        return None


@dataclass
class FakeSession:
    """Fake of the SDK's service client: a session that makes a sampler and records how it
    ended. `stuck` makes its deletion fail, as a session Fireworks will not end does."""

    pool: Pool
    training_session_id: str = "ts-1"
    ended: list[str] = field(default_factory=list)

    def create_sampling_client(self, **asked: Any) -> Any:
        made = SimpleNamespace(deployment_sampler=FakeDeployment())
        self.pool.made.append((asked, made.deployment_sampler))
        return made

    def delete_training_session(self) -> None:
        if self.pool.stuck:
            raise RuntimeError("the session would not end")
        self.ended.append("deleted")

    def close(self) -> None:
        self.ended.append("closed")


@dataclass
class Pool:
    """Fake of Fireworks's shared pool: opens a session each time one is asked for, and keeps
    each beside every sampler they made."""

    stuck: bool = False
    sessions: list[FakeSession] = field(default_factory=list)
    made: list[tuple[dict[str, Any], FakeDeployment]] = field(default_factory=list)

    def opens(self) -> FakeSession:
        self.sessions.append(FakeSession(self, f"ts-{len(self.sessions) + 1}"))
        return self.sessions[-1]


def service(pool: Pool | None = None, *records: dict[str, Any]) -> fireworks.Service:
    """The backend's service on a fake pool, whose catalog holds `records`, or `RECORD`."""
    held = pool or Pool()
    return fireworks.Service(opens=held.opens, models=fireworks.pool(list(records or [RECORD])))


def on_fireworks(pool: Pool) -> Server:
    lane = Lane(
        name="agent",
        model=MODEL,
        renderer=FakeRenderer(),
        backend="fireworks",
        max_tokens=64,
        max_context=4096,
        _service=service(pool),
    )
    return Server(lanes=[lane], host="127.0.0.1", bind="127.0.0.1", control_token="ctl")


async def test_a_fireworks_proxy_samples_each_weights_through_a_sampler_of_its_own() -> None:
    pool = Pool()
    async with on_fireworks(pool) as started:
        reply = await ask(started, "t1")
        assert reply.status_code == 200
        assert reply.json()["choices"][0]["message"]["content"] == "hi"
        token = await opened(started, "t2", weights=WEIGHTS)
        with pytest.raises(RuntimeError, match="is not a fireworks:// path"):
            proxy = Proxy(origin=root(started), control_token=started.control_token)
            await proxy.open("t3", weights="tinker://run/sampler_weights/sample-1")
        await ask(started, "t2", key=token)
        (first,), (second,) = recorded(started, "t1"), recorded(started, "t2")
    (base, on_base), (tuned, _) = pool.made
    assert base == {"base_model": ID, "backend_managed_concurrency": True}, (
        "by Fireworks's id of the model the lane names"
    )
    assert tuned == {
        "model_path": f"{RUN}/sample-1-0a1b2c3d",
        "backend_managed_concurrency": True,
    }, "the checkpoint as the SDK names it, and no window of the SDK's on the run's calls"
    assert [one.ended for one in pool.sessions] == [["deleted", "closed"]] * 2, "none is left"
    ((prompt, asked),) = on_base.asked
    assert prompt == list(ids("go"))
    assert asked == {"max_tokens": 64, "temperature": 1.0, "logprobs": True, "top_p": 1.0}
    assert (first.weights, second.weights) == (None, WEIGHTS)
    assert first.completion_token_ids == ids("hi") and first.inference_logprobs == (-0.5, -0.5)
    assert first.cached_tokens == 2, "the server's count, and no more than the prompt holds"
    assert first.stop_reason == "stop"


@pytest.mark.parametrize("scored", [False, True])
async def test_a_sample_is_read_as_the_sdks_own_sampling_client_reads_it(scored: bool) -> None:
    prompt, params = [5, 6, 7, 8], tinker.SamplingParams(max_tokens=8, top_k=20, seed=3)
    through, deployment = FakeDeployment(), FakeDeployment()
    ours = await fireworks.Sampler(SimpleNamespace(deployment_sampler=through)).sample_async(
        tinker.ModelInput.from_ints(prompt), 1, params, include_prompt_logprobs=scored
    )
    theirs = await sdk.FiretitanSamplingClient(deployment)._sample_async_impl(
        sdk.ModelInput.from_ints(prompt),
        1,
        sdk.SamplingParams(max_tokens=8, top_k=20, seed=3),
        include_prompt_logprobs=scored,
    )
    (drawn,), (expected,) = ours.sequences, theirs.sequences
    assert drawn.tokens == list(expected.tokens) == list(ids("hi"))
    assert drawn.logprobs == list(expected.logprobs) == [-0.5, -0.5]
    assert drawn.stop_reason == expected.stop_reason == "stop"
    assert ours.prompt_logprobs == theirs.prompt_logprobs
    assert ours.prompt_logprobs == ([None, -0.25, -0.25, -0.25] if scored else None)
    assert ours.prompt_cache_hit_tokens == 3
    ((sent_prompt, sent),), ((their_prompt, their_request),) = through.asked, deployment.asked
    assert sent_prompt == their_prompt == prompt
    assert sent == {key: value for key, value in their_request.items() if value is not None}, (
        "the request the SDK's own client sends for the same settings"
    )
    assert (sent["top_k"], sent["seed"], sent["logprobs"]) == (20, 3, True)


async def test_a_sample_that_ran_out_of_tokens_or_came_unscored_says_so() -> None:
    cut = SimpleNamespace(deployment_sampler=FakeDeployment(finish="length", cached=None))
    found = await fireworks.Sampler(cut).sample_async(
        tinker.ModelInput.from_ints([1, 2]), 2, tinker.SamplingParams(max_tokens=2)
    )
    assert [one.stop_reason for one in found.sequences] == ["length", "length"]
    assert found.prompt_cache_hit_tokens == 0, "a server that names no cached tokens held none"
    unscored = SampledCompletion("hi", [1, 2, 104, 105], 2, sampling_logprobs=[-0.5, None])
    with pytest.raises(RuntimeError, match="scored 1 of a completion's 2 tokens"):
        fireworks.sequence(unscored)


def test_sampling_settings_cross_as_the_sdks_sampler_takes_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoded = SimpleNamespace(decode=lambda tokens, skip_special_tokens: f"<{tokens[0]}>")
    monkeypatch.setattr(fireworks.cookbook, "get_tokenizer", lambda model: decoded)
    asked = tinker.SamplingParams(max_tokens=8, seed=3, stop=[90210], temperature=0.7, top_k=40)
    assert fireworks.wire_params(asked, MODEL) == {
        "max_tokens": 8,
        "temperature": 0.7,
        "logprobs": True,
        "top_p": 1.0,
        "top_k": 40,
        "seed": 3,
        "stop": ["<90210>"],
    }, "it stops on strings, so a token-id stop goes as its text"
    plain = fireworks.wire_params(tinker.SamplingParams(stop="</done>"), None)
    assert plain["stop"] == ["</done>"], "one string, not its characters"
    assert "top_k" not in plain and plain["max_tokens"] == 1024
    with pytest.raises(ValueError, match="no tokenizer decodes this token-id stop"):
        fireworks.wire_params(asked, None)


async def test_fireworks_refuses_an_image_before_it_samples() -> None:
    deployment = FakeDeployment()
    pictured = tinker.ModelInput(
        chunks=[
            tinker.types.EncodedTextChunk(tokens=[1, 2]),
            tinker.types.ImageChunk(data=b"png!", format="png", expected_tokens=3),
        ]
    )
    with pytest.raises(Refused, match="samples text tokens"):
        await fireworks.Sampler(SimpleNamespace(deployment_sampler=deployment)).sample_async(
            pictured, 1, tinker.SamplingParams()
        )
    assert deployment.asked == []


async def test_a_model_is_found_in_fireworks_catalog_by_its_name_on_hugging_face(
    caplog: pytest.LogCaptureFixture,
) -> None:
    hub = "https://huggingface.co/"
    catalog = [
        RECORD,
        {**RECORD, "name": "accounts/fireworks/models/sampled", "huggingFaceUrl": f"{hub}a/sampled"}
        | {"trainingContextLength": None},
        {**RECORD, "name": "accounts/fireworks/models/served", "huggingFaceUrl": f"{hub}a/served"}
        | {"supportsServerlessTraining": False},
        {**RECORD, "name": "accounts/fireworks/models/unnamed", "huggingFaceUrl": ""},
        {**RECORD, "name": "accounts/fireworks/models/twin-a", "huggingFaceUrl": f"{hub}a/twin"},
        {**RECORD, "name": "accounts/fireworks/models/twin-b", "huggingFaceUrl": f"{hub}a/twin"},
    ]
    held = service(None, *catalog)
    listed = (await held.get_server_capabilities_async()).supported_models
    assert [one.model_name for one in listed] == [MODEL, "a/sampled", "a/twin", "a/twin"], (
        "the ones the pool trains, that Hugging Face names"
    )
    assert (await held.known(MODEL)).id == ID
    assert await fireworks.context_of(held, MODEL) == 131072, (
        "what it trains at, not all it samples"
    )
    assert await fireworks.context_of(held, "a/sampled") == 262144
    with caplog.at_level(logging.WARNING, logger="harness_proxy.backends.fireworks"):
        assert await fireworks.context_of(held, "a/served") is None
        assert await fireworks.context_of(held, "a/twin") is None
    unserved, twins = (str(one.exc_info[1]) for one in caplog.records)
    assert unserved == (
        "Fireworks's shared pool trains no model named a/served on Hugging Face: it trains "
        f"{MODEL}, a/sampled, a/twin, a/twin"
    )
    assert "trains 2 models named a/twin on Hugging Face" in twins and "twin-a" in twins
    assert [one.args for one in caplog.records] == [("a/served",), ("a/twin",)], (
        "a dry run finds each reason by the model's name"
    )


async def test_the_catalog_is_read_whole_and_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    second = {**RECORD, "name": "accounts/fireworks/models/b", "huggingFaceUrl": "a/b"}
    pages = {None: ([RECORD], "next"), "next": ([second], "")}

    class Client:
        def __init__(self, headers: dict[str, str], timeout: float) -> None:
            self.headers = headers

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *left: object) -> None:
            return None

        def get(self, url: str, params: dict[str, Any]) -> Any:
            asked.append((url, dict(params), self.headers))
            models, following = pages[params.get("pageToken")]
            body = {"models": models, "nextPageToken": following}
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr("httpx.Client", Client)
    monkeypatch.setenv("FIREWORKS_API_KEY", "k")
    held = fireworks.Service()
    assert (await held.known(MODEL)).id == ID
    assert (await held.known("a/b")).id == "accounts/fireworks/models/b", "from the second page"
    assert [(url, page.get("pageToken")) for url, page, _ in asked] == [
        ("https://api.fireworks.ai/v1/accounts/fireworks/models", None),
        ("https://api.fireworks.ai/v1/accounts/fireworks/models", "next"),
    ], "every page, and once for the service"
    assert asked[0][2] == {"Authorization": "Bearer k"}
    pages[None] = ([RECORD], "again")
    pages["again"] = ([], "again")
    with pytest.raises(RuntimeError, match="did not end within 50 pages"):
        fireworks.catalog()

    def refused() -> list[dict[str, Any]]:
        raise RuntimeError("the catalog is down")

    monkeypatch.setattr(fireworks, "catalog", refused)
    with caplog.at_level(logging.WARNING, logger="harness_proxy.backends.fireworks"):
        assert await fireworks.context_of(fireworks.Service(), MODEL) is None
    assert "the catalog is down" in str(caplog.records[-1].exc_info[1])


def test_a_checkpoint_is_named_by_a_path_that_says_its_kind() -> None:
    state = fireworks.path(f"{RUN}/step-3", fireworks.STATE)
    assert state == f"fireworks://{RUN}/weights/step-3" and "/weights/" in state
    weights = fireworks.path(f"{RUN}/sample-1-0a1b2c3d", fireworks.SAMPLER)
    assert weights == WEIGHTS and "/weights/" not in weights, "a run trains on from a state alone"
    assert fireworks.checkpoint(state) == f"{RUN}/step-3"
    assert fireworks.checkpoint(weights) == f"{RUN}/sample-1-0a1b2c3d"
    for other in ("tinker://run/weights/step-3", f"{RUN}/step-3", "fireworks://acme/step-3"):
        with pytest.raises(ValueError, match="is not a checkpoint on Fireworks"):
            fireworks.checkpoint(other)
    assert fireworks.named("Step_3.final") == "step-3-final" and fireworks.named("sample-12") == (
        "sample-12"
    )


async def test_a_lane_needs_fireworks_key_and_asks_nothing_until_it_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_sessions: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "fireworks.training.sdk.FiretitanServiceClient",
        lambda **asked: opened_sessions.append(asked) or "session",
    )
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FIREWORKS_API_KEY is not set"):
        await fireworks.connect(metadata=None, session=None)
    monkeypatch.setenv("FIREWORKS_API_KEY", "k")
    monkeypatch.setenv("TINKER_BASE_URL", "https://tinker.example")
    made = await fireworks.connect(metadata={"shipyard_run": "r"}, session=None)
    assert made.models is None and opened_sessions == [], "nothing is asked of Fireworks yet"
    assert made.opens() == "session"
    assert opened_sessions == [{"api_key": "k", "base_url": fireworks.SERVERLESS}], (
        "its own URL, whatever TINKER_BASE_URL names"
    )


async def test_a_sampler_outlives_a_session_that_will_not_end(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool = Pool(stuck=True)
    with caplog.at_level(logging.WARNING, logger="harness_proxy.backends.fireworks"):
        made = await fireworks.sampler(service(pool), MODEL, None)
    assert "could not delete the Fireworks training session ts-1" in caplog.text
    assert pool.sessions[0].ended == ["closed"], "its client is closed all the same"
    assert made.model == MODEL and made.client.deployment_sampler is pool.made[0][1]
    await fireworks.close(service(pool))
