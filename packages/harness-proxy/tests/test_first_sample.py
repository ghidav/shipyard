"""Tests of a lane's first sample: one token on the weights the lane serves, which the run has it
take before any trial opens, so a sampler that cannot answer stops the run, not its trials. The
run's own client asks a real server for each."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from harness_proxy.client import Proxy
from harness_proxy.server import Server
from harness_proxy.wire import Sampled, sampling_path
from proxies import LANE, FakeSampler, root, server


def run_side(started: Server, token: str | None = None) -> Proxy:
    """The proxy as the run holds it, with the control token it was started with."""
    return Proxy(root(started), token or started.control_token)


async def test_a_lane_takes_its_first_sample_as_one_token_on_the_weights_it_serves() -> None:
    samplers: dict[str | None, FakeSampler] = {}

    def made(path: str | None) -> FakeSampler:
        return samplers.setdefault(path, FakeSampler("OK"))

    async with server(by_path=made) as started:
        proxy = run_side(started)
        base = await proxy.first_sample(LANE)
        await proxy.serve(LANE, "tinker://w/start")
        trained = await proxy.first_sample(LANE)
    assert base is not None and base.weights is None, "the base model, before any publish"
    assert trained is not None and trained.weights == "tinker://w/start"
    assert trained.seconds >= 0
    [asked] = samplers["tinker://w/start"].asked
    assert asked.max_tokens == 1, "one token: what a first call needs, and no more"


class Down:
    """A sampling client whose sampler fails, with an error of several lines, as a server's
    traceback is."""

    async def sample_async(self, prompt: Any, num_samples: int, sampling_params: Any) -> Any:
        raise ConnectionError("engines failed to load\n  ray::Worker.forward()\nout of memory")


async def test_a_sampler_that_fails_stops_the_run_with_its_whole_error() -> None:
    async with server(Down()) as started:
        with pytest.raises(RuntimeError) as refused:
            await run_side(started).first_sample(LANE)
    said = str(refused.value)
    assert f"refused lane {LANE}'s first sample: 502" in said
    assert "ConnectionError: engines failed to load" in said and "out of memory" in said, (
        "every line of the sampler's error reaches the run"
    )


class Hung:
    """A sampling client whose sampler does not answer until the test lets it go."""

    def __init__(self) -> None:
        self.go = asyncio.Event()

    async def sample_async(self, prompt: Any, num_samples: int, sampling_params: Any) -> Any:
        await self.go.wait()


async def test_a_sampler_that_never_answers_is_named_once_the_wait_is_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("harness_proxy.client.FIRST_SAMPLE_SECONDS", 0.2)
    hung = Hung()
    async with server(hung) as started:
        with pytest.raises(RuntimeError, match=f"lane {LANE}'s sampler did not answer"):
            await run_side(started).first_sample(LANE)
        hung.go.set()  # so the server does not wait on it as it stops


async def test_only_the_run_has_a_lane_the_proxy_serves_take_its_first_sample() -> None:
    async with server() as started:
        with pytest.raises(RuntimeError, match="first sample: 401"):
            await run_side(started, "a-trials-token").first_sample(LANE)
        with pytest.raises(RuntimeError, match="lane nobody's first sample: 400"):
            await run_side(started).first_sample("nobody")


async def test_a_first_sample_is_asked_once_and_an_older_proxy_takes_none() -> None:
    asked: list[httpx.Request] = []
    answers = [httpx.Response(502, json={"error": "the sampler failed"}), httpx.Response(404)]

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return answers[len(asked) - 1]

    proxy = Proxy("http://proxy", "token", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="the sampler failed"):
        await proxy.first_sample(LANE)
    assert len(asked) == 1, "a failed first sample is not asked again"
    assert asked[0].url.path == sampling_path(LANE)
    assert await proxy.first_sample(LANE) is None, "a proxy without the route takes none"


def test_a_first_sample_reads_back_as_it_was_answered() -> None:
    sampled = Sampled("tinker://w/start", 6.5)
    assert Sampled.of(sampled.body) == sampled
    assert Sampled.of({"weights": None, "seconds": 2}) == Sampled(None, 2.0), "the base model"
