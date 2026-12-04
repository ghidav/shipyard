"""Tests for the losses `update` trains with: Tinker's table of them, the check that refuses a
loss or a setting none of them has before anything is scored or sent, and the inputs each loss
is sent, on Tinker and on Together alike; and a loss of the recipe's own, which is handed the
datums `update` made whatever a provider sends, and trains through each provider's custom
pass."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import tinker
import torch

from shipyard.groups import Sequence, Trial
from shipyard.jobs.harnesses import Harness
from shipyard.models.clients.tinker import (
    LOSSES,
    Custom,
    check_loss,
    custom,
    datum,
    loss_name,
    reads,
    sent,
)
from shipyard.models.clients.together import LOSS_TYPES, sample
from tests.fakes import Alternating, FakeProxy, Harbor, made
from tests.runs import GRPO, ONE_STEP, rows, run_toml, train
from tests.service import FakeService

TRIAL = Trial("j", Path("t"), Harness(name="pi"), Path("t"))


def _datum(advantage: float) -> tinker.Datum:
    """A datum of four tokens whose last two the model wrote, each at `advantage`."""
    sequence = Sequence((1, 2, 3, 4), ((2, 4),), None, (), TRIAL)
    return datum(sequence, logprobs=[-0.5, -0.5], advantages=[advantage, advantage])


# ------------------------------------------------------------------------ the table


def test_a_loss_is_one_of_tinkers_and_takes_only_its_own_settings() -> None:
    for name, known in LOSSES.items():
        check_loss(name, None)
        check_loss(name, dict.fromkeys(known.settings, 1.0))
    with pytest.raises(ValueError, match="^no loss 'grpo': the losses are importance_sampling, "):
        check_loss("grpo", None)
    with pytest.raises(
        ValueError,
        match="^the ppo loss takes clip_high_threshold, clip_low_threshold; got clip_low$",
    ):
        check_loss("ppo", {"clip_low": 0.8, "clip_high_threshold": 1.28})
    for bare in ("importance_sampling", "cross_entropy"):
        with pytest.raises(ValueError, match=f"^the {bare} loss takes no settings; got beta$"):
            check_loss(bare, {"beta": 0.05})
    assert set(LOSS_TYPES) == set(LOSSES), "Together trains with each of Tinker's losses"


def test_each_loss_is_sent_only_what_it_reads_and_never_the_mask() -> None:
    made_one = _datum(0.5)
    ratio = {"target_tokens", "logprobs", "advantages"}
    for name in ("importance_sampling", "ppo", "cispo", "dro"):
        assert set(sent(made_one, name).loss_fn_inputs) == ratio
        assert set(sample(made_one, name)["loss_fn_inputs"]) == ratio, "Together's alike"
    weighed = sent(made_one, "cross_entropy").loss_fn_inputs
    assert set(weighed) == {"target_tokens", "weights"}
    advantages = made_one.loss_fn_inputs["advantages"].tolist()
    assert weighed["weights"].tolist() == advantages == [0.0, 0.5, 0.5], "a target's advantage"
    on_together = sample(made_one, "cross_entropy")["loss_fn_inputs"]
    assert set(on_together) == {"target_tokens", "weights"}
    assert on_together["weights"]["data"] == [0.0, 0.5, 0.5]
    assert "mask" in made_one.loss_fn_inputs, "the mask stays here, for the drift metrics"


# ------------------------------------------------------------------------- in a run


class Misspelled(GRPO):  # type: ignore[misc, valid-type]
    """GRPO's step, with PPO's lower clip threshold misspelled."""

    async def step(self) -> None:
        groups = await self.rollout(
            self.draw(),
            model=self.agent,
            harness=self.recipe.harness,
            attempts=self.recipe.group_size,
            modules=self.state.modules,
        )
        await self.score(groups)
        await self.update(self.agent, groups, loss="ppo", loss_config={"clip_low": 0.8})


async def test_update_refuses_a_misspelled_setting_before_anything_is_scored_or_sent(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    """The proxy recorded no logprobs, so an update would score the sequences first."""
    proxy, service = fakes
    proxy.default = [replace(made(), inference_logprobs=())]
    harbor(Alternating())
    with pytest.raises(ValueError, match="^the ppo loss takes .*; got clip_low$"):
        await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs", Misspelled)
    passes = [
        call[0] for call in service.client.calls if call[0] in ("forward", "forward_backward")
    ]
    assert passes == [], "nothing was scored or trained"


class Imitating(GRPO):  # type: ignore[misc, valid-type]
    """GRPO's rollout trained with `cross_entropy`: each graded trial's tokens at weight 1."""

    async def step(self) -> None:
        groups = await self.rollout(
            self.draw(),
            model=self.agent,
            harness=self.recipe.harness,
            attempts=self.recipe.group_size,
            modules=self.state.modules,
        )
        for group in groups:
            for trial in group.graded:
                trial.set_advantage(1.0)
        await self.update(self.agent, groups, loss="cross_entropy")


async def test_update_with_cross_entropy_weighs_each_target_by_its_advantage(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    _, service = fakes
    harbor(Alternating())
    await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs", Imitating)
    passes = [call for call in service.client.calls if call[0] == "forward_backward"]
    assert passes and all(call[2] == "cross_entropy" for call in passes)
    trained = service.client.sent
    assert trained and all(
        set(one.loss_fn_inputs) == {"target_tokens", "weights"} for one in trained
    )
    assert {w for one in trained for w in one.loss_fn_inputs["weights"].tolist()} == {0.0, 1.0}


# ------------------------------------------------------------ a loss of the recipe's own


def reinforce(
    data: list[tinker.Datum], logprobs: list[torch.Tensor], scale: float = 1.0
) -> tuple[torch.Tensor, dict[str, float]]:
    """The policy gradient as a loss of the recipe's own: minus each target's logprob at its
    advantage. Its gradient in a target's logprob is minus that advantage, so a provider's
    backward pass weighs each target by its advantage, as `cross_entropy` is sent."""
    terms = [
        -(one.loss_fn_inputs["advantages"].to_torch() * scored).sum()
        for one, scored in zip(data, logprobs, strict=True)
    ]
    total = scale * torch.stack(terms).sum()
    return total, {"sequences": float(len(data)), "total": total.detach()}


def test_a_loss_of_the_recipes_own_takes_no_settings_and_reads_every_input() -> None:
    check_loss(reinforce, None)
    check_loss(reinforce, {})
    with pytest.raises(ValueError, match="^a loss of the recipe's own takes no loss_config; got"):
        check_loss(reinforce, {"scale": 2.0})
    assert {"logprobs", "advantages", "mask"} <= set(reads(reinforce)), "scored first if need be"
    assert reads("cross_entropy") == ("weights",)
    assert [loss_name(one) for one in ("ppo", reinforce, partial(reinforce, scale=2.0))] == [
        "ppo",
        "reinforce",
        "reinforce",
    ]


def test_a_loss_of_the_recipes_own_is_sent_only_the_targets_and_handed_every_input() -> None:
    made_one = _datum(0.5)
    stripped = custom(made_one)
    assert set(stripped.loss_fn_inputs) == {"target_tokens", "weights"}
    assert stripped.loss_fn_inputs["weights"].tolist() == [0.0, 0.0, 0.0]
    handed: list[Any] = []

    def spy(data: list[tinker.Datum], logprobs: list[torch.Tensor]) -> Any:
        handed.append((data, logprobs))
        return reinforce(data, logprobs)

    own = Custom(spy)
    scored = [torch.tensor([-9.0, -0.25, -0.75], requires_grad=True)]
    value, measured = own.on([made_one])(["whatever the SDK sends"], scored)
    ((data, logprobs),) = handed
    assert data == [made_one], "the datum update made, with every input"
    assert set(data[0].loss_fn_inputs) == {"target_tokens", "logprobs", "advantages", "mask"}
    assert logprobs[0].tolist() == [0.0, -0.25, -0.75], "0 off the targets, scored or not"
    value.backward()
    assert scored[0].grad is not None
    assert scored[0].grad.tolist() == [0.0, -0.5, -0.5], "minus each target's advantage"
    assert measured == {"sequences": 1.0, "total": pytest.approx(0.5)}
    own.on([made_one, made_one])(None, [torch.zeros(3), torch.zeros(3)])
    assert own.mean() == {"sequences": 1.5, "total": pytest.approx(0.25)}, "each, over the calls"
    with pytest.raises(ValueError, match="^1 datums were sent and 2 scored$"):
        own.on([made_one])(None, [torch.zeros(3), torch.zeros(3)])


class Reinforced(GRPO):  # type: ignore[misc, valid-type]
    """GRPO's step, with its policy gradient as a loss of the recipe's own."""

    async def step(self) -> None:
        groups = await self.rollout(
            self.draw(),
            model=self.agent,
            harness=self.recipe.harness,
            attempts=self.recipe.group_size,
            modules=self.state.modules,
        )
        await self.score(groups)
        await self.update(self.agent, groups, loss=reinforce)


async def test_update_trains_with_a_loss_of_the_recipes_own_and_writes_its_metrics(
    tmp_path: Path, fakes: tuple[FakeProxy, FakeService], harbor: Harbor
) -> None:
    """The proxy recorded no logprobs, so the sequences are scored first, as for a ratio; the
    custom pass weighs each target by its advantage, as the policy gradient does."""
    proxy, service = fakes
    proxy.default = [replace(made(), inference_logprobs=())]
    harbor(Alternating())
    directory = await train(run_toml(tmp_path, **ONE_STEP), tmp_path / "runs", Reinforced)
    passes = ("forward", "forward_backward", "forward_backward_custom", "optim_step")
    kinds = [call[0] for call in service.client.calls if call[0] in passes]
    assert kinds == ["forward", "forward_backward_custom", "optim_step"]
    backward = service.client.backward
    assert backward and all(
        set(one.loss_fn_inputs) == {"target_tokens", "weights"} for one in backward
    )
    weights = {w for one in backward for w in one.loss_fn_inputs["weights"].tolist()}
    assert weights == {0.0, 0.5, -0.5}, "each target at its advantage, the rest at 0"
    (row,) = rows(directory)
    assert row["loss"] == "reinforce"
    assert row["loss_sequences"] == row["sequences"], "one pass: every sequence in it"
    assert "loss_total" in row and row["kl_v1"] is not None
