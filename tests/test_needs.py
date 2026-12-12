"""Tests for `shipyard.run.needs` and the CLI around it: what a run needs of this machine, said
before anything opens, by `shipyard run`, which then makes no run, and by `--dry`, which says the
missing datasets beside it; a config or trainer file that is not there, or that imports a package
not installed here; and the CLI's own flags."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from shipyard.cli import app, versions
from shipyard.config import load
from shipyard.models.clients import CLIENTS
from shipyard.run import needs
from shipyard.run.needs import PROVIDERS, missing_module, unmet
from tests.runs import GRPO, GRPO_FILE, run_toml
from tests.test_connect import agent_keys
from tests.test_overrides import ANSI

NO_KEYS = ("TOGETHER_API_KEY", "BASETEN_API_KEY", "FIREWORKS_API_KEY", "TINKER_CREDENTIAL_CMD")


@pytest.fixture(autouse=True)
def no_login(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No key in the shell, none `tinker auth login` kept, and no Modal login; and cloudflared
    installed, to open a tunnel with."""
    for name in (*NO_KEYS, *needs.MODAL_KEYS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "tinker.lib._auth_token_provider.ApiKeyAuthProvider.create_from_stored",
        staticmethod(lambda path=None: None),
    )
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "no-modal.toml"))
    monkeypatch.setattr("harness_proxy.tunnel.found", lambda: ("/usr/bin/cloudflared", []))


def _unmet(tmp_path: Path, **keys: object) -> list[str]:
    sandbox = keys.pop("sandbox", None)
    replacements = agent_keys(**keys)
    if sandbox is not None:
        replacements["concurrency = 2"] = f'concurrency = 2\nsandbox = "{sandbox}"'
    return unmet(load(run_toml(tmp_path, **replacements), GRPO.Recipe))


def test_every_provider_shipyard_opens_a_model_on_says_what_it_needs() -> None:
    assert set(PROVIDERS) == set(CLIENTS)


def test_a_tinker_model_needs_a_key_the_sdk_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (said,) = _unmet(tmp_path)
    assert said == (
        '[models.agent] provider = "tinker": TINKER_API_KEY is not set: put it in .env, or run '
        "`tinker auth login`"
    )
    monkeypatch.setenv("TINKER_API_KEY", "not-a-key")
    (said,) = _unmet(tmp_path)
    assert "must start with the 'tml-' prefix" in said, "the SDK's own reason"
    monkeypatch.setenv("TINKER_API_KEY", "tml-mine")
    assert _unmet(tmp_path) == []
    (said,) = _unmet(tmp_path, api_key_env="SPINDLE_API_KEY", base_url="https://spindle.example")
    assert said.endswith("SPINDLE_API_KEY, its api_key_env, is not set")


@pytest.mark.parametrize("provider", ["together", "baseten", "fireworks"])
def test_a_model_on_a_provider_needs_its_extra_and_its_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    at = f'[models.agent] provider = "{provider}"'
    key = PROVIDERS[provider].key
    assert _unmet(tmp_path, provider=provider) == [
        f"{at}: {key} is not set: put it in .env, or export it"
    ]
    monkeypatch.setenv(key, "mine")
    assert _unmet(tmp_path, provider=provider) == []
    monkeypatch.setattr(needs.importlib.util, "find_spec", lambda name: None)
    (said,) = _unmet(tmp_path, provider=provider)
    assert said.startswith(f"{at} needs the `{provider}` extra: uv pip install")


def test_a_model_its_provider_serves_is_its_harnesses_to_reach(tmp_path: Path) -> None:
    home = run_toml(
        tmp_path,
        **{"[data]": '[models.reflector]\nmodel = "claude"\nprovider = "anthropic"\n\n[data]'},
    )
    config = load(home, GRPO.Recipe)
    assert [one for one in unmet(config) if "reflector" in one] == []


def test_modal_needs_its_login_from_its_cli_or_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "tml-mine")
    (said,) = _unmet(tmp_path, sandbox="modal")
    assert said.startswith('[rollout] sandbox = "modal": no Modal login here: run `uvx modal')
    (tmp_path / "no-modal.toml").write_text("[default]\n")
    assert _unmet(tmp_path, sandbox="modal") == [], "the login `modal setup` keeps"
    (tmp_path / "no-modal.toml").unlink()
    for name in needs.MODAL_KEYS:
        monkeypatch.setenv(name, "mine")
    assert _unmet(tmp_path, sandbox="modal") == []


def test_a_sandbox_elsewhere_needs_a_way_to_open_the_tunnel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modal's sandboxes reach the proxy through a tunnel this machine opens: cloudflared, else
    Docker running cloudflared's image, which needs Docker's daemon to answer. A sandbox on this
    machine, or a proxy started elsewhere, needs no tunnel."""
    monkeypatch.setenv("TINKER_API_KEY", "tml-mine")
    for name in needs.MODAL_KEYS:
        monkeypatch.setenv(name, "mine")
    assert _unmet(tmp_path, sandbox="modal") == [], "the fixture's cloudflared"
    monkeypatch.setattr("harness_proxy.tunnel.found", lambda: None)
    (said,) = _unmet(tmp_path, sandbox="modal")
    assert said.startswith('[rollout] sandbox = "modal": neither cloudflared nor docker is ')
    assert said.endswith("set [proxy] endpoint_url to a proxy the sandbox reaches")
    assert _unmet(tmp_path) == [], "a docker sandbox reaches the proxy on this machine"
    elsewhere = 'concurrency = 2\nsandbox = "modal"\n\n[proxy]\nendpoint_url = "https://p.example"'
    config = load(run_toml(tmp_path, **{"concurrency = 2": elsewhere}), GRPO.Recipe)
    assert unmet(config) == [], "a proxy started elsewhere"
    monkeypatch.setattr("harness_proxy.tunnel.found", lambda: ("/usr/bin/docker", []))
    monkeypatch.setattr(needs, "_answers", lambda docker: False)
    (said,) = _unmet(tmp_path, sandbox="modal")
    assert "Docker is not running" in said and said.endswith("start Docker, or install cloudflared")
    monkeypatch.setattr(needs, "_answers", lambda docker: True)
    assert _unmet(tmp_path, sandbox="modal") == []


def test_a_checkpoint_left_as_a_placeholder_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "tml-mine")
    given = "tinker://<the grpo run>/sampler_weights/step-80"
    (said,) = _unmet(tmp_path, from_checkpoint=given)
    assert said == (
        f'[models.agent] from_checkpoint = "{given}": <the grpo run> is a placeholder: name a '
        "checkpoint, as the training run's checkpoints.jsonl lists them"
    )
    assert _unmet(tmp_path, from_checkpoint="tinker://run:train:0/weights/final") == []


def test_run_refuses_what_it_lacks_before_it_makes_a_run(tmp_path: Path) -> None:
    home, runs = run_toml(tmp_path, **agent_keys(provider="fireworks")), tmp_path / "runs"
    result = CliRunner().invoke(app, ["run", str(home), str(GRPO_FILE), "--root", str(runs)])
    assert result.exit_code == 1, result.output
    assert "FIREWORKS_API_KEY is not set" in result.output and "Traceback" not in result.output
    assert not runs.exists(), "no directory for a run that could not start"


def test_dry_says_what_the_run_lacks_beside_the_config(tmp_path: Path) -> None:
    home = run_toml(tmp_path, **agent_keys(provider="fireworks"))
    result = CliRunner().invoke(app, ["run", str(home), str(GRPO_FILE), "--dry"])
    assert result.exit_code == 1
    assert 'provider = "fireworks"\n' in result.stdout, "the config, as the run reads it"
    assert "FIREWORKS_API_KEY is not set" in result.stderr
    assert result.stderr.rstrip().endswith("the run would stop before it opens; no run was made")


def test_dry_says_a_missing_dataset_beside_a_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dry run that lacks a key stops before it makes the trainer, which finds the datasets,
    and still says the ones `[data]` names that are not under tasks/."""
    monkeypatch.chdir(tmp_path)
    home = run_toml(tmp_path, **{'train = "four"': 'train = "absent"'})
    result = CliRunner().invoke(app, ["run", str(home), str(GRPO_FILE), "--dry"])
    assert result.exit_code == 1
    assert "TINKER_API_KEY is not set" in result.stderr
    assert "no dataset at tasks/absent" in result.stderr
    assert result.stderr.rstrip().endswith("the run would stop before it opens; no run was made")


def test_a_config_that_is_not_there_is_said_not_to_be(tmp_path: Path) -> None:
    missing = tmp_path / "recipes" / "nonexistent"
    for dry in ([], ["--dry"]):
        result = CliRunner().invoke(app, ["run", str(missing), *dry])
        said = f"{missing} does not exist: give a run.toml, or the folder that holds one"
        assert result.exit_code == 1 and said in result.output and "Traceback" not in result.output


def test_a_trainer_that_imports_a_package_not_installed_names_its_extra(tmp_path: Path) -> None:
    error = ModuleNotFoundError("No module named 'gepa'", name="gepa")
    said = missing_module(Path("recipes/gepa/trainer.py"), error)
    assert said == (
        "recipes/gepa/trainer.py imports gepa, which is not installed here: "
        'uv pip install "shipyard-rl[gepa]", or uv tool install "shipyard-rl[gepa]"'
    )
    own = ModuleNotFoundError("x", name="shipyard_recipe_0123abcd.reflect")
    assert missing_module(Path("trainer.py"), own) is None, "the recipe's own module: a bug"
    home = run_toml(tmp_path)
    (home / "mine.py").write_text("import not_installed_anywhere  # noqa\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["run", str(home), str(home / "mine.py"), "--dry"])
    assert result.exit_code == 1 and "Traceback" not in result.output
    assert "imports not_installed_anywhere, which is not installed here: its recipe's" in (
        result.output
    )


def test_the_cli_says_its_version_and_takes_h_for_help() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0 and result.output.strip() == versions()
    assert versions().startswith("shipyard-rl ") and ", harness-proxy " in versions()
    result = CliRunner().invoke(app, ["run", "-h"])
    assert result.exit_code == 0 and "CONFIG" in result.output and "TRAINER" in result.output


@pytest.mark.parametrize("given", [["--help"], ["run", "--help"], ["resume", "--help"]])
def test_help_shows_no_value_beside_a_flag(given: list[str]) -> None:
    """A flag such as --dry takes no value, so its help shows none: Typer 0.29 shows <bool>."""
    result = CliRunner().invoke(app, given)
    shown = ANSI.sub("", result.output)
    assert result.exit_code == 0 and "--help" in shown
    assert "<bool>" not in shown and "BOOLEAN" not in shown
