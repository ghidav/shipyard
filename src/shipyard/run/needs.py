"""What a run needs of the machine it starts on, read before anything opens: each model shipyard
opens, its provider's SDK and key, and the checkpoint it starts from when the config still holds a
placeholder for it; the sandbox's login; and, for a sandbox elsewhere, a way to open the tunnel
that carries its calls to the proxy. `shipyard run` refuses a run that lacks one before it makes
its directory, and `shipyard run --dry` says each it lacks. A key is found, not tried: the
provider says whether it holds as the run opens."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shipyard.config import Config, ModelTable


@dataclass(frozen=True)
class Provider:
    """What a model on a provider needs here: the variable its key is in, and the module of its
    SDK with the extra that installs it, None for one shipyard always installs."""

    key: str
    sdk: str | None = None
    extra: str | None = None


#: The providers shipyard opens a model on, by `[models.<role>] provider`.
PROVIDERS = {
    "tinker": Provider("TINKER_API_KEY"),
    "together": Provider("TOGETHER_API_KEY", "together", "together"),
    "baseten": Provider("BASETEN_API_KEY", "baseten", "baseten"),
    "fireworks": Provider("FIREWORKS_API_KEY", "fireworks", "fireworks"),
}
#: The extra that installs a module a recipe may import, by the module's top-level name.
EXTRAS = {
    "gepa": "gepa",
    "wandb": "wandb",
    "together": "together",
    "together_sandbox": "together",
    "baseten": "baseten",
    "fireworks": "fireworks",
}
#: The variables a Modal login is in, when its CLI holds none.
MODAL_KEYS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
#: A part of a value that its writer left to be filled in, such as `<the grpo run>`.
PLACEHOLDER = re.compile(r"<[^<>]*>")
#: How long Docker's daemon has to answer before the tunnel is taken to have no way to open.
DOCKER_SECONDS = 15.0


def install(extra: str) -> str:
    """Return how to install shipyard-rl's `extra`."""
    return f'uv pip install "shipyard-rl[{extra}]", or uv tool install "shipyard-rl[{extra}]"'


def unmet(config: Config) -> list[str]:
    """Return what the run needs here and lacks, a line each: a model's SDK, key or checkpoint,
    the sandbox's login, or a way to open the tunnel. A provider shipyard does not open, such
    as a reflector's, is its harness's to reach, and is not read."""
    found: list[str] = []
    for role, table in config.models.items():
        found += _model(role, table)
        found += _checkpoint(role, table)
    found += _sandbox(config.rollout.sandbox)
    found += _tunnel(config)
    return found


def _model(role: str, table: ModelTable) -> list[str]:
    provider = PROVIDERS.get(table.provider)
    if provider is None:
        return []
    at = f'[models.{role}] provider = "{table.provider}"'
    found: list[str] = []
    if provider.sdk is not None and importlib.util.find_spec(provider.sdk) is None:
        found.append(f"{at} needs the `{provider.extra}` extra: {install(provider.extra or '')}")
    if table.provider == "tinker":
        found += _tinker(at, table)
    elif not os.environ.get(provider.key):
        found.append(f"{at}: {provider.key} is not set: put it in .env, or export it")
    return found


def _tinker(at: str, table: ModelTable) -> list[str]:
    """A Tinker model's key: the one its `api_key_env` names, else the SDK's own, from
    TINKER_API_KEY, TINKER_CREDENTIAL_CMD or `tinker auth login`."""
    if table.api_key_env:
        if os.environ.get(table.api_key_env):
            return []
        return [f"{at}: {table.api_key_env}, its api_key_env, is not set"]
    try:
        from tinker import TinkerError
        from tinker.lib._auth_token_provider import resolve_auth_provider
    except ImportError:  # an SDK that finds its key elsewhere says so as the run opens
        return []
    try:
        resolve_auth_provider(None, enforce_cmd=False)  # runs nothing, and reads one file
    except TinkerError as refused:
        if os.environ.get("TINKER_API_KEY"):  # a key the SDK refuses, such as one with no tml-
            return [f"{at}: {refused}"]
        return [f"{at}: TINKER_API_KEY is not set: put it in .env, or run `tinker auth login`"]
    return []


def _checkpoint(role: str, table: ModelTable) -> list[str]:
    """A `from_checkpoint` that still holds a placeholder, as a config written to be filled in
    does, such as one of the paper's rows."""
    given = table.from_checkpoint or ""
    held = PLACEHOLDER.search(given)
    if held is None:
        return []
    return [
        f'[models.{role}] from_checkpoint = "{given}": {held.group()} is a placeholder: name a '
        "checkpoint, as the training run's checkpoints.jsonl lists them"
    ]


def _sandbox(sandbox: str) -> list[str]:
    at = f'[rollout] sandbox = "{sandbox}"'
    if sandbox == "modal":
        if all(os.environ.get(one) for one in MODAL_KEYS):
            return []
        held = Path(os.environ.get("MODAL_CONFIG_PATH") or Path.home() / ".modal.toml")
        if held.expanduser().is_file():
            return []
        return [
            f"{at}: no Modal login here: run `uvx modal setup`, or set "
            f"{' and '.join(MODAL_KEYS)} in .env"
        ]
    if sandbox == "together":
        found = []
        if importlib.util.find_spec("together_sandbox") is None:
            found.append(f"{at} needs the `together` extra: {install('together')}")
        if not os.environ.get("TOGETHER_API_KEY"):
            found.append(f"{at}: TOGETHER_API_KEY is not set: put it in .env, or export it")
        return found
    return []


def _tunnel(config: Config) -> list[str]:
    """A way to open the tunnel that carries the calls of a sandbox elsewhere, such as Modal's,
    to the proxy the run starts here: cloudflared, else Docker running cloudflared's image."""
    from harness_proxy import tunnel
    from shipyard.models.endpoints import placement

    served = any(table.provider in PROVIDERS for table in config.models.values())
    if not served or placement(config) != "tunnel":
        return []
    at = f'[rollout] sandbox = "{config.rollout.sandbox}"'
    found = tunnel.found()
    if found is None:
        return [
            f"{at}: neither cloudflared nor docker is installed here, so no tunnel can carry the "
            "sandbox's calls to the proxy: install cloudflared, or set [proxy] endpoint_url to a "
            "proxy the sandbox reaches"
        ]
    binary, _ = found
    if Path(binary).name.startswith("docker") and not _answers(binary):
        return [
            f"{at}: cloudflared is not installed and Docker is not running, so no tunnel can "
            "carry the sandbox's calls to the proxy: start Docker, or install cloudflared"
        ]
    return []


def _answers(docker: str) -> bool:
    """Whether Docker's daemon answers, which the tunnel's container needs."""
    try:
        done = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            timeout=DOCKER_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def missing_module(path: Path, error: ModuleNotFoundError) -> str | None:
    """Say what a trainer file that imports a module not installed here needs, naming the extra
    that installs it when one does; None for a module of the recipe's own folder."""
    name = (error.name or "").split(".")[0]
    if not name or name.startswith("shipyard_recipe_"):
        return None
    extra = EXTRAS.get(name)
    how = install(extra) if extra else "its recipe's README.md says what it needs"
    return f"{path} imports {name}, which is not installed here: {how}"
