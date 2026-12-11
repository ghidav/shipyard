from __future__ import annotations

import asyncio
import logging
import shlex
import shutil
import signal
import sys
import warnings
from collections.abc import Coroutine, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv
from typer.core import TyperCommand

from shipyard.config import Config, ConfigError, config_file, load, runs, shown
from shipyard.model import Missing
from shipyard.models.backends import Connected, share
from shipyard.run.checkpoint import Checkpoint
from shipyard.run.directory import (
    open_runs,
    recipe_of,
    resumed_together,
    running,
    trainer_class,
    trainer_in,
)
from shipyard.run.dry import checked, missing_data
from shipyard.run.needs import unmet

logger = logging.getLogger(__name__)

#: Where `init` copies the recipes, and the env template it writes, in the directory it runs in.
RECIPES = "recipes"
ENV_EXAMPLE = ".env.example"
#: What a first run needs once `init` has run.
NEXT = """
next:
  cp .env.example .env                              # your keys
  uvx modal setup                                   # your Modal login, for the recipes' sandboxes
  uvx harbor@0.24.0 datasets download reasoning-gym-easy -o tasks
  shipyard run recipes/dapo                         # each recipe's README.md says what it needs"""

#: Where `run` keeps the config keys given as `--table.key VALUE`, in Click's context.
OVERRIDES = "shipyard.overrides"
#: What `run --help` says of them.
SETTABLE = (
    "Any key of the config can be set for this run as --table.key VALUE, for example "
    "--data.train swe-bench or --recipe.steps 1. --dry prints every key with the value the run "
    "will use."
)

#: The run the lines logged now are of, when several train in this process: the console names it.
RUN: ContextVar[str | None] = ContextVar("run", default=None)


class Named(logging.Formatter):
    """The console's lines, each led by its run's name when several runs train together."""

    def format(self, record: logging.LogRecord) -> str:
        text, run = super().format(record), RUN.get()
        return f"{run}: {text}" if run else text


#: What the Tinker SDK warns of on every run: calls it means to retire, which are shipyard's to
#: move off, not the user's to read.
RETIRED = r"DEPRECATED: (ServiceClient|TrainingClient|SamplingClient)\."


class Above(logging.StreamHandler):
    """The console: each line goes to stderr as it is when the line is logged, so that while the
    progress bars draw, which take stderr over, it prints above them rather than after them."""

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, _: Any) -> None:
        pass


app = typer.Typer(
    help="Train agents on Harbor tasks with a recipe: a run.toml and a trainer.py.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def versions() -> str:
    """Return the versions of shipyard-rl and the harness-proxy it runs with."""
    found = []
    for name in ("shipyard-rl", "harness-proxy"):
        try:
            found.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            found.append(f"{name} (not installed)")
    return ", ".join(found)


def _version(shown: bool) -> None:
    if shown:
        typer.echo(versions())
        raise typer.Exit()


@app.callback()
def main(
    _: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version,
            is_eager=True,
            help="Print the versions of shipyard-rl and harness-proxy, and exit.",
        ),
    ] = False,
) -> None:
    load_dotenv(Path.cwd() / ".env", override=False)  # the shell wins over the file
    warnings.filterwarnings("ignore", message=RETIRED, category=FutureWarning)
    # Harbor sets its own logger to DEBUG for each trial's log file, and a record reaches the
    # root's handlers whatever the root's level, so the console filters by its own.
    console = Above()
    console.setLevel(logging.INFO)
    console.setFormatter(Named("%(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[console])


@app.command(short_help="Copy the built-in recipes and write .env.example.")
def init() -> None:
    """Copy the built-in recipes into ./recipes and write ./.env.example. Files already there
    are kept."""
    try:
        copied, kept, wrote = initialized(Path.cwd())
    except FileNotFoundError as missing:
        _refuse(missing)
    if copied:
        typer.echo(f"copied recipes/: {', '.join(copied)}")
    if kept:
        typer.echo(f"kept your recipes/: {', '.join(kept)}")
    if wrote:
        typer.echo(f"wrote {ENV_EXAMPLE}")
    typer.echo(NEXT)


class Overridable(TyperCommand):
    """A command that takes config keys as `--table.key VALUE`, before Typer parses the rest."""

    def parse_args(self, ctx: typer.Context, args: list[str]) -> list[str]:
        try:
            ctx.meta[OVERRIDES], rest = overrides_in(args)
        except ValueError as missing:
            ctx.fail(str(missing))
        return super().parse_args(ctx, rest)


@app.command(cls=Overridable, epilog=SETTABLE, short_help="Start a run from a recipe.")
def run(
    ctx: typer.Context,
    config: Annotated[
        Path, typer.Argument(metavar="CONFIG", help="A run.toml, or the directory that holds one.")
    ],
    trainer: Annotated[
        Path | None,
        typer.Argument(
            metavar="TRAINER",
            help="A Python file that defines one Trainer subclass. Defaults to the trainer.py "
            "next to the run.toml.",
        ),
    ] = None,
    root: Annotated[
        Path | None,
        typer.Option(
            metavar="DIR",
            help="The folder for runs. Defaults to $SHIPYARD_RUNS, or ./runs if it is unset.",
        ),
    ] = None,
    dry: Annotated[
        bool,
        typer.Option(
            "--dry",
            help="Print the config with its defaults, run the checks a run makes before it "
            "starts, and exit without starting a run.",
        ),
    ] = False,
) -> None:
    """Start a run from CONFIG, trained by TRAINER. If a model in CONFIG lists several seeds, a
    run starts for each seed, and the runs train together in this process."""
    overrides = ctx.meta.get(OVERRIDES)
    if dry:
        _dry(config, trainer, overrides)
        return
    try:
        lacking = unmet(load(config, trainer_in(recipe_of(config, trainer)).Recipe, overrides))
        if lacking:
            raise ConfigError(lacking)
        opened = open_runs(config, root=root, trainer=trainer, overrides=overrides)
    except (ConfigError, ValueError) as refused:
        _refuse(refused)
    for directory, _ in opened:
        made = trainer_class(directory).__name__
        typer.echo(f"run {directory.name} in {directory.parent}, trained by {made}")
    _train([Going(directory, loaded) for directory, loaded in opened])


@app.command(short_help="Continue a run from a checkpoint, as a new run.")
def resume(
    directory: Annotated[
        Path, typer.Argument(metavar="DIRECTORY", help="The directory of the run to continue.")
    ],
    tag: Annotated[
        str,
        typer.Option(
            "--tag",
            metavar="TAG",
            help="The checkpoint to continue from, such as step-10 or final.",
        ),
    ] = "last",
) -> None:
    """Continue the run in DIRECTORY from checkpoint TAG, the last one by default, as a new run.
    Runs that were started together with it and have steps left continue too, each from its own
    checkpoint."""
    origin = Path(directory)
    try:
        found = resumed_together(origin, tag=tag)
    except (ConfigError, ValueError) as refused:
        _refuse(refused)
    if not found:
        typer.echo(f"run {origin.name} finished at checkpoint {tag}: nothing is left to run")
        return
    for made, _, checkpoint, source in found:
        typer.echo(f"run {made.name} goes on from {source.name} at {checkpoint.tag}")
    _train([Going(made, config, source, checkpoint) for made, config, checkpoint, source in found])


def _dry(path: Path, trainer: Path | None, overrides: Mapping[str, str] | None) -> None:
    """Check the run as it would check itself before it opens anything, and print its config
    with the values it would take: the TOML on stdout, what the check found on stderr. A config
    the check refuses is printed as the file has it."""
    try:
        made = trainer_in(recipe_of(path, trainer))
        loaded = load(path, made.Recipe, overrides)
        # Each run the config starts, with its own seed: the check makes them all.
        started = [load(path, made.Recipe, one) for one in runs(path, made.Recipe, overrides)]
    except (ConfigError, ValueError) as refused:
        _refuse(refused)
    given = " ".join(shlex.join([f"--{name}", text]) for name, text in (overrides or {}).items())
    read = f"{config_file(path)}" + (f" with {given}" if given else "")
    header = f"# {read}, as {made.__name__} reads it\n\n"
    lacking = unmet(loaded)
    if lacking:  # the check would stop at a backend it cannot reach; the data it can still find
        typer.echo(header + shown(loaded), nl=False)
        typer.echo("", err=True)
        stopped = "the run would stop before it opens; no run was made"
        _refuse(ConfigError([*lacking, *missing_data(loaded), stopped]))
    try:
        found = checked(made, *started)
    except (ValueError, KeyError, OSError) as refused:  # KeyError: a model the recipe reads
        typer.echo(header + shown(loaded), nl=False)
        _refuse(refused)
    typer.echo(header + shown(loaded, found.values), nl=False)
    for one in found.starts:
        typer.echo(f"\n{one}", err=True)
    # Nothing opened: each model's backend was only asked its context length.
    for one in found.warnings:
        typer.echo(f"\n{one}", err=True)
    if found.warnings:
        typer.echo("\nthe run would stop as it opens its models; no run was made", err=True)
        raise typer.Exit(1)
    typer.echo(
        "\nchecked: no run was made; the keys and logins it needs are set, not tried", err=True
    )


class Refused(Exception):
    """What refused a run before it opened anything, whose message says why: a config, recipe or
    model the run cannot take, which its checks raise as `ValueError`, or a model it never
    names."""

    def __init__(self, cause: ValueError | Missing) -> None:
        super().__init__(str(cause))
        self.cause = cause


@dataclass(frozen=True)
class Going:
    """A run the command trains: its directory and config, and, when it goes on from another
    run, that run and its checkpoint."""

    directory: Path
    config: Config
    origin: Path | None = None
    checkpoint: Checkpoint | None = None


def _train(going: Sequence[Going]) -> None:
    """Train the runs, side by side when there are several, each from its checkpoint if it
    goes on from one. A run alone that fails raises its error; of several, each that fails is
    said, the others go on, and the command exits 1. Exit 130 if a signal stops them."""
    try:
        errors = _until_stopped(together(going))
    except KeyboardInterrupt as stopped:
        named = ", ".join(one.directory.name for one in going)
        typer.echo(f"run {named} stopped: {str(stopped) or 'SIGINT'}", err=True)
        raise typer.Exit(130) from None
    failed = [(one, error) for one, error in zip(going, errors, strict=True) if error is not None]
    for one, error in failed:
        if isinstance(error, Refused):
            problems = error.cause.problems if isinstance(error.cause, ConfigError) else None
            for line in problems or [_said(error.cause)]:
                typer.echo(f"run {one.directory.name} refused: {line}", err=True)
        elif len(going) == 1:
            raise error
        else:
            logger.error("run %s failed", one.directory.name, exc_info=error)
    if failed:
        raise typer.Exit(1)


async def together(going: Sequence[Going]) -> list[BaseException | None]:
    """Train the runs side by side, and return what failed each, None for one that ended well.
    Every run is checked before any opens, so that the models of them all are placed together:
    the ones on the same base model on Together share its model resources. A run that fails,
    in its check or after, leaves the others going."""
    checked_runs: list[Connected] = []
    waited = len(going)
    everyone = asyncio.Event()

    def arrive(connected: Connected | None) -> None:
        nonlocal waited
        waited -= 1
        if connected is not None:
            checked_runs.append(connected)
        if not waited:
            share(checked_runs)
            everyone.set()

    async def one(run: Going) -> None:
        arrived = False
        if len(going) > 1:
            RUN.set(run.directory.name)  # this run's task alone, and the tasks it starts
        try:
            made = trainer_class(run.directory)
            # The trainer is made inside the process note, so a recipe's `__init__` that
            # fails, such as on a missing [recipe] key, is recorded as the run's error.
            with (
                running(run.directory, trainer=made.__name__),
                made(run.config, run.directory) as trainer,
            ):
                if run.origin is not None and run.checkpoint is not None:
                    trainer.restore(run.origin, run.checkpoint)
                connected = trainer.check()
                arrive(connected)
                arrived = True
                await everyone.wait()
                try:
                    await trainer.run(connected)
                finally:
                    await connected.forgo()
        except (ValueError, Missing) as refused:
            if arrived:
                raise
            raise Refused(refused) from refused
        finally:
            if not arrived:
                arrive(None)

    found = await asyncio.gather(*(one(run) for run in going), return_exceptions=True)
    return [error if isinstance(error, BaseException) else None for error in found]


def initialized(into: Path) -> tuple[list[str], list[str], bool]:
    """Copy the shipped recipes and `.env.example` that `into` lacks: (copied, kept, wrote)."""
    recipes, env = shipped()
    target = into / RECIPES
    target.mkdir(parents=True, exist_ok=True)
    copied, kept = [], []
    for one in sorted(path for path in recipes.iterdir() if path.is_dir()):
        if one.name.startswith((".", "_")):
            continue
        if (target / one.name).exists():
            kept.append(one.name)
            continue
        skipped = shutil.ignore_patterns("__pycache__", "*.pyc", ".*")
        shutil.copytree(one, target / one.name, ignore=skipped)
        copied.append(one.name)
    if (recipes / "README.md").is_file() and not (target / "README.md").exists():
        shutil.copyfile(recipes / "README.md", target / "README.md")
    wrote = not (into / ENV_EXAMPLE).exists()
    if wrote:
        shutil.copyfile(env, into / ENV_EXAMPLE)
    return copied, kept, wrote


def shipped() -> tuple[Path, Path]:
    """Return the recipes and env template `init` copies: the package's, else the checkout's."""
    package = Path(__file__).resolve().parent
    checkout = package.parents[1]
    for recipes, env in (
        (package / RECIPES, package / "env.example"),
        (checkout / RECIPES, checkout / ENV_EXAMPLE),
    ):
        if recipes.is_dir() and env.is_file():
            return recipes, env
    raise FileNotFoundError(
        "this install of shipyard ships no recipes: reinstall it, or clone the repository"
    )


def _until_stopped[T](work: Coroutine[Any, Any, T]) -> T:
    """Run `work`, which SIGTERM and SIGHUP stop as Ctrl-C does, and return what it returns."""
    caught: list[str] = []

    async def main() -> T:
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        previous: dict[int, Any] = {}
        for name in ("SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)
            if number is None or task is None:
                continue
            handler = signal.getsignal(number)
            try:
                loop.add_signal_handler(number, _stop, task, caught, name)
            except (NotImplementedError, RuntimeError, ValueError):
                continue  # not the main thread, or a loop that cannot take signals
            previous[number] = handler
        try:
            return await work
        finally:
            for number, handler in previous.items():
                loop.remove_signal_handler(number)
                signal.signal(number, handler)

    try:
        return asyncio.run(main())
    except asyncio.CancelledError:
        if caught:
            raise KeyboardInterrupt(caught[0]) from None
        raise


def _stop(task: asyncio.Task[Any], caught: list[str], name: str) -> None:
    caught.append(name)
    task.cancel(name)  # each run notes the signal that stopped it


def overrides_in(args: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    """Return the `--table.key VALUE` and `--table.key=VALUE` flags in `args`, and the rest."""
    found: dict[str, str] = {}
    rest: list[str] = []
    tokens = iter(args)
    for one in tokens:
        if one == "--":
            rest += [one, *tokens]
            break
        name, given, value = one.partition("=")
        if not (name.startswith("--") and "." in name):
            rest.append(one)
            continue
        if not given:
            value = next(tokens, "")
            if not value or value.startswith("--"):
                raise ValueError(f"{name} needs a value: {name} VALUE, or {name}=VALUE")
        found[name.removeprefix("--")] = value
    return found, rest


def _said(error: BaseException) -> str:
    """An error as a line: a `KeyError`'s message without the quotes its `str` adds."""
    if isinstance(error, KeyError) and len(error.args) == 1:
        return str(error.args[0])
    return str(error)


def _refuse(refused: Exception) -> None:
    problems = refused.problems if isinstance(refused, ConfigError) else [str(refused)]
    for one in problems:
        typer.echo(one, err=True)
    raise typer.Exit(1)
