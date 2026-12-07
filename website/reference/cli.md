# CLI

`shipyard-rl` installs one command, `shipyard`, with three subcommands. The help below is generated from the installed CLI each time the site is built.

```python exec="on" session="cli" result="text"
from typer.testing import CliRunner

from shipyard.cli import app


def show(*args: str) -> None:
    print(CliRunner().invoke(app, [*args, "--help"], prog_name="shipyard", terminal_width=80).output)


show()
```

## shipyard init

```python exec="on" session="cli" result="text"
show("init")
```

## shipyard run

```python exec="on" session="cli" result="text"
show("run")
```

A `--table.key VALUE` is read as TOML, so a list is written as one, such as `--proxy.rules '["force-push"]'`. A bare word that is not TOML is taken as a string.

## shipyard resume

```python exec="on" session="cli" result="text"
show("resume")
```

## Environment

| Variable | What it does |
| --- | --- |
| `SHIPYARD_RUNS` | where runs live, if `--root` is not given; unset, `./runs` |
| `SHIPYARD_QUIET` | `1` turns the progress bars off; they are off anyway when the output is not a terminal |

The keys the models and sandboxes need are listed in `.env.example`, which `shipyard init` writes. A variable already set in the shell wins over `.env`.
