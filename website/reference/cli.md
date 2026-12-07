# CLI

`shipyard-rl` installs one command, `shipyard`, with three subcommands. The help below is the installed CLI's own, run each time the site is built.

```console exec="on" source="console"
$ shipyard --help
```

## shipyard init

```console exec="on" source="console"
$ shipyard init --help
```

## shipyard run

```console exec="on" source="console"
$ shipyard run --help
```

A `--table.key VALUE` is read as TOML, so a list is written as one, such as `--proxy.rules '["force-push"]'`. A bare word that is not TOML is taken as a string.

## shipyard resume

```console exec="on" source="console"
$ shipyard resume --help
```

## Environment

`SHIPYARD_RUNS` names the folder that holds runs when `--root` is not given. Without it, runs go in `./runs`. `SHIPYARD_QUIET=1` turns off the progress bars, which are also off whenever the output is not a terminal.

The keys the models and sandboxes need are listed in `.env.example`, which `shipyard init` writes. A variable already set in the shell wins over `.env`.
