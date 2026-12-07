# Shipyard

Shipyard post-trains AI agents on [Harbor](https://github.com/harbor-framework/harbor) tasks. A recipe is a `run.toml`, naming the model, the harness and the tasks, and a `trainer.py`, which writes one step of the algorithm from three calls: `draw` takes tasks, `rollout` runs the agent on them, and `update` trains on what it sampled. The model trains and samples on Tinker by default, and the trials run in Modal's sandboxes.

The [Quickstart](quickstart.md) takes one run from install to a trained checkpoint. [How it works](how-it-works.md) follows a step through the code, and [Recipes](recipes.md) says which of the six shipped recipes to start from and how to write your own. [Providers](providers.md) covers training on Together, Baseten or Fireworks instead of Tinker, and [harness-proxy](harness-proxy.md) the model server that records what the model sampled and checks its tool calls. The reference pages, for the [CLI](reference/cli.md), the [configuration](reference/configuration.md) and the [API](reference/api.md), are generated from the code.

The design decisions behind it are in the repository's [ADRs](https://github.com/ghidav/shipyard/tree/main/docs/adr).
