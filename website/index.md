# Shipyard

Shipyard post-trains AI agents on [Harbor](https://github.com/harbor-framework/harbor) tasks. A recipe is a `run.toml`, naming the model, the harness and the tasks, and a `trainer.py`, which writes one step of the algorithm from three calls: `draw` takes tasks, `rollout` runs the agent on them, and `update` trains on what it sampled. The model trains and samples on Tinker by default, and the trials run in Modal's sandboxes.

The [Quickstart](quickstart.md) takes one run from install to a trained checkpoint. The other pages are still being written. Until they are, the [README](https://github.com/ghidav/shipyard#readme), the [recipes](https://github.com/ghidav/shipyard/tree/main/recipes) and the [design decisions](https://github.com/ghidav/shipyard/tree/main/docs/adr) cover the rest.
