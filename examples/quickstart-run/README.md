# A Quickstart run

This folder holds the files that one run of the [Quickstart](https://ghidav.github.io/shipyard/quickstart/) wrote, so that they can be read without a Tinker key. The run is `grpo__99meW8H`: one step of [`recipes/grpo`](../../recipes/grpo/) on Qwen/Qwen3.5-9B on Tinker, made on 5 December 2026 by `shipyard run recipes/grpo --recipe.steps 1`. Its step drew 8 tasks of `reasoning-gym-easy` and ran 8 trials of each through `pi` in Modal's sandboxes.

[`runs/grpo__99meW8H/`](runs/grpo__99meW8H/) is the run's directory, and the Quickstart's [Outputs](https://ghidav.github.io/shipyard/quickstart/#outputs) section says what each of its files holds. [`jobs/grpo__99meW8H-0000/`](jobs/grpo__99meW8H-0000/) is the Harbor job of its step, with a directory for each of the 64 trials. In a trial's directory, Harbor wrote `result.json`, `verifier/reward.txt` and `agent/trajectory.json`, and harness-proxy wrote `agent/records.json`: every message the model read, and each reply's token ids, logprobs and the weights that answered it.

The files are as the run wrote them, with four changes:

- The working directory is shown as `~/quickstart`, as on the Quickstart page.
- The proxy's key for each trial is shown as `****` in the trial's `config.json`, `lock.json` and `result.json`, where Harbor had already masked all but seven of its characters.
- The machine's local network addresses in `proxy.log` are masked.
- Pi's own logs, `agent/pi.txt` and `agent/pi/sessions/`, are left out. `agent/trajectory.json` holds the same conversation.

The tunnel the proxy served through no longer answers, and the checkpoints that `checkpoints.jsonl` names are kept on the Tinker account that trained them.
