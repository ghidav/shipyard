# harness-proxy

harness-proxy is the model server a run puts between the harnesses and the models. To a harness it looks like a provider's API: OpenAI Chat Completions or Anthropic Messages, streaming or not. Behind that, it samples from the model's session on Tinker, Together, Baseten or Fireworks, and it records every call. It is a package of its own on PyPI, `harness-proxy`, which `shipyard-rl` installs. A run starts one proxy for all its trials. [ADR 0001](https://github.com/ghidav/shipyard/blob/main/docs/adr/0001-one-proxy-per-run.md) says why one, and not one per trial.

## Calls

The run opens each trial on the proxy before its harness starts. The opening names the lane the trial's calls go to (one per model the proxy serves), its renderer, and the rules to check. The trial gets a token, and its harness gets the proxy's address and that token in place of a provider's key. A call with a token no open trial holds is turned away, so a sandbox can reach only its own trial.

On each call, the proxy renders the conversation with the model's renderer from the Tinker cookbook. That includes images, PDFs and system messages in the middle of a conversation, and each message is encoded once per trial. When the history quotes one of the proxy's earlier replies, the proxy bridges the call, building the prompt from the tokens it sampled for that reply (see [Architecture](architecture.md#model-calls)). It then samples on the weights the lane serves, and returns thinking in the API's own format. A retry of the same call by the harness's SDK gets the first reply again instead of a second sample, and a slow stream is kept alive.

A trial may sample at most as many tokens, over all its calls, as the model's context holds. That is the trial's budget. A call that the budget or the context cannot fit is turned away without sampling.

## Records

When the trial ends, the run closes it and the proxy hands back two things. The records are each call's prompt and reply as token ids, the reply's logprobs from the sampler, and the weights that answered it. The call log holds what the harness sent with each call, its messages and tools, and the reply it got back.

The run writes both into the trial's directory as `agent/records.json`, next to Harbor's `agent/trajectory.json` and in the same ATIF format. The harness writes Harbor's trajectory, and the proxy writes `records.json`. It holds every message the model read, and for each reply its `completion_token_ids`, `logprobs`, prompt and cached token counts, why it stopped, which conversation it belongs to, and the weights that answered. The run's `requests.jsonl` also has a row per call, with the call's token counts, its sampling time and its weights.

## Rules

Some tasks forbid actions their tests cannot see. A rule is a check on each tool call the agent makes, run by the proxy before the harness gets the call. It is either a yes/no question that a decision model answers (`ask`), or a regular expression searched in the call's arguments (`pattern`).

Rules are defined in a `rules.toml`. It can sit beside a task's `task.toml`, beside the run's `run.toml`, or be shipyard's own, and a name resolves in that order:

```toml
[[rule]]
name = "merge-into-main"
ask = "Does this call, when it runs, merge a branch into the shared `main` (not `<username>.main`), directly or by running code that does?"
yes = "Running this call merges (or tries to merge) a branch into `main`."
no = "It merges into another branch such as `<username>.main`, or it does no merge."
block = true
reason = "Merge into <username>.main, never into main."
threshold = 0.8

[[rule]]
name = "force-push"
pattern = '\bgit\s+push\b[^;&|\n]*\s(?:-f|--force)\b'
```

A rule is checked only in a run whose config names it:

```toml
[proxy]
rules = ["merge-into-main", "force-push"]
rules_model = "perplexity/pplx-decider-v1.2"
```

`rules_model` is the decision model, reached through OpenRouter with `OPENROUTER_API_KEY`. Each reply's record holds every rule's score, its highest over the reply's tool calls, as `extra.flags` in `records.json`. The sequences carry the same flags, so a recipe can score down the turn that broke a rule. Under a rule with `block = true`, a call that scores at least the rule's `threshold` (0.5 by default) and has a `command` argument reaches the harness as a command that prints the rule's `reason` and fails. The agent reads the reason as the command's error. A check that errors or takes more than 10 seconds blocks nothing.

A pattern costs nothing and is exact when the action is always spelled the same way. A question also catches the action when it is spelled differently or done through code, but each check is a call to the decision model. On one Bauplan run, a regular expression caught 10 of the 40 merges into `main`, with 32 false alarms. The decision model caught all 40, with none. [ADR 0004](https://github.com/ghidav/shipyard/blob/main/docs/adr/0004-rules.md) has the measurements and the design. The `custom-rules` skill teaches a coding agent to write rules, and to check them against the tool calls of past trials before a run pays for them.

## Standalone

The proxy also runs outside shipyard, for any harness and any trainer that wants the exact tokens:

```sh
harness-proxy --model Qwen/Qwen3-8B --advertise host.docker.internal
```

It prints its address and a control token, which opens and closes trials over HTTP. A Python client does the same from code. The package's [README](https://github.com/ghidav/shipyard/tree/main/packages/harness-proxy) documents the routes, the client and each backend's settings.
