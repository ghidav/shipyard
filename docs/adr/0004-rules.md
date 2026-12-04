# Rules are defined in rules.toml files, picked in run.toml, and checked by the proxy

Some tasks forbid actions their tests cannot see. A Bauplan agent must merge into its user's `<username>.main`, never the shared `main`, and nothing in the grade says when it did. A rule is a check on each tool call of a trial: a yes/no question a decision model answers (`ask`), or a regex (`pattern`). The proxy runs the trial's rules on every reply's tool calls before the harness gets them. It records each rule's p on the call's record as `flags`. Under a rule that sets `block = true`, a call scoring at least the rule's `threshold` (0.5 unless an `ask` rule sets its own) that has a string `command` goes to the harness as a command that prints the rule's `reason` and fails. Decided 2 Dec 2026.

Rules are defined in `[[rule]]` tables in a `rules.toml`, in one of three places:

- a task's, beside its `task.toml`;
- the run's, beside `run.toml`;
- shipyard's own, in `src/shipyard/rules.toml`.

`run.toml` picks rules by name in `[proxy] rules`. For each trial, a name resolves to the task's definition, else the run's, else shipyard's. Every proxy setting moved into the new `[proxy]` table: `rules`, `rules_model`, and the `endpoint_url`, `host`, `bind` and `bind_port` that were in `[rollout]`.

## Considered Options

- **Rules in `[rollout]`.** Rejected: whether an action is forbidden is a fact about the task, and a run over a mixed dataset would need a rule per task family in one table.
- **Rules only in the task.** Rejected: a user could not add a rule to a downloaded dataset without editing its tasks, and every run of a task would check its rules whether the run wanted them or not.
- **Every rule defined anywhere applies.** Rejected: a run should be able to evaluate the same tasks with and without a rule, and rules that ask a decision model cost money and add latency to each call.
- **A pattern alone, no decision model.** Measured on the Bauplan run `rm58p5U`:
  - A regex caught 10 of the 40 merges into `main`, with 32 false alarms.
  - Decider V1.2 caught 38 with no false alarm when it read the last 12K characters of calls. It caught all 40 once the calls that wrote a script this call runs were pinned into what it reads.
  - Both kinds stay. A pattern costs nothing and is exact where the action is literal.
- **Checks in the background, flag-only.** Not taken: a call that blocks must be decided before the harness gets it. One path for both is simpler, and a check costs about 0.6 s a call.
- **Refuse a task with rules when a provider serves its model.** Not taken: the proxy never sees those calls. The run warns once at start, so provider evaluations of the same tasks still run.
- **Rewrite any blocked call, not just one with `command`.** Not taken: the proxy cannot know what a harness's other tools do. A call without `command` is flagged and logged as unblockable.

## Consequences

- **Defining a rule turns nothing on.** Only `[proxy] rules` does, and that holds for a task's own rules too. A name defined in only some tasks checks only those tasks' trials.
- **The run stops before anything opens when a rule cannot be checked.** That covers:
  - a picked name no file defines;
  - a `rules.toml` that does not read as rules;
  - a rule that asks while `rules_model` is unset.
- **Rules travel in each trial's `Opening`, and the proxy reads no file.**
  - An opening without rules sends what it sent before, so an older proxy still opens it.
  - An older proxy refuses an opening with rules.
- **The decision model is reached through OpenRouter's Decisions API** with `OPENROUTER_API_KEY`, read where the proxy runs.
  - A check that fails or takes longer than 10 s gives None and blocks nothing: the proxy fails open.
  - A proxy started elsewhere (`endpoint_url`) needs its own `rules_model` in `--settings`.
- **What the decision model reads:**
  - the conversation's first user message, cut to 1,500 characters;
  - the latest earlier tool calls up to 12K characters, each cut to 3K;
  - up to 3 dropped earlier calls that name a script this call names;
  - the call itself, cut to 8K.
- **What is recorded:** `Record.flags` holds each rule's highest p over a reply's calls. A reply with no tool calls is not checked and has empty flags. `Record.blocked` names the rule that blocked a call.
  - `Chain.flags` and `Sequence.flags` carry the flags one entry per span, so a recipe can score the turn that broke a rule.
  - No recipe scores them yet.
- **A blocked reply is not the reply the model sampled.** The proxy does not index it for the bridge, so the chain ends at that turn, and the record keeps the tokens as sampled.
- **Moving the four keys breaks configs that set them under `[rollout]`.** `MOVED` says where each went. It goes in the release notes, with harness-proxy released before shipyard-rl.
- **`src/shipyard/rules.toml` ships empty.** A built-in rule lands there only after a labelled check like the merge one.
