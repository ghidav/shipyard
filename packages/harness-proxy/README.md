# harness-proxy

A model server that stands in for a provider to agent harnesses: OpenAI Chat Completions and Anthropic Messages, streaming or not, sampled from Tinker, from Baseten Loops, from Fireworks's serverless training, or from a Together post-training session. The run opens each trial on it, and closing the trial hands back every call the trial made as token ids and sampler logprobs, so a trainer can train on exactly what was sampled, and as its call log, the messages and tools each call sent and the reply it got, so a reader can see what the model read. A trial opened with rules has each tool call checked before the harness gets it, flagged on its record, or blocked.

```mermaid
flowchart LR
    run["the run, through client"] -->|"open: lane, renderer, weights or follow, rules"| trial["trial: budget, records, call log, bridge index"]
    run -->|"serve: a lane's new weights"| trial
    harness["harness"] -->|"OpenAI or Anthropic call, with the trial's token"| dialect["dialects"]
    dialect --> rendering["rendering: complete the call"]
    rendering -->|render| bridge["bridge"]
    rendering -->|sample| trial
    trial --> backend["backends: tinker, together, baseten, fireworks"]
    run -->|"close: its records and call log"| trial
```

On each call it renders with the model's cookbook renderer, images, PDFs and mid-conversation system messages included, encoding each message once per trial; builds the prompt from its own tokens when the history quotes one of its replies; answers an SDK retry with the first reply; returns thinking in the API's own format; and keeps slow streams alive.

## Run it

```bash
harness-proxy --model Qwen/Qwen3-8B --advertise host.docker.internal
```

It serves the model in one lane, named `agent` unless `--lane` names another, prints `serving <lanes> at http://<host>:<port>` and serves until SIGTERM. Its control token, which opens and closes trials, comes from `HARNESS_PROXY_CONTROL_TOKEN`, or is generated and printed.

| Route | Token | What |
|---|---|---|
| `POST /trials` | control | `{"trial": "<name>", "lane": ..., "renderer": ..., "weights": "tinker://..." \| null, "follow": false, "rules": [...]}` opens a trial and answers `{"token": ...}`; each but `trial` may be left out: the only lane, its first renderer, its base model, no rules. With `"follow": true`, each call takes the weights the lane published last as it starts, instead of `weights`. The same opening asked again answers the same token |
| `POST /lanes/<lane>/serve` | control | `{"weights": "tinker://..." \| null, "version": ...}` publishes the lane's new weights: each call of a trial that follows the lane takes them from then on. `version`, for a backend that serves only the weights published last, is the one it gave them |
| `POST /lanes/<lane>/sample` | control | has the lane take its first sample, one token on the weights it serves, and answers `{"lane", "weights", "seconds"}`: what the run asks before its first trial opens, so a sampler that cannot answer stops the run. 502 for a sampler that failed, its error in the body as `{"error": ...}`. A proxy older than the route answers 404, and the run goes on without one |
| `POST /v1/chat/completions`, `/v1/messages` | the trial's | the model of the trial's lane, at its weights or the ones the lane published last, rendered with its renderer, recorded under the weights that answered it |
| `POST /trials/<trial>/close` | control | closes the trial and answers its records, each prompt as a delta of the record it extends, and its call log; a close asked again within 30 minutes answers the same |
| `GET /healthz` | none | each lane: its `model`, the per-trial `budget`, and its `renderers` |

A call whose token no open trial holds is turned away with a 401, as is a call of a trial that closed. A trial opened on weights keeps them until it closes, so trials on several versions of a lane's model run side by side. A trial that follows its lane takes the weights published last at each call, and a call in flight keeps the ones it started with.

By hand, with the control token it printed:

```bash
token=$(curl -s -H "Authorization: Bearer $HARNESS_PROXY_CONTROL_TOKEN" \
  -d '{"trial": "t-0"}' http://localhost:8000/trials | jq -r .token)
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=$token my-harness
curl -s -X POST -H "Authorization: Bearer $HARNESS_PROXY_CONTROL_TOKEN" \
  http://localhost:8000/trials/t-0/close
```

## From Python

```python
from harness_proxy.client import Proxy

settings = {"lanes": [{"name": "agent", "model": "Qwen/Qwen3-8B"}]}
proxy = await Proxy.local(settings, host="host.docker.internal")  # or .tunnelled, or .remote
lanes = await proxy.ready()  # each lane's Served, as /healthz reports it
await proxy.serve("agent", "tinker://.../sampler_weights/000010")
await proxy.first_sample("agent")  # one token on those weights, however long the sampler loads
# or weights="tinker://...", and rules=[harness_proxy.rules.Rule(...)] to check its tool calls
token = await proxy.open("trial-0", lane="agent", follow=True)
# the harness dials proxy.address (proxy.local_address from this machine) with `token`
await proxy.serve("agent", "tinker://.../sampler_weights/000011")  # its next call takes them
records = await proxy.close("trial-0")  # harness_proxy.wire.Record, in request order
# or: closed = await proxy.close_with_log("trial-0"), its .records and its .call_log
proxy.stop()
```

- **Lanes:** a proxy serves one or more models, each in a lane of its own, which a trial is opened on. A run lists them in `--settings` as one document, `{"lanes": [...]}`, each lane whole: a `name`, a `model`, and any of its own `renderer`, `temperature`, `top_p`, `top_k`, `max_tokens`, `max_context`, `fill_context`, `metadata`, `backend`, `session`, `base_url` and `api_key_env`. The proxy fills nothing in. A lane needs its model's context length, for the budget and the context fit: its backend reports it, and a lane whose backend cannot must give its own `max_context`, or the proxy refuses to start. `--model` and `--renderer` are shorthand for a document of one lane.
- **Trials:** each samples the weights it was opened on, or, following its lane, the weights the lane published last as each call starts, through a client its lane holds while a trial or a call uses them; each record names the weights that answered it. A trial keeps its own records, call log, budget and bridge index until it closes. The run opens and closes trials with the control token; a sandbox holds only its own trial's token.
- **Call log:** an entry per call, numbered as its record, turned away and failed calls included: the messages it sent past the earlier call that sent the most of the same ones (`after`, `kept`), with its system prompt first, the tools it offered when they changed, the reply the harness got and why the model stopped, and its `conversation`. A call that sends an earlier call's messages and then a reply is in that call's conversation; a sub-agent, a compacted history or a side call starts one. An image is written as `{"type": "image"}`, its pixels left to the records.
- **Rules:** a trial opened with `rules` (`harness_proxy.rules.Rule`, by `name`) has every tool call of each reply checked before the harness gets it. A rule asks a yes/no question (`ask`, with what counts as `yes` and as `no`), which the proxy's `rules_model` in `--settings` answers through OpenRouter's Decisions API with `OPENROUTER_API_KEY`, all of a call's questions in one request; or it searches a regex (`pattern`) in every argument, scoring 1 or 0. A record's `flags` holds each rule's highest p over the reply's calls. Under a rule with `block = true`, a call scoring at least its `threshold` (0.5 unless an `ask` rule sets its own, strictly between 0 and 1) that has a string `command` reaches the harness as a command that prints the rule's `reason` and fails, and the record's `blocked` names the rule; a call without `command` is only flagged. A check that fails or takes over 10 s gives None and blocks nothing. A proxy with no `rules_model` refuses a trial with a rule that asks, and a proxy before 0.2.0 refuses any opening with rules.
- **Renderers:** a lane's `renderer`, a list, builds each, such as two reasoning efforts; a trial opened with one is rendered with it.
- **Tunnels:** `Proxy.tunnelled` puts a Cloudflare quick tunnel in front, for sandboxes with no route back (Modal, Daytona). A proxy the run starts stops once the run is gone, leaving no process, port, session or tunnel.
- **Together:** a lane's `backend = "together"` samples the generator of the run's session (`session`): the weights published last, whatever a trial names, each record naming them by the version that wrote it, text only, stopping on strings or at the end of sequence. It needs `harness-proxy[together]` and `TOGETHER_API_KEY`.
- **Baseten:** a lane's `backend = "baseten"` samples Loops checkpoints, `bt://` paths, each through a sampler of the proxy's own session, on Baseten's shared capacity alone (`BASETEN_LOOPS_SCOPE` is set to `serverless`, and another value is refused); the proxy deactivates its samplers when it stops. Loops's SDK reports no cached prompt tokens, so a record counts none. It needs `harness-proxy[baseten]` and `BASETEN_API_KEY`.
- **Fireworks:** a lane's `backend = "fireworks"` samples the checkpoints of Fireworks's serverless training, `fireworks://` paths, on its shared trainer pool, billed by the token. The lane names its model as on any backend, by its name on Hugging Face: the proxy finds Fireworks's own id of it, and its context, the shorter of what Fireworks samples and trains it at, in Fireworks's catalog, and refuses a model the pool does not train. Each sampler is made through a session of its own, deleted at once, so the proxy holds none. It samples text tokens only, and sends a token-id stop as its text. A record counts the prompt tokens Fireworks's cache held. It needs `harness-proxy[fireworks]` and `FIREWORKS_API_KEY`.

## Develop

```bash
cd packages/harness-proxy && pytest
```

The tests run on fake samplers and renderers (`tests/proxies.py`); one that needs a real tokenizer skips when it is not cached.
