# Providers

A model's provider is who serves it and bills its tokens. Shipyard can train a model on four of them: Tinker, Together, Baseten and Fireworks. A model on any other provider, such as Anthropic, can be rolled out but not trained.

The provider is a key of the model's table. To move the `grpo` recipe's agent to Fireworks, install the extra, put `FIREWORKS_API_KEY` in `.env`, and change the table:

```sh
uv tool install "shipyard-rl[fireworks]"
```

```toml
[models.agent]
model = "Qwen/Qwen3.6-35B-A3B"
provider = "fireworks"
learning_rate = 2e-5
```

The rest of the table stays as it was, and the recipe's trainer does not change. `update`, the losses and the checkpoints work the same on every provider, and so does the proxy, which serves the model to the harnesses from whichever provider trains it. `shipyard run --dry` says whether the extra and the key are there before anything starts.

| `provider` | Extra | Key in `.env` | Billed |
| --- | --- | --- | --- |
| `"tinker"`, the default | none | `TINKER_API_KEY` | by the token |
| `"together"` | `together` | `TOGETHER_API_KEY` | GPUs by the minute, while the run holds them |
| `"baseten"` | `baseten` | `BASETEN_API_KEY` | by the token, on shared capacity |
| `"fireworks"` | `fireworks` | `FIREWORKS_API_KEY` | by the token, on a shared trainer pool |

## Tinker

[Tinker](https://thinkingmachines.ai/tinker/) is the default, and it serves every model it has at any time, so a run starts with nothing to provision. A checkpoint's training state and sampler weights are `tinker://` paths.

A server that speaks Tinker's API, such as a SkyRL server or a Modal Spindle deployment, can stand in for it. `base_url` in the model's table names the server, and `api_key_env` names the variable that holds its key. `TINKER_API_KEY` is only ever sent to Tinker itself. `TINKER_BASE_URL` in `.env` sets the server for every model whose table names none.

## Together

On [Together](https://www.together.ai), a model runs on a model resource: GPUs that the run starts when the first session on them opens and stops when the last one closes, billed by the minute in between. `sampler_replicas` in the model's table sets how many copies of the model's sampler answer its calls. More replicas answer a crowded rollout faster, and bill more. The models that nobody trains share one session. Together serves only the weights published last, so after an update, the new weights are served once it finishes.

Together also runs sandboxes, with `[rollout] sandbox = "together"`, using the same extra and key.

## Baseten

On [Baseten](https://www.baseten.co), a model trains and samples on Loops, on Baseten's shared capacity, so nothing bills while the run is idle. Its checkpoints are `bt://` paths. Loops reports no cached prompt tokens, so a run on Baseten counts none.

## Fireworks

On [Fireworks](https://fireworks.ai), a model trains on its serverless training, on a shared trainer pool billed by the token. The model's table names it by its Hugging Face name, as on any provider, and the run finds Fireworks's own id for it in Fireworks's catalog. A model the pool does not train is refused when the run opens. Its checkpoints are `fireworks://` paths, and the run deletes its session when it closes.

## Models you only call

`provider = "anthropic"`, or another provider's name, gives the model to the harness as that provider's own API, with the harness's own credentials, such as `ANTHROPIC_API_KEY`. The run rolls it out and grades its trials, but cannot train it or score its tokens, and the proxy does not see its calls, so its trials keep no records and [rules](harness-proxy.md#rules) do not apply to them. It is what [`gepa`](recipes.md#choosing-one) uses to tune the prompt and skills of a model such as Claude, through `claude-code`.

## Sandboxes

The sandbox is not tied to the provider. `[rollout] sandbox` names where trials run: `docker` on the machine the run started on, or a provider's, such as `modal` (the recipes' default), `together` or `daytona`. Harbor reads each provider's keys, listed in `.env.example`.

A sandbox on another machine reaches the proxy through a Cloudflare quick tunnel that the run opens, so the run's machine needs `cloudflared` or a running Docker. `[rollout] concurrency` sets how many trials sample at once, and `[rollout] sandboxes` how many are alive at once. With more sandboxes than `concurrency`, the extra trials get ready and run their tests while the others sample.
