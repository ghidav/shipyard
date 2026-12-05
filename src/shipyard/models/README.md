# models

The models' backends: each model on Tinker, Together, Baseten or Fireworks in a session, which trains it when the recipe does and serves it as it is otherwise; providers' models; and the run's proxy, which serves each model on Tinker, Together, Baseten or Fireworks to its harnesses in a lane of its own, with its own renderers and sampling.

A `[models.<role>]` table names a base model as its provider serves it, and one adapter on it. Tables that name the same provider and base model are the same served model, in one run and across the runs that start together. Fireworks knows a model by an id of its own, which the run finds in Fireworks's catalog by the name. Tinker serves every model always. On Together it is a model resource, GPUs billed by the minute: the run starts it as its first session opens, with the sampler replicas its models ask for between them, and stops it as its last closes. The models nobody trains share one session on it, and more adapters than a resource holds are spread over as many resources as they need.

```mermaid
flowchart LR
    draw["draw()"] -->|tasks| rollout["rollout(tasks, model, harness, ...)"]
    rollout -->|groups| score["the recipe's scoring"]
    score -->|advantages| update["update(model, groups)"]
    update -->|trains| session["the model's session"]
    session -.->|new weights| proxy["harness-proxy: a lane per model"]
    proxy -->|records| rollout
    provider["a provider's API"] -.->|a model on a provider| rollout
    session -->|logprobs| score
```

| File | Holds |
| --- | --- |
| `backends.py` | `Session`, `API`: the backends a `Model` binds to; `connect`, which binds them, and `Connected`, which opens them with the run (the models the recipe does not train, then the ones it trains, then the proxy, then each lane's first sample, saying every 30 s what it still waits for) and closes them, the proxy first; `share`, which places the models of runs that start together before any opens |
| `clients/` | a model's client by its provider, from `CLIENTS` (`client_for`): `TinkerClient`, `TogetherClient`, `BasetenClient`, which is Tinker's on Baseten's Loops (`baseten.py` wraps Loops's clients to answer as Tinker's, on shared capacity alone, and deactivates the run when the session closes), and `FireworksClient`, which is Tinker's on Fireworks's serverless training (`fireworks.py` opens the run by Fireworks's id of the model, found in its catalog by the name, names each save as a `fireworks://` path that says whether it is a training state or sampler weights, and deletes the session when it closes). Each trains the model, from its seed, with one of Tinker's losses or with one of the recipe's own through its provider's custom pass (`forward_backward_custom`; Together's custom forward-backward, the gradient taken here), or scores it as it is served, and names who bills its tokens and its backend's kind. `together.py` also holds `plan`, which places clients on the model resources they share (`Resource`, and `Seat`, the untrained models' one session) |
| `endpoints.py` | `ProxyEndpoint`, the run's proxy, with a lane per model on Tinker, Together, Baseten or Fireworks; `LaneEndpoint`, which has its lane take its first sample, opens each trial of one on the proxy at the weights it serves and closes it for its records, writing them with the proxy's call log as `records.json`, and its sampling; `ProviderEndpoint`, a provider's model |
