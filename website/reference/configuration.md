# Configuration

A run's config is its `run.toml`. This page lists its tables with every key, its type and its default, and it is generated from the code each time the site is built. A config is checked against them before anything opens, and a key a table does not know stops the run. `shipyard run <recipe> --dry` prints the whole config as a run would read it, defaults included.

A recipe's own keys go in `[recipe]`, beside the ones every run reads, and the recipe's `README.md` lists them.


## Top level

::: shipyard.config.Config
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [modules, models]

## [models.&lt;role&gt;]

::: shipyard.config.ModelTable
    options:
      show_root_heading: false
      show_root_toc_entry: false
      filters: ["!^_", "!^sampling$"]

## [data]

::: shipyard.config.Data
    options:
      show_root_heading: false
      show_root_toc_entry: false

## [rollout]

::: shipyard.config.Rollout
    options:
      show_root_heading: false
      show_root_toc_entry: false
      filters: ["!^_", "!^alive$"]

## [proxy]

::: shipyard.config.Proxy
    options:
      show_root_heading: false
      show_root_toc_entry: false

## [recipe]

::: shipyard.config.Recipe
    options:
      show_root_heading: false
      show_root_toc_entry: false

## [checkpoints]

::: shipyard.config.Checkpoints
    options:
      show_root_heading: false
      show_root_toc_entry: false

## [logging.wandb]

::: shipyard.config.Wandb
    options:
      show_root_heading: false
      show_root_toc_entry: false
