# The paper's tasks

The paper's arms train on [`tmax-train.txt`](tmax-train.txt) (199 tasks), and its rows measure on [`tmax-test-64.txt`](tmax-test-64.txt) (64 tasks), a subset of [`tmax-test.txt`](tmax-test.txt) (100 tasks). Each file lists one task of the TMax dataset `tmax-13k-v1.1` per line. [`select.py`](select.py) wrote `tmax-train` and `tmax-test`, on 26 November 2026.

The tasks were chosen in three steps:

1. `select.py sample` drew 792 tasks: 44 for each of TMax's nine domains at each of its complex and intricate levels, from the tasks TMax marks as validated and free of known verifier defects.
2. Qwen/Qwen3.5-35B-A3B ran each of the 792 tasks four times through `pi`. `select.py split` kept the 299 tasks whose four trials were all graded and scored a mean reward of 0.25 to 0.75, and split them at random within each domain into `tmax-train` and the 100 tasks of `tmax-test`.
3. `tmax-test-64` takes each domain's share of 64 tasks from `tmax-test`, rounded by largest remainder, drawn by `random.Random(0).sample` over the sorted names, with the domains in sorted order. It leaves out two tasks of `tmax-test`, `task_000390_2676a3ae-v1.1` and `task_002547_39b70784-v1.1`, whose `task.toml` says their image was rebuilt while `docker_image` still names the original image, which holds files that TMax's audit flagged.

The paper's configs name the tasks as `tmax-train` and `tmax-test-64`, folders under `tasks/` in the directory a run starts in. These commands download TMax and make the two folders from the lists, run from a checkout of this repository:

```sh
uvx harbor@0.24.0 datasets download 'tmax/tmax-13k-v1.1@v1.1' -o tasks
for split in tmax-train tmax-test-64; do
  mkdir -p "tasks/$split"
  while read -r task; do ln -s "../tmax-13k-v1.1/$task" "tasks/$split/$task"; done < "paper/tasks/$split.txt"
done
```
