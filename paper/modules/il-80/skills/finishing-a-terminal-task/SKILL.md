---
name: finishing-a-terminal-task
description: How to go from a task statement to a checked result in a terminal. Use it for any task that asks for files, programs or system state to be produced on this machine.
---

1. Read the task for what must exist at the end: the paths, formats and values it names. Note exact output formats (separators, spacing, precision) and rules about which inputs count. List every instruction as a checklist item, including the ones about method: a script that must exist, a named tool, library or technique that must be used, a step that must be done "once decrypted" or "in the pipeline". Tests check that these artifacts exist, not only that the final answer is right.
2. Look at what is already on the machine before changing anything. Any sample data, reference program or example output it gives you is your test: your result must reproduce it exactly.
3. Get a plain working version of each deliverable onto its exact path early, then improve it. Keep investigations and slow commands bounded; an unfinished task with the file missing scores nothing.
4. Check it against the task's own words, item by item. Where the wording is ambiguous, pick the reading the provided data and examples support, and test it there. Recompute any derived number from the data rather than from your memory of the formula, and distrust a result that looks degenerate (a ratio that cancels to a given constant, a count equal to the input size, a round value).
5. The grader runs your result on inputs you have not seen, often in a fresh process and with different data and keys, passwords, paths or sizes than yours. Never bake in values you found in the sample. Test a few inputs you make up (odd, empty, boundary), including a full round trip (encrypt then decrypt, build then run, load then query) done the way the grader would.
6. When something is broken, find the root cause and fix it there; after a fix, rerun the whole flow, since a second defect often sits behind the first.
7. Finish: files at their exact paths, scripts executable and readable by others, programs built and runnable, requested services or state actually in place, reruns not duplicating or leaving stale output. Check the real output, not your summary of it.
