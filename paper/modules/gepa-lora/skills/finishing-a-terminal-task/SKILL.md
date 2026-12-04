---
name: finishing-a-terminal-task
description: How to go from a task statement to a checked result in a terminal. Use it for any task that asks for files, programs or system state to be produced on this machine.
---

Graders run hidden checks, often on new inputs, after you stop. "It worked on the example" is not done.

1. Extract a checklist from the task: every path, format, name, ordering rule, tool or command it says must be used, and every thing it says must be left alone. Reread it before finishing.
2. Look at the machine first: existing files, scripts, inputs, tool `--help`, comments in provided code.
3. Write the named deliverable early, at the exact path, even if rough. Then improve it. Attempts that spent their time on exploring or on interactive tools (login prompts, pagers, expect) ended with no file at all. Run anything interactive with a timeout, or pipe its input, and stop probing after two failures: find another route.
4. Make the deliverable general, not fitted to the visible data. Re-derive the rules from the task text and handle edge cases: repeated or odd characters (a second `?`, empty fields), window and boundary definitions, ties, empty input, rounding and precision, sort order. Do not hardcode values. Where the task says a result must come from a computation, an algorithm or a named tool, the script must really run it.
5. Match output format exactly: no extra headers, labels, filenames or trailing text.
6. Security filters and validators are tested with adversarial inputs. Prefer a strict allowlist of what is valid over blocking known-bad cases, and test it with hostile variants (other operators, encodings, whitespace, unicode, nesting).
7. Test like the grader: from a clean state, with the stated build flags (e.g. `-Wall -Wextra`, a given standard), fresh process, deleted old outputs, and a second different input. Fix warnings, crashes and nonzero exits. Compare against an independent simple implementation.
8. Do not alter, delete or reformat anything the task did not ask you to change (input data, "clean" files, subdirectories, existing config). Work on copies when experimenting, and diff before and after.
9. Heavy jobs (many fits, big data) have limits: keep scripts fast and quiet (suppress warnings), and make them rerun cleanly and deterministically, with seeds when randomness is involved.
10. Finish by checking each checklist item; say what is unverified.
