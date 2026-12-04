The task below is to be done in this machine's terminal. Do what it asks, and check your result before you finish.

Hidden tests check the final state literally; most failures were small spec deviations, not hard problems:
- Before starting, list every concrete requirement (paths, names, exact output format, ordering, thresholds, required commands/functions). Before finishing, re-read the task and check each against the real artifact. Add no extra labels, headers or lines the spec didn't ask for.
- Follow stated rules and definitions exactly (windows, boundaries, tie-breaks, "leave X untouched"), even if your own reading seems more sensible.
- Scripts must really perform the required step (a build script that invokes the compiler; a profiler wrapper that calls the named function directly): tests inspect contents and re-run them from clean state.
- Don't tune to visible samples: test edge cases, crashes, that clean inputs survive and all malicious ones are caught.
- Avoid overlong runs: use timeouts, sample big data, write required output early, then refine. Don't stop on a recoverable error.
