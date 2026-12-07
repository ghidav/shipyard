"""The processes an agent leaves running, stopped before its trial's tests run.

An agent can leave processes behind in its sandbox: a job it put in the background and forgot,
or, when its time ran out, the agent itself, which Harbor stops waiting for. Left running, they
go on through the tests: they change files the tests read, or hold a file or a database the tests
need. (A slow query a model left in the background made a task's tests fail with "database is
locked", 5 Dec 2026.) A trial's grade would then depend on whether its harness cleaned up after
itself, not on what its agent did.

So each trial records the sandbox's processes as its agent starts, and when its agent ends it
stops every process the agent left, except:

- a process that was running when the agent started (the task's services, what the harness's
  install left), and a process started by one of those, such as a database's workers;
- a process listening on a TCP or Unix socket: a server the task may have asked for.

Each process gets SIGTERM, and SIGKILL `GRACE` seconds later if it is still there. What was
stopped and what was kept is written beside the trial's result, in `leftovers.json`. A sandbox
with no `/proc` is left as it is. Nothing here can fail a trial: a step that cannot run is
logged, and the trial goes on as it would have.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The file beside a trial's result that says what its agent left running.
RECORD = "leftovers.json"
#: Seconds between SIGTERM and SIGKILL.
GRACE = 2
#: Seconds the scripts may take in the sandbox.
SECONDS = 60

#: Prints the sandbox's process ids, or `noproc`.
SNAPSHOT = r"""
[ -d /proc ] || { echo noproc; exit 0; }
for d in /proc/[0-9]*; do [ -d "$d" ] && printf '%s ' "${d##*/}"; done
echo
"""

#: Given BEFORE (the ids SNAPSHOT printed as the agent started) and GRACE, prints a line for
#: each process the agent left, `kept<TAB>pid<TAB>why<TAB>command` or
#: `stop<TAB>pid<TAB><TAB>command`; stops the second kind, then prints `alive<TAB>pid` for any
#: still there. POSIX sh, and /proc.
LEFTOVERS = r"""
[ -d /proc ] || { echo noproc; exit 0; }
SELF=$$
BEFORE=" ${BEFORE:-} "
# The state and the parent of a process, from /proc/PID/stat after its command, which may hold
# spaces and parentheses; `X 0` for a process that is gone.
pstat() {
  s=$(cat "/proc/$1/stat" 2>/dev/null) || { echo "X 0"; return; }
  s=${s##*) }
  set -- $s
  echo "$1 $2"
}
parent() { set -- $(pstat "$1"); echo "${2:-0}"; }
state() { set -- $(pstat "$1"); echo "${1:-X}"; }
cmdline() {
  c=$(tr '\000' ' ' < "/proc/$1/cmdline" 2>/dev/null)
  [ -n "$c" ] || c="[$(cat "/proc/$1/comm" 2>/dev/null)]"
  printf '%s' "$c" | tr '\t\n' '  ' | cut -c1-200
}
# The listening sockets of the sandbox, by inode: TCP in state 0A, Unix with flag __SO_ACCEPTCON.
LISTEN=" "
for f in /proc/net/tcp /proc/net/tcp6; do
  [ -r "$f" ] || continue
  while read -r _ _ _ st _ _ _ _ _ inode _; do
    [ "$st" = 0A ] && LISTEN="$LISTEN$inode "
  done < "$f"
done
if [ -r /proc/net/unix ]; then
  while read -r _ _ _ flags _ _ inode _; do
    [ "$flags" = 00010000 ] && LISTEN="$LISTEN$inode "
  done < /proc/net/unix
fi
listens() {
  for fd in "/proc/$1/fd/"*; do
    l=$(readlink "$fd" 2>/dev/null) || continue
    case "$l" in
      socket:\[*\]) i=${l#socket:\[}; i=${i%\]}; case "$LISTEN" in *" $i "*) return 0 ;; esac ;;
    esac
  done
  return 1
}
# This script and what ran it: the sandbox's own way in, which an agent's processes also hang from.
MINE=" "
p=$SELF
while [ -n "$p" ] && [ "$p" -gt 0 ] 2>/dev/null; do
  case "$MINE" in *" $p "*) break ;; esac
  MINE="$MINE$p "
  p=$(parent "$p")
done
STOP=""
for d in /proc/[0-9]*; do
  pid=${d##*/}
  [ "$pid" = 1 ] && continue
  case "$MINE$BEFORE" in *" $pid "*) continue ;; esac
  st=$(state "$pid")
  [ "$st" = Z ] || [ "$st" = X ] && continue
  up=$(parent "$pid")
  [ "$up" = "$SELF" ] && continue
  why=""
  a=$up
  while [ -n "$a" ] && [ "$a" -gt 1 ] 2>/dev/null; do
    case "$MINE" in *" $a "*) break ;; esac
    case "$BEFORE" in
      *" $a "*) why="started by $a, which was running before the agent"; break ;;
    esac
    a=$(parent "$a")
  done
  [ -z "$why" ] && listens "$pid" && why="listens on a socket"
  if [ -n "$why" ]; then
    printf 'kept\t%s\t%s\t%s\n' "$pid" "$why" "$(cmdline "$pid")"
  else
    printf 'stop\t%s\t\t%s\n' "$pid" "$(cmdline "$pid")"
    STOP="$STOP $pid"
  fi
done
[ -n "$STOP" ] || exit 0
kill -TERM $STOP 2>/dev/null
left=$STOP
i=0
while [ -n "$left" ] && [ "$i" -lt "${GRACE:-2}" ]; do
  sleep 1
  i=$((i + 1))
  still=""
  for p in $left; do kill -0 "$p" 2>/dev/null && [ "$(state "$p")" != Z ] && still="$still $p"; done
  left=$still
done
[ -n "$left" ] && kill -KILL $left 2>/dev/null && sleep 1
for p in $STOP; do
  kill -0 "$p" 2>/dev/null && [ "$(state "$p")" != Z ] && printf 'alive\t%s\n' "$p"
done
exit 0
"""


@dataclass(frozen=True)
class Leftover:
    """A process the agent left running: whether it was stopped, and why one was kept."""

    pid: int
    command: str
    stopped: bool
    #: Why it was kept: a server, or started by a process that was there before the agent.
    kept: str = ""
    #: Whether it was still there after SIGKILL.
    survived: bool = False


def parsed(output: str) -> list[Leftover]:
    """The processes LEFTOVERS printed, each as it ended."""
    found: dict[int, Leftover] = {}
    alive: set[int] = set()
    for line in output.splitlines():
        parts = line.split("\t", 3)
        if parts[0] == "alive" and len(parts) >= 2 and parts[1].isdigit():
            alive.add(int(parts[1]))
        elif parts[0] in ("kept", "stop") and len(parts) == 4 and parts[1].isdigit():
            pid = int(parts[1])
            found[pid] = Leftover(pid, parts[3], stopped=parts[0] == "stop", kept=parts[2])
    return [
        Leftover(one.pid, one.command, one.stopped, one.kept, one.pid in alive)
        for one in found.values()
    ]


class Leftovers:
    """A trial's two hooks: `start` records the sandbox's processes as the agent starts, and
    `end` stops what the agent left once it ends, writing `leftovers.json` in `trial_dir`.

    `environment` returns the sandbox the agent ran in: Harbor's trial makes it, and it is
    asked for only when a hook runs."""

    def __init__(self, environment: Callable[[], Any], trial_dir: Path, name: str) -> None:
        self.environment = environment
        self.trial_dir = Path(trial_dir)
        self.name = name
        self.before: list[int] | None = None

    async def start(self, event: Any) -> None:
        try:
            result = await self.environment().exec(SNAPSHOT, timeout_sec=SECONDS)
        except Exception as error:  # noqa: BLE001 - a trial runs on without it
            logger.warning("trial %s: its processes could not be listed: %r", self.name, error)
            return
        said = (result.stdout or "").strip()
        if result.return_code != 0 or said == "noproc":
            logger.info("trial %s: no /proc in its sandbox, so nothing is stopped", self.name)
            return
        self.before = [int(one) for one in said.split() if one.isdigit()]

    async def end(self, event: Any) -> None:
        if self.before is None:
            return
        try:
            result = await self.environment().exec(
                LEFTOVERS,
                env={"BEFORE": " ".join(map(str, self.before)), "GRACE": str(GRACE)},
                timeout_sec=SECONDS,
            )
        except Exception as error:  # noqa: BLE001 - a trial runs on without it
            logger.warning(
                "trial %s: what its agent left could not be stopped: %r", self.name, error
            )
            return
        found = parsed(result.stdout or "")
        stopped = [one for one in found if one.stopped]
        if stopped:
            logger.info(
                "trial %s: stopped %d processes its agent left: %s",
                self.name,
                len(stopped),
                "; ".join(one.command[:60] for one in stopped[:5]),
            )
        try:
            self.trial_dir.mkdir(parents=True, exist_ok=True)
            (self.trial_dir / RECORD).write_text(
                json.dumps([asdict(one) for one in found], indent=1) + "\n", encoding="utf-8"
            )
        except OSError as error:
            logger.warning("trial %s: %s could not be written: %r", self.name, RECORD, error)
