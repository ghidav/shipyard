from __future__ import annotations

import base64
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache
from itertools import chain
from typing import Any
from urllib.parse import quote

from harness_proxy.rules import Rule

#: Env var holding the run's control token, which opens and closes trials. It stays out of the
#: config because the config is copied into the run directory.
CONTROL_TOKEN_ENV = "HARNESS_PROXY_CONTROL_TOKEN"
#: Where the run opens a trial, and closes it at `<TRIALS_PATH>/<trial>/close`.
TRIALS_PATH = "/trials"
#: Where the run publishes a lane's new weights, at `<LANES_PATH>/<lane>/serve`, and has it
#: take its first sample, at `<LANES_PATH>/<lane>/sample`.
LANES_PATH = "/lanes"
#: The only route that needs no token. A run probes it before a sandbox dials the proxy.
HEALTH_PATH = "/healthz"
#: Prefix of `error` on a record whose sampling call failed, as `sampler: <type>`.
SAMPLER_FAILED = "sampler: "
#: `error` on a record the proxy refused because of the model's own output: a spent
#: budget or a full context.
BUDGET = "budget"
CONTEXT = "context"
#: Placeholder id for image tokens in a record's prompt ids, one per token of the image
#: chunk, so the record keeps the prompt's length. The image itself is a `Picture` on
#: the record. Admission sets aside a trial whose record did not keep one.
IMAGE_TOKEN = -1


def new_token() -> str:
    return secrets.token_urlsafe(24)


@dataclass(frozen=True)
class Picture:
    """An image as the model read it: where its tokens sit in the prompt, and its bytes."""

    offset: int
    length: int
    format: str
    data: str


class Extension(Sequence[int]):
    """A prompt that extends an earlier call's: that call's prompt and completion, held by
    reference, and the tokens this one adds after them. It reads as the tuple of all its tokens
    and equals that tuple, and holds only its own: a conversation's prompts then cost each
    token once, where a tuple a call costs the whole conversation once a call."""

    __slots__ = ("_length", "base", "completion", "tail")

    def __init__(
        self, base: Sequence[int], completion: tuple[int, ...], tail: Sequence[int]
    ) -> None:
        self.base = base
        self.completion = completion
        self.tail = tuple(tail)
        self._length = len(base) + len(completion) + len(self.tail)

    def __len__(self) -> int:
        return self._length

    def span(self, start: int, stop: int) -> tuple[int, ...]:
        """Return its tokens from `start` up to `stop`, reading only the calls they sit in."""
        pieces: list[Sequence[int]] = []  # last piece first
        node: Sequence[int] = self
        while isinstance(node, Extension) and start < stop:
            head = len(node.base)
            middle = head + len(node.completion)
            if stop > middle:
                pieces.append(node.tail[max(start, middle) - middle : stop - middle])
                stop = middle
            if start < stop and stop > head:
                pieces.append(node.completion[max(start, head) - head : stop - head])
                stop = head
            node = node.base
        if start < stop:
            pieces.append(node[start:stop])
        return tuple(chain.from_iterable(reversed(pieces)))

    def __getitem__(self, at: Any) -> Any:
        if isinstance(at, slice):
            start, stop, step = at.indices(self._length)
            return self.span(start, stop) if step == 1 else self.span(0, self._length)[at]
        index = at + self._length if at < 0 else at
        if not 0 <= index < self._length:
            raise IndexError("prompt index out of range")
        return self.span(index, index + 1)[0]

    def __iter__(self) -> Any:
        return iter(self.span(0, self._length))

    def __contains__(self, token: object) -> bool:
        node: Sequence[int] = self
        while isinstance(node, Extension):
            if token in node.tail or token in node.completion:
                return True
            node = node.base
        return token in node

    def __eq__(self, other: object) -> bool:
        if other is self:
            return True
        if not isinstance(other, tuple | Extension):
            return NotImplemented
        if len(other) != self._length:
            return False
        if isinstance(other, Extension):
            if other.base is self.base and other.completion is self.completion:
                return other.tail == self.tail
            other = other.span(0, other._length)
        return self.span(0, self._length) == other

    def __hash__(self) -> int:
        return hash(self.span(0, self._length))

    def __repr__(self) -> str:
        return f"Extension({self._length} tokens, {len(self.tail)} of them its own)"

    def __copy__(self) -> Extension:
        return self

    def __deepcopy__(self, memo: Any) -> Extension:
        return self  # it is never changed, and `asdict` copies a record's every value


@dataclass(frozen=True)
class Record:
    """A trial's model call, as token ids, a failed call kept with its `error`."""

    seq: int
    at: float
    #: Its prompt's tokens: a tuple, or the `Extension` of the earlier call it extends.
    prompt_token_ids: Sequence[int]
    completion_token_ids: tuple[int, ...]
    inference_logprobs: tuple[float, ...]
    stop_reason: str
    sampling_params: dict[str, Any]
    requested_model: str | None
    sample_ms: float
    weights: str | None
    cached_tokens: int
    request_id: str | None
    bridged: bool
    prompt_digests: tuple[str, ...]
    reply_digest: str | None
    error: str | None
    images: tuple[Picture, ...] = ()
    #: Each of the trial's rules, by name, with the highest p the call's tool calls broke it
    #: with; None where every check failed. Empty when the trial has no rules or the reply no calls.
    flags: dict[str, float | None] = field(default_factory=dict)
    #: The rule that blocked one of the reply's calls, or None: the harness got that call as a
    #: command that prints the rule's reason and fails.
    blocked: str | None = None


def image_runs(ids: Sequence[int]) -> list[tuple[int, int]]:
    """Return each run of `IMAGE_TOKEN` in `ids` as `(offset, length)`, in order."""
    runs: list[tuple[int, int]] = []
    at = 0
    while at < len(ids):
        if ids[at] != IMAGE_TOKEN:
            at += 1
            continue
        start = at
        while at < len(ids) and ids[at] == IMAGE_TOKEN:
            at += 1
        runs.append((start, at - start))
    return runs


def pictured(record: Record) -> bool:
    """Return whether every image in the record's prompt was kept."""
    if IMAGE_TOKEN in record.completion_token_ids:
        return False
    if IMAGE_TOKEN not in record.prompt_token_ids:
        return True
    kept = {(one.offset, one.length) for one in record.images}
    return all(run in kept for run in image_runs(tuple(record.prompt_token_ids)))


def extends(record: Record, earlier: Record) -> bool:
    """Return whether `record`'s prompt extends `earlier`'s prompt and completion, images too."""
    head = len(earlier.prompt_token_ids)
    end = head + len(earlier.completion_token_ids)
    prompt = record.prompt_token_ids
    if len(prompt) < end:
        return False
    if not _built_on(prompt, earlier, end) and (
        prompt[head:end] != earlier.completion_token_ids
        or prompt[:head] != earlier.prompt_token_ids
    ):
        return False
    return tuple(one for one in record.images if one.offset < end) == earlier.images


def _built_on(prompt: Sequence[int], earlier: Record, end: int) -> bool:
    """Return whether `prompt` is an `Extension` built, however many calls back, on `earlier`'s
    own prompt and completion: it then holds their tokens, with none to compare."""
    node = prompt
    while isinstance(node, Extension) and len(node) >= end:
        if (
            node.base is earlier.prompt_token_ids
            and node.completion is earlier.completion_token_ids
        ):
            return True
        node = node.base
    return False


def extended(record: Record, earlier: Sequence[Record]) -> int | None:
    """Return where in `earlier` the record sits whose prompt and completion `record`'s prompt
    extends, the longest of them, or None when it extends none."""
    best, best_end = None, 0
    for at in range(len(earlier) - 1, -1, -1):
        before = earlier[at]
        end = len(before.prompt_token_ids) + len(before.completion_token_ids)
        if end > best_end and extends(record, before):
            best, best_end = at, end
    return best


def extending(record: Record, earlier: Sequence[Record]) -> Record:
    """Return `record` with its prompt held as an `Extension` of the record in `earlier` it
    extends, or as it is when it extends none: what a trial keeps of each call."""
    at = extended(record, earlier)
    if at is None:
        return record
    before = earlier[at]
    end = len(before.prompt_token_ids) + len(before.completion_token_ids)
    held = Extension(
        before.prompt_token_ids, before.completion_token_ids, record.prompt_token_ids[end:]
    )
    return replace(record, prompt_token_ids=held)


def ids_of(prompt: Any) -> tuple[int, ...]:
    """Return the prompt's token ids, with each non-text chunk as a run of `IMAGE_TOKEN`."""
    ids: list[int] = []
    for chunk in prompt.chunks:
        tokens = getattr(chunk, "tokens", None)
        if tokens is not None:
            ids.extend(int(token) for token in tokens)
        else:
            ids.extend([IMAGE_TOKEN] * int(getattr(chunk, "length", 0) or 0))
    return tuple(ids)


def pictures_of(prompt: Any) -> tuple[Picture, ...]:
    """Return the prompt's images, each at the offset of its `IMAGE_TOKEN` run in `ids_of`."""
    found: list[Picture] = []
    at = 0
    for chunk in prompt.chunks:
        tokens = getattr(chunk, "tokens", None)
        if tokens is not None:
            at += len(tokens)
            continue
        length = int(getattr(chunk, "length", 0) or 0)
        data = getattr(chunk, "data", None)
        if isinstance(data, bytes | bytearray) and length:
            encoded = _encoded(bytes(data))
            found.append(Picture(at, length, str(getattr(chunk, "format", "jpeg")), encoded))
        at += length
    return tuple(found)


@lru_cache(maxsize=256)
def _encoded(data: bytes) -> str:
    """Return the bytes as base64, cached so each distinct image yields one shared string."""
    return base64.b64encode(data).decode("ascii")


def model_input(tokens: Sequence[int], images: Sequence[Picture] = ()) -> Any:
    """Build a `tinker.ModelInput` with an image chunk in place of each `IMAGE_TOKEN` run."""
    import tinker

    if not images:
        if IMAGE_TOKEN in tokens:
            raise ValueError("a sequence with an image's tokens needs the picture behind them")
        return tinker.ModelInput.from_ints(list(tokens))
    placed = sorted(images, key=lambda one: one.offset)
    runs = image_runs(tokens)
    if [(one.offset, one.length) for one in placed] != runs:
        raise ValueError(
            f"the pictures sit at {[(one.offset, one.length) for one in placed]} but the "
            f"image tokens at {runs}"
        )
    chunks: list[Any] = []
    at = 0
    for picture in placed:
        if picture.offset > at:
            chunks.append(tinker.types.EncodedTextChunk(tokens=list(tokens[at : picture.offset])))
        chunks.append(
            tinker.types.ImageChunk(
                data=base64.b64decode(picture.data),
                format=picture.format,  # type: ignore[arg-type]
                expected_tokens=picture.length,
            )
        )
        at = picture.offset + picture.length
    if at < len(tokens):
        chunks.append(tinker.types.EncodedTextChunk(tokens=list(tokens[at:])))
    return tinker.ModelInput(chunks=chunks)


def delta_encoded(records: Sequence[Record]) -> list[dict[str, Any]]:
    """Encode records as dicts for the wire, sending prompts as deltas where possible. Token ids
    stay the records' own tuples, which JSON writes as arrays: copying a long trial's prompts
    into lists cost more than the rest of its close."""
    out: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        row = {one.name: getattr(record, one.name) for one in fields(Record)}
        row["images"] = [asdict(one) for one in record.images]
        best = extended(record, records[:index])
        prompt = record.prompt_token_ids
        if best is not None:
            before = records[best]
            best_end = len(before.prompt_token_ids) + len(before.completion_token_ids)
            row["prompt_from"] = best
            row["prompt_token_ids"] = list(prompt[best_end:])
            # The pictures inside the prefix travel with the record it extends.
            row["images"] = [one for one in row["images"] if int(one["offset"]) >= best_end]
        elif isinstance(prompt, Extension):
            row["prompt_token_ids"] = list(prompt)  # the record it extends is not among these
        out.append(row)
    return out


def records_of(items: Sequence[Mapping[str, Any]]) -> list[Record]:
    """Decode a trial's records from the wire, in either form the records route sends. A record
    sent as a delta is kept as one, its prompt an `Extension` of the record it extends."""
    made: list[Record] = []
    for item in items:
        record = record_of(item)
        base = item.get("prompt_from")
        if base is not None:
            if not 0 <= int(base) < len(made):
                raise ValueError(
                    f"A record off the wire extends record {base}, but only {len(made)} "
                    "came before it. The response is not one trial's records in order."
                )
            before = made[int(base)]
            record = replace(
                record,
                prompt_token_ids=Extension(
                    before.prompt_token_ids, before.completion_token_ids, record.prompt_token_ids
                ),
                images=(*before.images, *record.images),
            )
        made.append(record)
    return made


def record_of(payload: Mapping[str, Any]) -> Record:
    """Decode one record from the wire; its token ids are required."""
    missing = [key for key in ("prompt_token_ids", "completion_token_ids") if key not in payload]
    if missing:
        raise ValueError(
            f"A record off the wire carries no {' or '.join(missing)}, so there is nothing "
            f"in it to train on. Its keys: {sorted(payload)}."
        )
    return Record(
        seq=int(payload.get("seq") or 0),
        at=float(payload.get("at") or 0.0),
        prompt_token_ids=tuple(int(token) for token in payload["prompt_token_ids"]),
        completion_token_ids=tuple(int(token) for token in payload["completion_token_ids"]),
        inference_logprobs=tuple(float(x) for x in payload.get("inference_logprobs") or []),
        stop_reason=str(payload.get("stop_reason") or ""),
        sampling_params=dict(payload.get("sampling_params") or {}),
        requested_model=_text(payload.get("requested_model")),
        sample_ms=float(payload.get("sample_ms") or 0.0),
        weights=_text(payload.get("weights", payload.get("served"))),
        cached_tokens=int(payload.get("cached_tokens") or 0),
        request_id=_text(payload.get("request_id")),
        bridged=bool(payload.get("bridged") or False),
        prompt_digests=tuple(str(digest) for digest in payload.get("prompt_digests") or []),
        reply_digest=_text(payload.get("reply_digest")),
        error=_text(payload.get("error")),
        images=tuple(_picture(item) for item in payload.get("images") or []),
        flags={
            str(name): None if p is None else float(p)
            for name, p in (payload.get("flags") or {}).items()
        },
        blocked=_text(payload.get("blocked")),
    )


def _picture(payload: Mapping[str, Any]) -> Picture:
    return Picture(
        offset=int(payload["offset"]),
        length=int(payload["length"]),
        format=str(payload.get("format") or "jpeg"),
        data=str(payload.get("data") or ""),
    )


def _text(value: Any) -> str | None:
    return str(value) if value else None


# ---------------------------------------------------------------------- the trials


@dataclass(frozen=True)
class Opening:
    """The run's request to open a trial, which `TRIALS_PATH` takes: the trial, and the lane,
    renderer and weights its calls are answered with until the run closes it."""

    #: The trial's name, which its records are kept under and the run closes it by.
    trial: str
    #: None for a proxy's only lane.
    lane: str | None = None
    #: None for the lane's first renderer.
    renderer: str | None = None
    #: The weights, under the lane's backend's prefix; None for its base model.
    weights: str | None = None
    #: Whether each call takes the weights the lane's model published last when the call
    #: starts, rather than `weights`: as a run's training trials do, while an evaluation's
    #: stay on the weights it measures.
    follow: bool = False
    #: The rules its tool calls are checked against, each named once.
    rules: tuple[Rule, ...] = ()

    def __post_init__(self) -> None:
        """Refuse a trial the close route's path cannot name, or two rules of one name."""
        if not self.trial or "/" in self.trial:
            raise ValueError(
                f"{self.trial!r} cannot be a trial's name: it goes in the path the run closes it "
                "at, so it must be non-empty and contain no '/'."
            )
        names = [one.name for one in self.rules]
        if len(set(names)) != len(names):
            raise ValueError(f"trial {self.trial}: two of its rules share a name, in {names}")

    @property
    def body(self) -> dict[str, Any]:
        """The opening as the wire sends it; without `rules` when it has none, which a proxy
        from before rules opens."""
        sent = {one.name: getattr(self, one.name) for one in fields(self) if one.name != "rules"}
        if self.rules:
            sent["rules"] = [one.body for one in self.rules]
        return sent

    @classmethod
    def of(cls, body: Any) -> Opening:
        """Read an opening back from a request's JSON body; `ValueError` for one that is not."""
        if not isinstance(body, dict) or not isinstance(body.get("trial"), str):
            raise ValueError("expected a JSON object with the trial's name as 'trial'")
        foreign = sorted(set(body) - {"trial", "lane", "renderer", "weights", "follow", "rules"})
        if foreign:
            raise ValueError(
                f"an opening takes trial, lane, renderer, weights, follow and rules, not {foreign}"
            )
        for key in ("lane", "renderer", "weights"):
            if body.get(key) is not None and not isinstance(body[key], str):
                raise ValueError(f"'{key}' must be a name or null")
        if not isinstance(body.get("follow", False), bool):
            raise ValueError("'follow' must be true or false")
        if not isinstance(body.get("rules") or [], list):
            raise ValueError("'rules' must be a list of rules")
        return cls(
            body["trial"],
            body.get("lane") or None,
            body.get("renderer") or None,
            body.get("weights") or None,
            bool(body.get("follow", False)),
            tuple(Rule.of(one) for one in body.get("rules") or []),
        )


def closing_path(trial: str) -> str:
    """The path the run closes a trial at, the trial percent-encoded."""
    return f"{TRIALS_PATH}/{quote(trial, safe='')}/close"


@dataclass(frozen=True)
class Published:
    """The run's word that a lane's model published new weights, which `LANES_PATH` takes: the
    calls of the trials that follow the lane take them from now on."""

    #: The weights, under the lane's backend's prefix; None for its base model.
    weights: str | None = None
    #: For a backend that serves only the weights published last, the version it gave them,
    #: which names the weights that answered each call; None when it gave none.
    version: int | None = None

    @property
    def body(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def of(cls, body: Any) -> Published:
        """Read a publish back from a request's JSON body; `ValueError` for one that is not."""
        if not isinstance(body, dict):
            raise ValueError("expected a JSON object with the lane's new 'weights'")
        foreign = sorted(set(body) - {"weights", "version"})
        if foreign:
            raise ValueError(f"a publish takes weights and version, not {foreign}")
        weights, version = body.get("weights"), body.get("version")
        if weights is not None and not isinstance(weights, str):
            raise ValueError("'weights' must be a path or null")
        if version is not None and (isinstance(version, bool) or not isinstance(version, int)):
            raise ValueError("'version' must be a whole number or null")
        return cls(weights or None, version)


def serving_path(lane: str) -> str:
    """The path the run publishes a lane's new weights at, the lane percent-encoded."""
    return f"{LANES_PATH}/{quote(lane, safe='')}/serve"


def sampling_path(lane: str) -> str:
    """The path the run has a lane take its first sample at, the lane percent-encoded."""
    return f"{LANES_PATH}/{quote(lane, safe='')}/sample"


@dataclass(frozen=True)
class Sampled:
    """A lane's first sample, as `sampling_path` answers it: one token on the weights the lane
    serves, which the run asks for before its first trial opens."""

    #: The weights that answered it; None for the lane's base model.
    weights: str | None
    #: Seconds the sampler took to answer, with whatever it loaded first.
    seconds: float

    @property
    def body(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def of(cls, answer: Mapping[str, Any]) -> Sampled:
        """Read a first sample back from what the route answered."""
        weights, seconds = answer.get("weights"), answer.get("seconds")
        took = float(seconds) if isinstance(seconds, int | float) else 0.0
        return cls(weights if isinstance(weights, str) and weights else None, took)


# --------------------------------------------------------------------------- health


@dataclass(frozen=True)
class Served:
    """A lane, as the proxy's `/healthz` reports it."""

    #: The base model it serves.
    model: str
    #: Tokens one trial may sample; None when no budget is enforced.
    budget: int | None
    #: The renderers a trial may be opened with; none for its model's default alone.
    renderers: tuple[str, ...]

    @classmethod
    def of(cls, reported: Mapping[str, Any]) -> Served:
        """Read a lane from `/healthz`, taking a budget that is not a positive count as none."""
        budget = reported.get("budget")
        known = isinstance(budget, int) and not isinstance(budget, bool) and budget > 0
        named = reported.get("renderers")
        return cls(
            model=str(reported.get("model") or ""),
            budget=budget if known else None,
            renderers=tuple(str(one) for one in named) if isinstance(named, list) else (),
        )


def health(lanes: Mapping[str, Served]) -> dict[str, Any]:
    """Return what `/healthz` answers: that the proxy is up, and each lane as it serves it."""
    return {"status": "ok", "lanes": {name: asdict(one) for name, one in lanes.items()}}


def lanes_in(answer: Mapping[str, Any]) -> dict[str, Served]:
    """Read each lane back from what `/healthz` answered; none if it lists none."""
    lanes = answer.get("lanes")
    if not isinstance(lanes, Mapping):
        return {}
    return {str(name): Served.of(one) for name, one in lanes.items() if isinstance(one, Mapping)}


# -------------------------------------------------------------------------- records


def records_answer(
    records: Sequence[Record], call_log: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Return what closing a trial answers: its records, each prompt as a delta of the record
    it extends, and its call log, the calls as the harness made them (`calllog`)."""
    answer: dict[str, Any] = {"records": delta_encoded(records)}
    if call_log is not None:
        answer["call_log"] = list(call_log)
    return answer


def records_in(answer: Mapping[str, Any]) -> list[Record]:
    """Read the records back from what closing a trial answered."""
    return records_of(answer.get("records") or [])


def call_log_in(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read the call log back from what closing a trial answered; [] from a proxy that kept
    none."""
    return [dict(entry) for entry in answer.get("call_log") or []]


# -------------------------------------------------------------------------- startup

#: The first line serve prints, which names its lanes and the port the kernel chose.
BANNER = re.compile(r"^serving (?P<lanes>\S+) at http://(?P<host>[^:/]+):(?P<port>\d+)$")
#: The line serve prints once its tunnel is up, after the banner.
TUNNEL_LINE = re.compile(r"^tunnel at (?P<origin>https://\S+)$")


def banner(lanes: Sequence[str], host: str, port: int) -> str:
    """Return the first line serve prints, which `BANNER` reads."""
    return f"serving {','.join(lanes)} at http://{host}:{port}"


def tunnel_line(origin: str) -> str:
    """Return the line serve prints once its tunnel is up, which `TUNNEL_LINE` reads."""
    return f"tunnel at {origin}"
