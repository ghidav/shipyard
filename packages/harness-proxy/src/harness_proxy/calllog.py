"""A trial's call log: each call as its harness made it, in the messages and tools it sent, and
the reply it got, which a trajectory of the trial is made from. The records hold each call's
tokens, to train on; the log holds what was said, to read.

An entry is one call, numbered as its record (`call`), refused and failed calls included. It
holds only what the call sent past an earlier one: `after`, the call that sent the longest run
of the same messages from the start, the same to the character; `kept`, how many of those; and
`messages`, the rest. Its
`tools` are there when they are not `after`'s. A system prompt is its first message.

Each call is in a `conversation`, numbered from 1 in the order of their first calls. A call is
in an earlier call's conversation when it sends that call's messages and then a reply, or sends
again the messages of a call that got none; any other call starts one. A harness's sub-agents,
the history it compacts and its side calls are each a conversation of their own.

An image is written as `{"type": "image"}`: the records keep its pixels."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from typing import Any

from harness_proxy.bridge import chains
from harness_proxy.chat import Call, Reply
from harness_proxy.vision import image_key


class CallLog:
    """The entries of one trial's calls, in the order of their records."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._by_call: dict[int, dict[str, Any]] = {}
        #: The last call that sent each run of messages from the start, by the run's chain key.
        self._sent: dict[str, int] = {}
        #: The last call that sent exactly these messages, by their chain key.
        self._whole: dict[str, int] = {}
        #: A digest of each call's tools, and its conversation.
        self._tools: dict[int, str] = {}
        self._conversation: dict[int, int] = {}
        self._conversations = 0

    def asked(self, seq: int, at: float, call: Call, error: str | None = None) -> None:
        """Add the entry of call `seq`, sent at `at`, with `error` for one that got no reply."""
        messages = said(call)
        keys = chains([_digest(one) for one in messages])
        after, kept = None, 0
        for count in range(len(keys), 0, -1):
            found = self._sent.get(keys[count - 1])
            if found is not None:
                after, kept = found, count
                break
        tools = [_tool(one) for one in call.tools]
        tools_digest = hashlib.sha256(_canon(tools).encode("utf-8")).hexdigest()[:16]
        conversation = self._continued(keys, messages)
        if conversation is None:
            self._conversations += 1
            conversation = self._conversations
        entry: dict[str, Any] = {
            "call": seq,
            "at": at,
            "conversation": conversation,
            "after": after,
            "kept": kept,
            "messages": [_plain(one) for one in messages[kept:]],
        }
        if after is None or self._tools.get(after) != tools_digest:
            entry["tools"] = tools
        if error is not None:
            entry["error"] = error
        for key in keys:
            self._sent[key] = seq
        if keys:
            self._whole[keys[-1]] = seq
        self._tools[seq], self._conversation[seq] = tools_digest, conversation
        self._by_call[seq] = entry
        self.entries.append(entry)

    def replied(self, seq: int, reply: Reply) -> None:
        """Add to the entry of call `seq` the reply the harness got, and why the model stopped."""
        entry = self._by_call.get(seq)
        if entry is None:
            return
        answer: dict[str, Any] = {"role": "assistant", "content": reply.text}
        if reply.thinking:
            answer["reasoning"] = reply.thinking
        if reply.tool_calls:
            answer["tool_calls"] = [_call(one) for one in reply.tool_calls]
        entry["reply"] = answer
        entry["finish"] = (
            "tool_calls"
            if reply.tool_calls
            else ("length" if reply.stop_reason == "length" else "stop")
        )
        entry["seconds"] = max(time.time() - float(entry["at"]), 0.0)

    def _continued(self, keys: Sequence[str], messages: Sequence[Any]) -> int | None:
        """Return the conversation a call that sends `messages` is in, or None for a new one:
        that of the call whose messages are the longest run of them from the start, when they
        go on with a reply, or end there and that call got none."""
        for count in range(len(keys), 0, -1):
            earlier = self._whole.get(keys[count - 1])
            if earlier is None:
                continue
            answered = "reply" in self._by_call[earlier]
            if count < len(messages):
                follows = _field(messages[count], "role") == "assistant"
                return self._conversation[earlier] if follows and answered else None
            return None if answered else self._conversation[earlier]
        return None


def said(call: Call) -> list[Any]:
    """Return the messages a call sent, its system prompt first."""
    if call.system is None:
        return list(call.messages)
    return [{"role": "system", "content": call.system}, *call.messages]


def _digest(message: Any) -> str:
    """Return a digest of a message as the log writes it, and of its images: what tells two
    messages apart, unlike the bridge's, to the character and to a tool call's arguments."""
    content = _field(message, "content")
    parts = content if isinstance(content, list) else []
    images = [
        image_key(one) for one in parts if isinstance(one, dict) and one.get("type") == "image"
    ]
    written = _canon([_plain(message), images])
    return hashlib.sha256(written.encode("utf-8")).hexdigest()[:16]


def _plain(message: Any) -> dict[str, Any]:
    """Return a message as JSON: its role, content, tool calls, and what a tool result answers."""
    content = _field(message, "content")
    if isinstance(content, list):
        content = [_part(part) for part in content if isinstance(part, dict)]
    plain: dict[str, Any] = {"role": str(_field(message, "role") or ""), "content": content}
    calls = _field(message, "tool_calls")
    if calls:
        plain["tool_calls"] = [_call(one) for one in calls]
    for name in ("tool_call_id", "name"):
        value = _field(message, name)
        if value:
            plain[name] = str(value)
    return plain


def _part(part: dict[str, Any]) -> dict[str, Any]:
    if part.get("type") == "image":
        return {"type": "image"}
    return {key: value for key, value in part.items() if _scalar(value)}


def _call(call: Any) -> dict[str, Any]:
    """Return a tool call in OpenAI's shape, its arguments as the model wrote them."""
    function = _field(call, "function")
    return {
        "id": str(_field(call, "id") or ""),
        "type": "function",
        "function": {
            "name": str(_field(function, "name") or ""),
            "arguments": str(_field(function, "arguments") or ""),
        },
    }


def _tool(spec: Any) -> dict[str, Any]:
    """Return a tool the call offered, in OpenAI's shape."""
    return {
        "type": "function",
        "function": {
            "name": str(_field(spec, "name") or ""),
            "description": str(_field(spec, "description") or ""),
            "parameters": _field(spec, "parameters") or {},
        },
    }


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None) if value is not None else None


def _scalar(value: Any) -> bool:
    return value is None or isinstance(value, str | int | float | bool)


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
