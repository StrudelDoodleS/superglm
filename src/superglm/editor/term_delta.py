"""State replies that carry only the terms, and the interaction views, their client lacks.

The browser keeps a copy of every term and an edit usually changes one, so a
whole state is mostly what the browser already holds. This is state transfer per
object (Saito and Shapiro, *Optimistic Replication*, ACM Computing Surveys 37(1),
2005): every reply names each term's content by a hash, and a client that says
which reply it last merged gets the terms whose hash differs from that reply's.

The hash compares what a reply would send, so a term that changes because another
one did, as a display anchored on other terms can, is sent like any other. A
client whose reply has been forgotten, or that names none, gets every term. One
that sends no header gets the plain state.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any

from superglm.editor.io import jsonable

KNOWN_STATE_HEADER = "X-SuperGLM-Editor-Known-State"

# The state fields cut by object, each with the field naming its objects' versions: the terms,
# and the interactions shown beside them.
_DIFFED = {"terms": "term_versions", "interactions": "interaction_versions"}

# Replies a slower page or a retried request may still be working from.
_REMEMBERED_REPLIES = 64


def _is_state(value: Any) -> bool:
    return isinstance(value, dict) and "terms" in value and "state_generation" in value


def reply_text(value: Any) -> str:
    """Serialise ``value`` to strict JSON text for an HTTP reply."""
    return json.dumps(jsonable(value), allow_nan=False)


def _object(texts: dict[str, str]) -> str:
    """Assemble a JSON object from keys mapped to pre-serialised JSON value strings."""
    return "{" + ", ".join(f"{json.dumps(str(key))}: {text}" for key, text in texts.items()) + "}"


class TermDeltas:
    """Recent reply hashes by state generation, shared across a server's clients.

    ``_hashes`` caches the last ``(object, digest)`` seen for each ``(field, name)`` entry so a
    reused payload object is not re-hashed, and is not re-serialised when the client already holds
    that version. Callers must not mutate a payload object once sent.
    """

    def __init__(self) -> None:
        self._versions: OrderedDict[int, dict[str, dict[str, str]]] = OrderedDict()
        self._hashes: dict[tuple[str, str], tuple[Any, str]] = {}
        self._lock = threading.Lock()

    def reply(self, payload: Any, known: str) -> str:
        """Serialise ``payload`` to JSON, omitting state entries already held at ``known``."""
        if _is_state(payload):
            return self._cut(payload, known)
        if isinstance(payload, dict) and _is_state(payload.get("state")):
            texts = {key: reply_text(value) for key, value in payload.items() if key != "state"}
            return _object({**texts, "state": self._cut(payload["state"], known)})
        return reply_text(payload)

    def _cut(self, state: dict[str, Any], known: str) -> str:
        fields = {field: state[field] for field in _DIFFED if field in state}
        texts: dict[tuple[str, str], str] = {}
        versions = {
            field: {name: self._hash(field, name, value, texts) for name, value in values.items()}
            for field, values in fields.items()
        }
        with self._lock:
            base = self._versions.get(int(known), {}) if known.isdecimal() else {}
            self._versions[int(state["state_generation"])] = versions
            while len(self._versions) > _REMEMBERED_REPLIES:
                self._versions.popitem(last=False)
        sent = {
            field: _object(
                {
                    name: texts.get((field, name)) or reply_text(value)
                    for name, value in values.items()
                    if base.get(field, {}).get(name) != versions[field][name]
                }
            )
            for field, values in fields.items()
        }
        rest = {key: reply_text(value) for key, value in state.items() if key not in _DIFFED}
        named = {_DIFFED[field]: reply_text(versions[field]) for field in fields}
        return _object({**rest, **sent, **named})

    def _hash(self, field: str, name: str, value: Any, texts: dict[tuple[str, str], str]) -> str:
        """Return ``value``'s digest, recording its JSON in ``texts`` when newly encoded."""
        held = self._hashes.get((field, name))
        if held is not None and held[0] is value:
            return held[1]
        text = texts[field, name] = reply_text(value)
        found = hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()
        self._hashes[field, name] = (value, found)
        return found


__all__ = ["KNOWN_STATE_HEADER", "TermDeltas", "reply_text"]
