"""Source handles and the citations made from them (docs/spec.md 6).

Every source shown to the model gets a handle (`s1`, `s2`, ...), unique in the
conversation. The model cites `[s1]`; `Citer` resolves handles in the streamed text and
removes those that do not exist.
"""

from __future__ import annotations

import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SOURCE_FIELDS = (
    "collection",
    "doc_id",
    "title",
    "version",
    "chunk_id",
    "lines",
    "pages",
    "heading_path",
    "rights",
)
OTHER_FIELDS = ("server", "tool", "arguments", "title", "rights")  # fmt: skip


@dataclass
class SourceBook:
    """The sources of one conversation; `new` are those added since it was loaded."""

    links: Sequence[str]
    next_handle: int = 1
    items: dict[int, dict[str, Any]] = field(default_factory=dict)
    keys: dict[str, int] = field(default_factory=dict)
    new: list[int] = field(default_factory=list)
    _doc_urls: dict[tuple[str, str], str | None] = field(default_factory=dict)

    def load(self, handle: int, key: str, data: dict[str, Any]) -> None:
        self.items[handle] = data
        self.keys[key] = handle
        if data.get("url") and data.get("doc_id"):
            self._doc_urls[data["collection"], data["doc_id"]] = data["url"]

    def knows(self, doc: tuple[str, str]) -> bool:
        """Whether the link of a document was looked up, with or without success."""
        return doc in self._doc_urls

    def learn(self, doc: tuple[str, str], source: Any) -> None:
        self._doc_urls[doc] = link(self.links, source)

    def add(self, key: str, found: Mapping[str, Any], source: Any = None) -> str:
        """The handle of a source, the same one when it was seen before."""
        doc = (str(found["collection"]), str(found["doc_id"]))
        url = link(self.links, source) or self._doc_urls.get(doc)
        if url:
            self._doc_urls[doc] = url
        handle = self.keys.get(key)
        if handle is None:
            handle = self.next_handle
            self.next_handle += 1
            data = {k: found.get(k) for k in SOURCE_FIELDS} | {"server": "core", "url": url}
            self.items[handle] = data
            self.keys[key] = handle
            self.new.append(handle)
        return f"s{handle}"

    def add_other(self, key: str, found: Mapping[str, Any], url: str | None) -> str:
        """The handle of a tool result of another server."""
        handle = self.keys.get(key)
        if handle is None:
            handle = self.next_handle
            self.next_handle += 1
            self.items[handle] = {k: found.get(k) for k in OTHER_FIELDS} | {"url": url}
            self.keys[key] = handle
            self.new.append(handle)
        return f"s{handle}"

    def annotation(self, handle: int, start: int, end: int) -> dict[str, Any] | None:
        data = self.items.get(handle)
        if data is None:
            return None
        if data["server"] == "core":
            doc = (data["collection"], data["doc_id"])
            # without a link, the document's MCP resource URI still names it
            url = data["url"] or self._doc_urls.get(doc) or f"pg-retrieve://{doc[0]}/{doc[1]}"
            title = data["title"] or data["doc_id"]
        else:
            url = data["url"] or f"mcp://{data['server']}/{data['tool']}"
            title = data["title"]
        details = {k: v for k, v in data.items() if k != "url"}
        return {
            "type": "url_citation",
            "start_index": start,
            "end_index": end,
            "title": title,
            "url": url,
            "pg_retrieve": {"handle": f"s{handle}", **details},
        }


def link(templates: Sequence[str], source: Any) -> str | None:
    """The first template whose fields the document's `source` has, if it is a web link."""
    if not isinstance(source, Mapping):
        return None
    values = {k: str(v) for k, v in source.items() if isinstance(v, str | int) and str(v)}
    for template in templates:
        names = [n for _, n, _, _ in string.Formatter().parse(template) if n is not None]
        if all(n in values for n in names):
            url = template
            for n in names:
                url = url.replace("{" + n + "}", values[n])
            if url.startswith(("https://", "http://")):
                return url
    return None


_CITATION = re.compile(r"\[\s*s\d+(?:\s*[,;]\s*s\d+)*\s*\]")
_MAYBE = re.compile(r"\[[\s\ds,;]{0,80}$")
_HANDLE = re.compile(r"\d+")


def without_marks(text: str) -> str:
    """An answer of another turn, whose handles mean nothing in this one."""
    out, pos = [], 0
    for m in _CITATION.finditer(text):
        out.append(text[pos : m.start()].rstrip())
        pos = m.end()
    return "".join(out) + text[pos:]


@dataclass
class Citer:
    """Turns the model's text into text plus annotations, piece by piece.

    A piece that may be the start of a citation is held back until it is decided, so a
    handle is never sent in parts and an invented one never reaches the reader.
    """

    book: SourceBook
    text: str = ""
    annotations: list[dict[str, Any]] = field(default_factory=list)
    unknown: int = 0
    _held: str = ""

    def feed(self, delta: str, *, final: bool = False) -> tuple[str, list[dict[str, Any]]]:
        """The text to send now, and the annotations that became complete with it."""
        given = self._held + delta
        self._held = ""
        maybe = None if final else _MAYBE.search(given)
        if maybe:
            given, self._held = given[: maybe.start()], given[maybe.start() :]
        out, added, pos = "", [], 0
        for m in _CITATION.finditer(given):
            out += given[pos : m.start()]
            pos = m.end()
            for number in _HANDLE.findall(m.group()):
                mark = f"[s{int(number)}]"
                start = len(self.text) + len(out)
                note = self.book.annotation(int(number), start, start + len(mark))
                if note is None:
                    self.unknown += 1
                    continue
                out += mark
                added.append(note)
        out += given[pos:]
        self.text += out
        self.annotations += added
        return out, added
