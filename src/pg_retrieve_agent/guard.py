"""The output guard: how much wording of restricted sources a reader gets (docs/spec.md 8).

The model works with full text. What it writes is compared, word by word as it is
streamed, with the restricted text it was shown, and a longer copied run is cut. Tool
results are reduced to the form in which the core gives restricted text itself.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from pg_retrieve_agent.config import GuardConfig

CUT = "[…]"

_HYPHEN = "-\u2010\u2011\u00ad"
_LETTERS = r"[^\W_]++"  # possessive, and below only from the start of a word: a very long
# word must not take quadratic time
_JOIN = rf"(?:['\u2019]|[{_HYPHEN}](?:[ \t]*\r?\n[ \t]*)?)"  # also a word divided at a line end
_WORD = rf"{_LETTERS}(?:{_JOIN}{_LETTERS})*"
_MARK = r"\[\s*s\d+(?:\s*[,;]\s*s\d+)*\s*\]"
_TOKEN = re.compile(rf"(?P<mark>{_MARK})|\\[A-Za-z]+|(?P<word>{_WORD})")
_UNFINISHED = re.compile(
    rf"(?:\[[\s\ds,;]{{0,80}}|\\[A-Za-z]*|(?<![^\W_]){_WORD}(?:{_JOIN}[ \t]*)?)$"
)
_LINE_NUMBER = re.compile(r"^\d+\t", re.MULTILINE)  # the core numbers the lines it returns
_NOT_IN_WORD = re.compile(r"[\W_]+")
_TWO_LETTERS = re.compile(r"[^\W\d_]{2}")


def normal(word: str) -> str:
    """A word for comparison; empty for numbers and symbols, which do not count."""
    word = _NOT_IN_WORD.sub("", unicodedata.normalize("NFKC", word)).casefold()
    return word if _TWO_LETTERS.search(word) else ""


def words(text: str) -> list[str]:
    text = _LINE_NUMBER.sub("", unicodedata.normalize("NFKC", text))
    found = (normal(m["word"]) for m in _TOKEN.finditer(text) if m["word"])
    return [w for w in found if w]


@dataclass
class _Texts:
    """Where every word stands: the passage and its position."""

    docs: list[str] = field(default_factory=list)
    places: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    _known: set[tuple[str, tuple[str, ...]]] = field(default_factory=set)

    def add(self, doc: str, text: str) -> None:
        found = tuple(words(text))
        if not found or (doc, found) in self._known:
            return
        self._known.add((doc, found))
        self.docs.append(doc)
        for at, word in enumerate(found):
            self.places.setdefault(word, []).append((len(self.docs) - 1, at))


@dataclass
class _Runs:
    """The runs that end with the last word, in every text that has them."""

    texts: _Texts
    _at: dict[tuple[int, int], int] = field(default_factory=dict)

    def add(self, word: str) -> dict[str, int]:
        """One more word; the longest run now, in words, for each document."""
        self._at = {(p, i): self._at.get((p, i - 1), 0) + 1
                    for p, i in self.texts.places.get(word, ())}  # fmt: skip
        longest: dict[str, int] = {}
        for (passage, _), size in self._at.items():
            doc = self.texts.docs[passage]
            longest[doc] = max(size, longest.get(doc, 0))
        return longest


class Guard:
    """The restricted text of one conversation, and what one response has copied of it."""

    def __init__(self, config: GuardConfig) -> None:
        self.config = config
        self.open = frozenset(config.open)
        self.shortened = 0
        self.documents: set[str] = set()
        self._texts = _Texts()
        self._titles = _Texts()
        self._spent: dict[str, int] = {}  # of the answer
        self._spent_calls: dict[str, int] = {}  # of the arguments of tool calls
        self._shown: dict[str, str] = {}

    # sources -------------------------------------------------------------------------

    def restricted(self, rights: Any) -> bool:
        return not (isinstance(rights, str) and rights in self.open)

    def learn(self, content: Any, rights: Any = None) -> None:
        """A tool result as the model was shown it; `rights` are those of its server."""
        if isinstance(content, dict) and "result" not in content:
            for entry in (content, *content.get("hits", ())):
                self._learn_entry(entry)
        elif self.restricted(rights):
            other = isinstance(content, dict)
            name = f"{content.get('handle')}" if other else "?"
            self._texts.add(name, "\n".join(_strings(content["result"] if other else content)))

    def _learn_entry(self, entry: dict[str, Any]) -> None:
        if not self.restricted(entry.get("rights")):
            return
        snippet, parts = entry.get("snippet"), entry.get("parts") or ()
        texts = [
            entry.get("text"),
            snippet.get("text") if isinstance(snippet, dict) else snippet,
            "\n".join(str(p.get("text")) for p in parts),  # one passage over several pages
        ]
        doc = f"{entry.get('collection')}/{entry.get('doc_id')}"
        for text in texts:
            if text:
                self._texts.add(doc, str(text))
        for title in (entry.get("title"), *(entry.get("heading_path") or ())):
            if title:
                self._titles.add(doc, str(title))

    # what the model writes ---------------------------------------------------------------

    def cutter(self) -> Cutter:
        return Cutter(self, self._spent)

    def arguments(self, given: str) -> str:
        """The arguments of a tool call as the client sees them."""
        try:
            value = json.loads(given)
        except ValueError:
            return self._cut(given)
        cut = self.values(value)
        return given if cut == value else _dump(cut)

    def values(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._cut(value)
        if isinstance(value, dict):
            return {k: self.values(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.values(v) for v in value]
        return value

    def _cut(self, text: str) -> str:
        """The same text again, as in a citation of the call, is the same copy."""
        if text not in self._shown:
            self._shown[text] = Cutter(self, self._spent_calls).feed(text, final=True)
        return self._shown[text]

    # tool results ------------------------------------------------------------------------

    def output(self, result: Any) -> Any:
        """A result of the core in the core's own form for restricted text (its spec 1.13)."""
        if not isinstance(result, dict):
            return self._beginning(result)
        if not isinstance(result.get("hits"), list):
            return self._entry(result)
        # The rest of a search result repeats the query, which the model wrote.
        out = {k: self.values(v) for k, v in result.items() if k != "hits"}
        return {"hits": [self._entry(h) for h in result["hits"]], **out}

    def _entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        if not self.restricted(entry.get("rights")) or not {"text", "snippet"} & entry.keys():
            return dict(entry)
        out = {k: v for k, v in entry.items() if k != "text"} | {"text_limited": True}
        if entry.get("chunk_id") is None:
            return {**out, "text": None}
        snippet = entry.get("snippet") or {"text": entry.get("text")}
        if not isinstance(snippet, dict):
            snippet = {"text": snippet}
        return {**out, "snippet": {**snippet, "text": self._beginning(snippet.get("text") or "")}}

    def other_output(self, result: Any, rights: Any) -> Any:
        """A result of a further server."""
        return self._beginning(result) if self.restricted(rights) else result

    def _beginning(self, value: Any) -> str:
        text = value if isinstance(value, str) else _dump(value)
        room = self.config.snippet_chars
        if len(text) <= room:
            return text
        start = text[: room + 1]
        return (start.rpartition(" ")[0] or start[:room])[:room]

    # report ------------------------------------------------------------------------------

    def report(self) -> dict[str, Any]:
        return {"shortened": self.shortened, "documents": sorted(self.documents)}


class Cutter:
    """Passes on a text piece by piece, without the rest of runs that are too long.

    The first words of a run may always be sent, so only an unfinished word is held back.
    """

    def __init__(self, guard: Guard, spent: dict[str, int]) -> None:
        self.guard = guard
        self._spent = spent  # characters per document, shared by the texts of a response
        self._runs = _Runs(guard._texts)
        self._titles = _Runs(guard._titles)
        self._held = ""
        self._written: list[int] = [0]  # characters up to each word, for the length of a run
        self._charged: dict[str, int] = {}  # up to which of them a document was charged
        self._last: dict[str, int] = {}
        self._cutting: set[str] = set()  # documents whose run is being left out
        self._gap = ""  # what stands between words, while it is not decided

    def feed(self, delta: str, *, final: bool = False) -> str:
        given = self._held + delta
        self._held = ""
        if not final and (open_end := _UNFINISHED.search(given)):
            given, self._held = given[: open_end.start()], given[open_end.start() :]
        out: list[str] = []
        pos = 0
        for m in _TOKEN.finditer(given):
            self._between(given[pos : m.start()], out)
            pos = m.end()
            word = normal(m["word"]) if m["word"] else ""
            if m["mark"]:
                out += [self._gap, m.group()]
                self._gap = ""
            elif not word:
                self._between(m.group(), out)
            else:
                was = bool(self._cutting)
                self._follow(word)
                if not self._cutting:
                    out += [self._gap, m.group()]
                elif not was:
                    out.append(CUT)
                self._gap = ""
        self._between(given[pos:], out)
        if final:
            out.append(self._gap)
            self._gap = ""
        return "".join(out)

    def _between(self, text: str, out: list[str]) -> None:
        if self._cutting:
            self._gap += text  # dropped when the run goes on
        else:
            out.append(text)

    def _follow(self, word: str) -> None:
        """Take in one word; `_cutting` then says whether it may be written."""
        limits, was = self.guard.config, bool(self._cutting)
        titles = self._titles.add(word)
        runs = self._runs.add(word)
        self._written.append(self._written[-1] + len(word) + 1)
        now = len(self._written) - 1
        for doc in list(self._cutting):
            if runs.get(doc, 0) != self._last[doc] + 1:  # another run, or none
                self._cutting.discard(doc)
        for doc, size in runs.items():
            if size < limits.min_words or size <= titles.get(doc, 0) or doc in self._cutting:
                continue
            start = max(now - size, self._charged.get(doc, 0))
            spent = self._spent.get(doc, 0)
            if (
                size <= limits.max_words
                and spent + self._written[now] - self._written[start] - 1 <= limits.max_chars
            ):
                self._charge(doc, start, now)
            else:
                self._charge(doc, start, max(now - 1, start))
                self._cutting.add(doc)
                self.guard.documents.add(doc)
        self._last = runs
        if self._cutting and not was:
            self.guard.shortened += 1

    def _charge(self, doc: str, start: int, end: int) -> None:
        size = self._written[end] - self._written[start]
        self._spent[doc] = self._spent.get(doc, 0) + size
        self._charged[doc] = end


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict | list):
        inner: Sequence[Any] = list(value.values()) if isinstance(value, dict) else value
        for v in inner:
            yield from _strings(v)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
