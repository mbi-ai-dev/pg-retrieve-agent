"""Dividing a read by page (docs/spec.md 6)."""

from __future__ import annotations

import asyncio
from typing import Any

from pg_retrieve_agent.citations import SourceBook
from pg_retrieve_agent.tools import divide, for_model

Pages = dict[int, tuple[int, int]]


def read(first: int, last: int, pages: list[int] | None, blank: tuple[int, ...] = ()) -> Any:
    lines = [f"{n}\t{'' if n in blank else f'line {n}'}" for n in range(first, last + 1)]
    where = {"collection": "c", "doc_id": "d", "version": "v", "heading_path": ["One"]}
    return {**where, "lines": [first, last], "pages": pages, "text": "\n".join(lines)}


def parts(result: dict[str, Any], pages: Pages, **changed: Any) -> list[tuple[Any, Any]]:
    """The (pages, lines) of the parts, with a core that knows the lines of each page."""

    async def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        number = args["pages"]["from"]
        if number not in pages:
            raise RuntimeError(f"no_page: no page {number}")
        first, last = pages[number]
        return {**read(first, last, [number, number]), **changed}

    found = asyncio.run(divide(call, result))
    joined = "\n".join(p["text"] for p in found)
    assert not found or joined == result["text"]  # nothing lost, nothing twice
    return [(p["pages"], p["lines"]) for p in found]


def test_a_paragraph_over_a_page_break_has_both_pages() -> None:
    found = parts(read(1, 9, [4, 6], blank=(2, 4, 6, 8)), {4: (1, 5), 5: (5, 8), 6: (9, 9)})
    assert found == [([4, 4], [1, 4]), ([4, 5], [5, 6]), ([5, 5], [7, 8]), ([6, 6], [9, 9])]


def test_only_the_lines_that_were_read_count() -> None:
    assert parts(read(5, 8, [4, 5]), {4: (1, 6), 5: (7, 30)}) == [
        ([4, 4], [5, 6]),
        ([5, 5], [7, 8]),
    ]


def test_an_uncertain_stretch_keeps_all_its_pages() -> None:
    # page 5 has no text of its own; lines 3 and 4 may be on any of the three
    pages = {4: (1, 4), 5: (3, 4), 6: (3, 6)}
    assert parts(read(1, 6, [4, 6]), pages) == [
        ([4, 4], [1, 2]),
        ([4, 6], [3, 4]),
        ([6, 6], [5, 6]),
    ]


def test_a_read_that_cannot_be_divided_stays_whole() -> None:
    both = {4: (1, 2), 5: (3, 4)}
    assert parts(read(1, 4, [4, 4]), both) == []
    assert parts(read(1, 4, None), both) == []
    assert parts(read(1, 4, [1, 40]), both) == []  # too many pages to ask for
    assert parts(read(1, 4, [4, 5]), both, version="newer") == []
    assert parts(read(1, 4, [4, 5]), {4: (1, 2)}) == []  # lines 3 and 4 on no page


def test_a_page_longer_than_one_answer_counts_to_its_end() -> None:
    async def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if args["pages"]["from"] == 5:
            page_5: dict[str, Any] = read(3, 4, [5, 5])
            return page_5
        return {**read(1, 1, [4, 4]), "next": {"lines": {"from": 2, "to": 2}}}

    found = asyncio.run(divide(call, read(1, 4, [4, 5])))
    assert [(p["pages"], p["lines"]) for p in found] == [([4, 4], [1, 2]), ([5, 5], [3, 4])]


def test_the_same_chunk_id_in_two_collections_is_two_sources() -> None:
    book = SourceBook(["{url}"])
    hits = [
        {"chunk_id": "c1", "collection": c, "doc_id": "001", "title": c, "lines": [1, 2]}
        for c in ("papers/a", "papers/b", "papers/a")
    ]
    shown = for_model("search", {"hits": hits}, book)["hits"]
    assert [h["handle"] for h in shown] == ["s1", "s2", "s1"]
    note = book.annotation(2, 0, 4)
    assert note is not None
    assert (note["title"], note["pg_retrieve"]["collection"]) == ("papers/b", "papers/b")
