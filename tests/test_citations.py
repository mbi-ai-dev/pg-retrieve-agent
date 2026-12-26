from __future__ import annotations

import time

import pytest

from pg_retrieve_agent.citations import Citer, SourceBook, link, without_marks

DOC = {"collection": "papers", "doc_id": "a", "title": "A", "pages": [3, 4]}


@pytest.fixture
def book() -> SourceBook:
    b = SourceBook(["{url}"])
    b.add("chunk\n1", {**DOC, "chunk_id": "1"}, {"url": "https://example.org/a.pdf"})
    b.add("chunk\n2", {**DOC, "chunk_id": "2"})
    return b


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_citations_are_the_same_however_the_text_is_cut(book: SourceBook, size: int) -> None:
    text = "One [s1]. Both [s1, s2], x[0] and [see](u), none [s9]; open [s"
    citer, sent = Citer(book), ""
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    for piece in pieces:
        out, _ = citer.feed(piece)
        sent += out
    sent += citer.feed("", final=True)[0]
    assert sent == citer.text == "One [s1]. Both [s1][s2], x[0] and [see](u), none ; open [s"
    assert citer.unknown == 1
    marks = [sent[a["start_index"] : a["end_index"]] for a in citer.annotations]
    assert marks == ["[s1]", "[s1]", "[s2]"]


def test_a_citation_carries_page_and_link(book: SourceBook) -> None:
    note = book.annotation(2, 0, 4)
    assert note is not None
    assert note["url"] == "https://example.org/a.pdf"  # known from the other chunk
    assert note["pg_retrieve"]["pages"] == [3, 4]
    assert note["pg_retrieve"]["chunk_id"] == "2"


def test_the_same_source_keeps_its_handle(book: SourceBook) -> None:
    assert book.add("chunk\n1", {**DOC, "chunk_id": "1"}) == "s1"
    assert book.add("chunk\n3", {**DOC, "chunk_id": "3"}) == "s3"
    assert book.new == [1, 2, 3]


def test_link_templates() -> None:
    templates = ["{url}", "https://doi.org/{doi}"]
    assert link(templates, {"doi": "10.1/x"}) == "https://doi.org/10.1/x"
    assert link(templates, {"url": "https://e.org", "doi": "10.1/x"}) == "https://e.org"
    assert link(templates, {"url": "javascript:alert(1)"}) is None
    assert link(templates, {"path": "x"}) is None
    assert link(templates, None) is None


def test_marks_are_removed_in_linear_time() -> None:
    assert without_marks("One [s1]. Both  [s1, s2][s3], x[0]\n\n[s4] end") == "One. Both, x[0] end"
    began = time.perf_counter()
    for text in (" " * 300_000 + "x", "[s1" + " " * 300_000, "[ " * 150_000):
        assert without_marks(text) == text
    assert time.perf_counter() - began < 5  # quadratic, it takes minutes
