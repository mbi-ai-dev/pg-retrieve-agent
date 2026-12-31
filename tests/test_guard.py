"""The output guard: what a reader gets of restricted text (docs/spec.md 8)."""

from __future__ import annotations

import json
import random
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from conftest import Start
from fake_core import AGENT_TOKEN, PASSAGE, FakeCore
from fake_servers import SOURCE_TOKEN, FakeServer
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo

import scripts
from pg_retrieve_agent.config import GuardConfig
from pg_retrieve_agent.guard import CUT, Guard

WORDS = PASSAGE.rstrip(".").split()


def guard(text: str = PASSAGE, *, rights: str | None = None, **values: Any) -> Guard:
    made = Guard(GuardConfig(open=["cc-by"], **values))
    learn(made, text, rights=rights)
    return made


def learn(made: Guard, text: str, doc: str = "alpha", **more: Any) -> None:
    made.learn({"collection": "c", "doc_id": doc, "title": "On widgets", "text": text, **more})


def through(made: Guard, answer: str, size: int = 7) -> str:
    """The answer after the guard, streamed in pieces."""
    cutter = made.cutter()
    pieces = [answer[i : i + size] for i in range(0, len(answer), size)]
    return "".join(cutter.feed(p) for p in pieces) + cutter.feed("", final=True)


def test_ordinary_wording_passes_unchanged() -> None:
    answer = "The widgets were weighed twice [s1]. They *wrote* it down:\n\n- 12.4 kg [s1], [s2]\n"
    assert through(guard(), answer) == answer
    short = " ".join(WORDS[:20])  # a brief quotation
    assert through(guard(), f'They say "{short}" [s1].') == f'They say "{short}" [s1].'


def test_a_long_run_is_cut_and_its_citation_stays() -> None:
    made = guard(max_chars=10_000)
    out = through(made, f'It says "{PASSAGE}" [s1]. Then I add my own words [s2].')
    assert out == f'It says "{" ".join(WORDS[:25])} {CUT}." [s1]. Then I add my own words [s2].'
    assert made.report() == {"shortened": 1, "documents": ["c/alpha"]}


def test_a_citation_within_a_run_does_not_interrupt_it() -> None:
    marked = " ".join([*WORDS[:15], "[s1]", *WORDS[15:30], "[s2]", *WORDS[30:]])
    out = through(guard(max_chars=10_000), marked)
    assert out == " ".join([*WORDS[:15], "[s1]", *WORDS[15:25], CUT, "[s2]"])


@pytest.mark.parametrize("size", [1, 2, 3, 11, 1000])
def test_the_result_does_not_depend_on_the_pieces(size: int) -> None:
    answer = f"Before. {PASSAGE} After [s1], and well-known [things] with \\alpha = 3."
    assert through(guard(), answer, size) == through(guard(), answer, 5)


def test_layout_case_and_numbers_do_not_hide_a_copy() -> None:
    stored = "\n".join(
        f"{n}\t{line}" for n, line in enumerate(["The com-", "mittee weighed 12 widgets", "",
        "twice in the ﬁne old laboratory near the river before the meeting"], 10)
    )  # fmt: skip
    copied = (
        "THE **committee** weighed widgets, twice; in the 1994 fine old laboratory near the river"
    )
    assert CUT in through(guard(stored, max_words=10), copied)


def test_changing_a_word_now_and_then_does_not_help() -> None:
    changed = " ".join("otherwise" if i % 12 == 11 else w for i, w in enumerate(WORDS))
    made = guard(max_chars=100)
    out = through(made, changed)
    assert CUT in out
    copied = " ".join(WORDS[:11])
    assert out.startswith(copied)
    assert "into one green" not in out
    assert "the final meeting" not in out


def test_the_characters_are_shared_by_the_whole_response() -> None:
    made = guard(max_chars=100)
    first, second = " ".join(WORDS[:16]), " ".join(WORDS[20:36])
    assert through(made, first) == first
    assert CUT in through(made, second)
    learn(made, " ".join(reversed(WORDS)), doc="other")  # another document has its own
    other = " ".join(list(reversed(WORDS))[:16])
    assert through(made, other) == other


def test_open_text_titles_and_tables_are_free() -> None:
    assert through(guard(rights="cc-by"), PASSAGE) == PASSAGE
    title = "A first measurement of the mass of the heavy widget with open data"
    made = guard(max_words=8)
    made.learn({"collection": "c", "doc_id": "t", "title": title, "text": f"# {title}\n\nText"})
    assert through(made, f"See *{title}* [s1].") == f"See *{title}* [s1]."
    table = "| " + " | ".join(f"{n}.5 ± 0.{n}" for n in range(60)) + " |"
    assert through(guard(table), table) == table


def test_unknown_rights_and_every_form_of_result_count() -> None:
    words = " ".join(WORDS)
    hit = {"collection": "c", "doc_id": "a", "title": "T"}
    for content in (
        {"hits": [{**hit, "chunk_id": "x", "snippet": {"text": words}}]},
        {**hit, "rights": "unknown", "text": words},
        {**hit, "parts": [{"text": " ".join(WORDS[:12])}, {"text": " ".join(WORDS[12:])}]},
        {"handle": "s1", "result": {"deep": [{"er": words}]}},
        words,
    ):
        made = Guard(GuardConfig(open=["cc-by"]))
        made.learn(content)
        assert CUT in through(made, words), content


def test_against_a_direct_check() -> None:
    """Whatever the answer is made of, no more than the limits comes through."""
    rng = random.Random(4)
    vocabulary = [a + b for a in ("ba", "ko", "ri", "tu") for b in ("ma", "ne", "so")]
    for _ in range(150):
        text = [rng.choice(vocabulary) for _ in range(120)]
        answer: list[str] = []
        while len(answer) < 90:
            at, size = rng.randrange(100), rng.randrange(1, 40)
            answer += text[at : at + size] if rng.random() < 0.7 else [rng.choice(vocabulary)]
        made = guard(" ".join(text), min_words=4, max_words=9, max_chars=60)
        out = through(made, " ".join(answer), rng.randrange(1, 20))
        copied = 0
        for piece in out.split(CUT):
            words, at = piece.split(), 0
            while at < len(words):
                size = longest(words[at:], text)
                assert size <= 9
                copied += len(" ".join(words[at : at + size])) if size >= 4 else 0
                at += max(size, 1)
        assert copied <= 60


def longest(words: list[str], text: list[str]) -> int:
    """How many of the first words stand in the text in this order."""
    best = 0
    for at in range(len(text)):
        n = 0
        while n < len(words) and at + n < len(text) and words[n] == text[at + n]:
            n += 1
        best = max(best, n)
    return best


# in a turn ----------------------------------------------------------------------------


async def copier(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Reads the chunk and the document, passes a passage on to a tool, and copies it."""
    done = scripts.returns(messages)
    if not done:
        yield scripts.call(0, "get_chunk", chunk_id="c-alpha")
        yield scripts.call(1, "get_document", doc_id="alpha")
    elif len(done) == 2:
        yield scripts.call(0, "search", lex=[PASSAGE])
    else:
        text = str(done[0].content["text"])  # type: ignore[index, call-overload]
        for word in f"It says: {text} [s1] Done.".split(" "):
            yield word + " "


@pytest.fixture
def guarded(start: Start, core: FakeCore, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("TEST_AGENT_TOKEN", AGENT_TOKEN)
    monkeypatch.setenv("TEST_SOURCE_TOKEN", SOURCE_TOKEN)
    token = {"url": core.url, "agent_token_secret": "TEST_AGENT_TOKEN"}

    def go(script: Any, **more: Any) -> Any:
        return start(script, core=token, guard={"open": ["cc-by"]}, **more)

    return go


@pytest.mark.db
def test_a_reader_never_gets_the_restricted_text(guarded: Any, core: FakeCore) -> None:
    core.rights = {"alpha": "unknown"}
    svc = guarded(copier)
    client = svc.client()
    with client.responses.stream(model="widgets", input="Copy it") as stream:
        events = [e.model_dump_json() for e in stream]
        response = stream.get_final_response()
    assert set(core.agent_tokens) == {AGENT_TOKEN}
    text = response.output_text
    assert text.startswith("It says: After the long winter")
    assert CUT in text
    assert text.endswith("Done. ")
    [note] = response.output[-1].content[0].annotations
    assert text[note.start_index : note.end_index] == "[s1]"

    chunk, read, search = (i for i in response.output if i.type == "mcp_call")
    body = json.loads(chunk.output or "")
    assert "text" not in body
    assert body["text_limited"] is True
    assert 100 < len(body["snippet"]["text"]) <= 200
    assert json.loads(read.output or "")["text"] is None
    assert CUT in search.arguments
    found = json.loads(search.output or "")  # the core repeats the query
    assert CUT in found["queries"]["lex"][0]["text"]
    asked = [args["lex"] for name, args, _, _ in core.calls if name == "search"]
    assert asked == [[PASSAGE]]  # the tool itself is called with the original

    end = "before the final meeting in the spring"
    stored = client.responses.retrieve(response.id).model_dump_json()
    items = client.conversations.items.list(response.conversation.id)
    for seen in (*events, stored, *(i.model_dump_json() for i in items)):
        assert end not in seen
    report = response.model_dump()["pg_retrieve"]["guard"]
    assert report == {"shortened": 2, "documents": ["papers/widgets/alpha"]}
    names = [e.name for s in svc.spans.get_finished_spans() for e in s.events]
    assert "guard.redacted" in names
    assert "pg_retrieve_agent.guard.shortened" in svc.metrics.get_metrics_data().to_json()


async def copier_later(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Reads in the first turn and copies in the second, without reading again."""
    questions = sum("Now" in str(p.content) for m in messages for p in m.parts
                    if p.part_kind == "user-prompt")  # fmt: skip
    if questions:
        yield PASSAGE
    elif not scripts.returns(messages):
        yield scripts.call(0, "get_chunk", chunk_id="c-alpha")
    else:
        yield "Read."


@pytest.mark.db
def test_text_of_an_earlier_turn_is_still_guarded(guarded: Any, core: FakeCore) -> None:
    core.rights = {}
    client = guarded(copier_later).client()
    first = client.responses.create(model="widgets", input="Read it")
    second = client.responses.create(
        model="widgets", input="Now copy it", previous_response_id=first.id
    )
    assert CUT in second.output_text


@pytest.mark.db
def test_open_text_is_untouched(guarded: Any, core: FakeCore) -> None:
    core.rights = {"alpha": "cc-by"}
    response = guarded(copier).client().responses.create(model="widgets", input="Copy it")
    assert PASSAGE in response.output_text
    assert json.loads(response.output[0].output)["text"] == PASSAGE
    assert response.model_dump()["pg_retrieve"]["guard"] == {"shortened": 0, "documents": []}


@pytest.mark.db
def test_without_the_guard_nothing_changes(start: Start, core: FakeCore) -> None:
    core.rights = {"alpha": "cc-by"}
    response = start(copier).client().responses.create(model="widgets", input="Copy it")
    assert PASSAGE in response.output_text
    assert set(core.agent_tokens) == {None}
    assert "guard" not in (response.model_dump().get("pg_retrieve") or {})


@pytest.mark.db
def test_shown_reasoning_is_guarded(guarded: Any, core: FakeCore) -> None:
    from pydantic_ai.models.function import DeltaThinkingPart

    async def thinks(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if not scripts.returns(messages):
            yield scripts.call(0, "get_chunk", chunk_id="c-alpha")
        else:
            yield {0: DeltaThinkingPart(content=PASSAGE)}
            yield "Done."

    core.rights = {}
    agent = {"model": "large", "collections": ["papers/*"], "show_reasoning": True}
    response = (
        guarded(thinks, agents={"widgets": agent}).client()
        .responses.create(model="widgets", input="Think")
    )  # fmt: skip
    dumped = response.model_dump_json()
    assert "After the long winter" in dumped
    assert "before the final meeting in the spring" not in dumped


@pytest.mark.db
def test_a_refused_agent_token_is_not_the_users_fault(guarded: Any, core: FakeCore) -> None:
    core.mcp_status = 401
    client = guarded(scripts.plain).client()
    response = client.responses.create(model="widgets", input="Hello")  # and not a 401
    assert response.status == "failed"
    assert response.error
    assert response.error.code == "server_error"


@pytest.mark.db
@pytest.mark.parametrize(("rights", "limited"), [(None, True), ("cc-by", False)])
def test_results_of_a_further_server(
    guarded: Any, core: FakeCore, source: FakeServer, rights: str | None, limited: bool
) -> None:
    async def finds(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        done = scripts.returns(messages)
        if not done:
            yield scripts.call(0, "source_find", name="WEIGHT")
        else:
            content: Any = done[0].content
            yield f"{info.instructions}|{json.dumps(content['result'])} [{content['handle']}]"

    server = {"url": f"{source.url}/mcp", "scope": "internal", "tools": ["find"],
              "auth": "secret", "token_secret": "TEST_SOURCE_TOKEN", "rights": rights}  # fmt: skip
    agent = {"model": "large", "collections": ["papers/*"], "servers": ["source"]}
    svc = guarded(finds, servers={"source": server}, agents={"widgets": agent})
    response = svc.client().responses.create(model="widgets", input="Find it")
    prompt, _, answer = response.output_text.partition("|")
    assert f"Rights of its results: {rights or 'unknown'}." in prompt
    assert (len(response.output[0].output) <= 200) is limited
    assert (CUT in answer) is limited
    assert response.output[-1].content[0].annotations  # the citation stays


def test_an_endless_word_does_not_hold_up_the_service() -> None:
    started = time.perf_counter()
    for piece in ("a" * 50_000, "a-" * 5_000, "[" * 5_000, "1, " * 5_000):
        cutter = guard().cutter()
        assert cutter.feed(piece) + cutter.feed(" end", final=True) == piece + " end"
    assert time.perf_counter() - started < 2
