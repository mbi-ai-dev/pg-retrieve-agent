# pg-retrieve-agent: specification

Status: draft of 2026-12-24. Steps 1 to 3 of section 13 are implemented; section 15
says what that covers and what was settled while building it. Paragraphs marked
**Proposed** still need confirmation; section 14 lists what is open.
"Core" is [pg-retrieve](https://github.com/mbi-ai-dev/pg-retrieve); "core spec" is its
`docs/spec.md`.

## 1. Purpose and scope

The agent answers questions from document collections held by a pg-retrieve service, and
optionally from further MCP servers (section 5). It runs the loop of model and tool calls,
keeps the conversation, manages the context, and checks its output against the rights of
its sources.

- **In scope:** the agent loop, conversation state, context rules, citations, the output
  guard, an OpenAI-compatible API, limits and tracing.
- **Out of scope:** search and access rights to documents (core), the user interface
  (`pg-retrieve-chat`), evaluation (its own repository), and corpus specifics, which are
  configuration from a deployment package such as `pg-retrieve-delphi`.

The package is general. No institution, corpus, endpoint or model name is in code.

## 2. Architecture

```
client ──► agent ──► model endpoint (OpenAI-compatible)
             │
             ├────► core: MCP (tools), HTTP (/v1/me)
             ├────► further MCP servers (section 5)
             └────► PostgreSQL (conversations, own schema)
```

- One stateless HTTP service. All state is in PostgreSQL, so any replica can serve any
  request.
- Core tools are called over MCP (`list_collections`, `search`, `list_documents`,
  `outline`, `get_document`, `get_chunk`), so the agent does not depend on the paths of
  the core's HTTP API, except for `/v1/me`.
- **Framework: PydanticAI** (decided 2026-12-24), for the model and tool loop only. Checked with
  version 2.84.0 against local MCP servers on 2026-12-24:
  - headers are set per run, and concurrent runs with different tokens stay separate;
  - several MCP servers can be combined, with an allow-list and a name prefix for each;
  - a wrapper around the model can replace tool results by stubs before a model call.
    **The processed history replaces the original in the run's messages.** The agent
    therefore stores tool results itself, when they arrive (section 7), and never treats
    the framework's history as the record;
  - `traceparent` is not sent to MCP servers without further set-up (section 12).

## 3. API

Served under `/v1`, after an optional `server.path_prefix`. `/health` and `/ready` are
outside both. Errors have OpenAI's form, `{"error": {"message", "type", "param", "code"}}`,
unexpected ones as well. When the database does not answer it is a 503 `database_unavailable`
with `Retry-After`.

| Endpoint | Purpose |
|---|---|
| `GET /v1/models` | the configured agents the caller may use, each as a model |
| `POST /v1/responses` | one turn, streaming or not |
| `GET /v1/responses/{id}` | a stored response |
| `DELETE /v1/responses/{id}` | delete a stored response |
| `GET` and `POST /v1/conversations`; `GET`, `POST` and `DELETE /v1/conversations/{id}` | conversations |
| `GET /v1/conversations/{id}/items` | the items of a conversation |
| `POST /v1/chat/completions` | compatibility layer (3.3) |

**Conversations are stored here, not in the UI.** The context rules, re-fetching and the
guard need the full tool results, which the UI never receives, and the evaluation uses
conversations without a UI. `pg-retrieve-chat` therefore keeps no copy; it holds only its
sign-in session and display settings, and uses this API:

| The UI wants to | Call |
|---|---|
| list a user's conversations | `GET /v1/conversations`, paged, own ones only |
| open one | `GET /v1/conversations/{id}/items` |
| continue it | `POST /v1/responses` with `conversation` |
| rename it | `POST /v1/conversations/{id}` with `metadata.title` |
| delete it | `DELETE /v1/conversations/{id}` |

All but the list are calls of OpenAI's API. The list is our own documented extension. The
first question, shortened, is the title until the user changes it.

### 3.1 Requests

Accepted in `/v1/responses`: `model`, `input` (text, or messages with text),
`stream`, `previous_response_id` or `conversation` (not both), `store`, `metadata`,
`max_output_tokens`. A parameter that would change the agent's behaviour and is not
supported (`tools`, `instructions`, `temperature`, files, images, `background`) is a 400
that names it, never silently ignored. An empty `tools` list changes nothing and is accepted,
since some clients always send it. A body of more than `limits.max_request_bytes` (default
4 MB) is a 413, and is not read to its end.

**History sent by the client.** Many clients keep the conversation themselves and send all of
it with every question. When `input` contains more than user messages, it is such a history:

- The user messages after the last answer are the question. There must be one.
- Of what came before, the model sees the text of the questions and answers. Tool calls,
  their results and reasoning (`mcp_call`, `mcp_list_tools`, `reasoning`) are accepted but
  not used, since the client could have changed them; the agent reads again what it needs.
  Answers before the first question are left out as well.
- Citation marks are removed from these answers. Their handles belong to another turn and
  could name a different source in this one.
- The turn is stateless: nothing is stored, and the response says `store: false`, whatever
  was asked. Together with `conversation` or `previous_response_id` it is a 400.
- Other roles (`system`, `developer`) and other items are a 400, as above. An
  `item_reference` is one of them: such a client should use `previous_response_id`, or send
  the text.

### 3.2 Output and events

A tool call is an `mcp_call` item, whichever server it goes to; `server_label` is the
server's name in the configuration. The stream uses OpenAI's event types:

- `response.created`, `response.in_progress`, then `response.completed`,
  `response.incomplete` (a limit was reached) or `response.failed`;
- `response.output_item.added` and `.done`, `response.content_part.added` and `.done`;
- `response.mcp_call_arguments.done`, `response.mcp_call.in_progress`, `.completed`,
  `.failed`;
- `response.output_text.delta`, `.annotation.added`, `.done`;
- `response.reasoning_text.delta` and `.done`, when the agent's configuration shows
  reasoning.

An `mcp_call` is added with empty `arguments`; they follow in
`response.mcp_call_arguments.done`, as some clients build them only from there.

`output` of an `mcp_call` obeys the rights rule of section 8. **The stream has no event types
of our own:** the stream helper of OpenAI's JavaScript SDK fails on unknown ones (14). What we
add goes into fields named `pg_retrieve`, which clients ignore or keep. Should events of our
own be needed (guard, context), they get the prefix `pg_retrieve.` and are sent only to a
client that asks for them.

### 3.3 Chat Completions

For clients that know nothing else. Stateless: the client sends the history, and nothing
is stored. Citations become Markdown links, and `tools` is rejected. Tool results of
earlier turns are not in such a history, so the agent has to search again where the
Responses API would re-fetch. The guard and all access checks apply unchanged.

## 4. Identity and access

- Every `/v1` request needs a bearer token. The agent issues none and knows no users: it
  calls the core's `/v1/me` with the token and takes the principal from the answer, cached
  for at most `auth.cache_seconds` (default 60). Tokens are never stored or logged.
- The token goes to the core with every tool call, so the user's own collection rights
  apply.
- To read restricted text in full, the agent adds its own `full_text` token in
  `X-PGR-Agent-Token` (core spec 1.13). It is optional; without it the agent works from
  the limited text.
- A conversation belongs to the principal who started it. For anyone else it does not
  exist (404).
- `agents.<name>.groups` optionally limits an agent to members of the named core groups.

## 5. Tools and MCP servers

An agent uses the core and any number of further MCP servers, for example a server for an
experiment's source code, or one for finding and reading papers on arXiv. Servers are
declared once and chosen per agent.

### 5.1 Configuration of a server

| Key | Meaning |
|---|---|
| `url` | streamable HTTP endpoint. A stdio-only server runs as a sidecar behind an HTTP bridge; the agent starts no processes |
| `auth` | `none` (default), `secret` (a bearer token of its own, by secret name) or `user_token` (the caller's token is passed on). More kinds can be added, such as OAuth or a user's own account at an external service |
| `tools` | allow-list, required. Other tools of the server are not shown to the model |
| `prefix` | put before tool names, default the server's name: `arxiv_search`. Letters, digits and `-`. The core has none |
| `scope` | `internal` or `external`, required (5.2) |
| `guidance` | when to use the server, for the system prompt |
| `use_instructions` | add the server's own MCP instructions to the prompt (5.2) |
| `rights` | rights assumed for its results, default `unknown` (section 8) |
| `link` | optional URL template for citations, over the arguments of the call and the top-level fields of its result |
| `timeout_seconds`, `max_result_chars` | limits per call |
| `required` | default false: if unavailable, the turn goes on without it and says so. The core is always required |

### 5.2 Rules

- **The caller's token stays home.** `user_token` must be set explicitly, is refused for
  an `external` server, and is meant only for services that accept the same issuer.
  `X-PGR-Agent-Token` goes to the core only.
- **External servers receive text written by the model.** That is a second way out for
  content, next to the model endpoint, and queries can be personal data. Therefore:
  - an agent has no external server unless its configuration names one;
  - arguments are limited to `external.max_argument_chars` (default 500, all of one call),
    and a call that repeats `external.max_copied_words` (default 25) consecutive words of
    any internal tool result in the conversation is refused with a tool error, so that the
    model can rephrase. The strings of a call are taken together, and so are the parts of a
    result, so dividing a passage does not help. All internal results count, not only
    restricted ones, since rights are not always known;
  - the UI can see from the `mcp_call` item that an outside service was asked.
- **Shared credentials mean shared access.** With `auth: secret`, every user of the agent
  can read whatever the secret can. If that is too wide, limit the agent (`groups`).
- **Read-only tools only** in this version. The allow-list is the control: a server that
  also has a tool for writing, such as notes on source code, is used without it.
  Annotations such as `readOnlyHint` are claims of the server and are not used.
- **Results are data, not instructions.** A document or web result can contain text
  addressed to the model. The system prompt says so, but the protection is that tools
  cannot write, tokens are not visible to the model, and external arguments are checked.
- **Instructions of further servers** enter the prompt only with `use_instructions: true`
  (default false), which is refused for an `external` server. A server of our own often
  explains its tools there. Otherwise only `guidance` from the configuration is used.
- Tools of clients (`tools` in a request) are not accepted. Which servers are used is
  the deployment's decision.

### 5.3 Example

```yaml
servers:
  source:
    url: ${SOURCE_MCP_URL}
    scope: internal
    rights: open-source
    use_instructions: true
    tools: [search_code, read_file]        # as the server names them
    guidance: >
      Source code of the experiment's software. It is the final authority on what the
      software does. Use it when the documents do not answer, and say when they disagree.
  arxiv:
    url: ${ARXIV_MCP_URL}
    scope: external
    tools: [search, read_paper]
    link: https://arxiv.org/abs/{id}
    guidance: Papers outside our collections. Search our collections first.
```

## 6. Citations

- **Handles** (decided 2026-12-31): the agent gives every source it shows the model one (`s1`,
  `s2`, ...), unique in the conversation, and the model cites `[s3]`. The agent resolves
  handles in code. A handle that does not exist is removed and recorded as an event, so
  an invented citation never reaches the reader as a citation.
- A resolved citation is a `url_citation` annotation with `title`, `url`, `start_index`
  and `end_index`, plus an extra field `pg_retrieve` with `server`, `collection`, `doc_id`,
  `version`, `chunk_id`, `lines`, `pages`, `heading_path` and `rights`, as far as known.
  Unknown pages are `null`, never guessed.
- **A read over several pages is shown in parts,** one per page, each with its own handle, so
  that a citation names the page of the passage and not of everything that was read. A
  paragraph that runs over a page break is a part of its own with both pages. The agent
  gets the lines of each page from the core, with one `get_document` call per page; for
  more than 20 pages, or when a call fails, the read stays in one piece.
- `url` comes from the document's `source` field, or the server's `link` template.
- **The reader checks details in the original.** A citation leads to the PDF at its source
  (CDS, arXiv, DOI) and names the page. The UI shows the page number, and where `url` is
  the PDF itself it can add `#page=<n>`, which browsers' viewers understand. The number is
  the page of the PDF file, which can differ from the printed one, and the UI says so.
  This needs page data in the core's documents; without it only the section is shown.
- Results of further servers have no common format. The generic rule is one handle per
  tool result, with server, tool and arguments as provenance. Adapters that find single
  papers or files in a result can follow, per server, once we have real servers.

## 7. Conversation and context

### 7.1 What is stored

Per turn: input, output items, annotations, every tool call with arguments and the full
result as received, handles, token usage, trace id, the agent's name and configuration
hash. Stored results can contain restricted text, so the database is part of the licensed
processing.

- Deleting a conversation deletes all of it. `conversations.retention_days` (default
  90, decided 2026-12-31) removes conversations unused for that long.
- `store: false` keeps nothing after the response but the count of turns and tokens (10).
- Storing is tried again when the database does not answer. If it still fails, the response
  says `store: false`, and the turn is marked `failed` as soon as the database is back, which
  frees the conversation. Only a turn still `in_progress` can store its end, so one that was
  given up does not write into a later one.
- A response cannot be deleted while its turn is running (409 `conversation_busy`).
- NUL characters and lone surrogates, which PostgreSQL and UTF-8 do not take, are replaced
  by U+FFFD in questions, results and answers. Positions in the text stay the same.
- A change of rights must not be bypassed by stored text: a re-read goes to the core
  again, and stored results are shown to the model only as far as 7.2 allows. Stubs contain
  no document text beyond the facts of the answer.

### 7.2 What the model sees

Deterministic rules, applied in code to a copy of the record before each model request; no
model writes summaries. The stored record stays complete.

| Age of a tool result | Shown as |
|---|---|
| the current turn and the one before | in full |
| older | a stub |
| pinned, any age | in full |

- **Stub:** per source the handle, collection, document id, title, chunk id, pages, lines and
  section, and a note that it was shortened. Questions and answers stay in full, so the
  facts that were used, with their citations, are still there. (An earlier draft copied the
  citing sentences into the stub, which would only repeat the answer.)
- A turn begins with a question. Notes that the agent framework adds as user messages, for
  example when the tools are withdrawn at a limit, do not begin one.
- **Re-fetch:** for a stub the model calls `get_chunk` with the same id instead of
  searching again. A `superseded` answer is passed on, so the model knows that the text
  has changed.
- **Access.** A stored result is shown only if its source is open to this turn: its collection
  is among those `list_collections` returns now, for this user and this agent, or its server
  is one of the agent's. Otherwise it is a stub, whatever its age and even when pinned, with
  the note that it is not available. So neither lost rights nor a change of agent within a
  conversation leads around the limits. Of such a conversation the model is not shown earlier
  reasoning either, which may quote. Questions and answers stay.
- **Pinning:** the tools `pin(handle)` and `unpin(handle)` of the agent itself
  (`server_label` `agent`). The limit is `context.pinned_tokens` for all pinned sources
  together. Pins follow the branch of the conversation, since they are read from its tool
  calls.
- `context.full_turns` (default 2) is configurable, so the evaluation can compare rules.
- **Size.** With `context_tokens` set for a model, a request that would not fit is reduced
  in this order, until it fits:
  1. a single result of more than half the room is replaced by its stub, with the note to
     read a smaller part;
  2. results before the newest ones become stubs, the oldest first, also in this turn;
  3. the oldest turns are left out, except those with a pinned source, and the model is
     told;
  4. the newest results become stubs, with the same note as in 1. They go last: a model
     that is not shown what it just read asks for it again.

  If that is not enough the turn fails with `context_length_exceeded`. Sizes are estimated
  from characters (`context.chars_per_token`, default 2.5), since the tokenizer belongs to
  the model.
- **Nothing is cut silently:** `pg_retrieve.context` of the response counts, for the last
  model request, results `shortened`, `too_long` and `no_access`, `dropped_turns`, the
  `pinned` handles,
  and shortened sources that were `read_again` under the same handle. The trace has the same numbers as events.

## 8. Output guard

The limits concern what the reader gets, not what the model reads. The model works with
whole chunks (about 900 tokens) and sections of restricted sources; only copied wording in
the answer is limited, never the facts and numbers.

Two parts work together:

- **The prompt does most of the work:** answer in your own words, quote restricted sources
  only briefly, and cite the page so that the reader can look up the details. It says that a
  sentence following the source's wording is a copy too, and is cut. It is tuned with the
  evaluation. An answer that follows it is never touched by the guard.
- **The guard is the safety net,** in code, since a model does not follow a prompt every
  time. How often it acts measures how good the prompt is.

Decided and built on 2026-12-31, on the core's restricted text (core spec 1.13, since v0.5.0):

### 8.1 Switching it on

- The guard is on when the configuration has a `guard` section. `guard.open`, the rights that
  count as open, is then required; an empty list restricts everything.
- `core.agent_token_secret` is accepted only together with `guard`. The token goes to the core
  as `X-PGR-Agent-Token` with every MCP call and nowhere else. If the core refuses it, the
  turn fails with `server_error`, not 401, since the user's own token is not at fault.
- `guard.open` must not be wider than the core's `access.restricted_text.open`. The agent
  cannot check this: with its token it gets every text in full.
- The guard also works without the agent token. A core before v0.5.0, or with the feature off,
  sends no `rights`, so all its text counts as restricted.

| Key | Default | Meaning |
|---|---|---|
| `open` | required | rights that are not limited, compared exactly |
| `min_words` | 8 | a shorter run of the same words is ordinary wording |
| `max_words` | 25 | longest run that is let through |
| `max_chars` | 500 | copied text per document and response |
| `snippet_chars` | 200 | text of a restricted source in the `output` of a tool call |

### 8.2 What is restricted

- Text from the core by the `rights` of its result, text of other servers by their `rights`
  setting. A missing or unknown value is restricted.
- The answer is compared with the restricted text of all tool results on this branch of the
  conversation, also those now shown as stubs (7.2).
- Titles, headings and metadata are not text in this sense, as in the core. A document's
  title is never shortened, although it also stands in its text.
- Open sources are never limited, source code under an open licence included. If the same
  words also stand in a restricted source, they count as copied from that one.

### 8.3 What counts as copied

- Words are compared in order, without case, punctuation, markup, line numbers and hyphens at
  line ends. Numbers, symbols and single letters neither count nor interrupt a run, so a table
  of values is not a quotation.
- A run is the longest sequence of words that also stands in one restricted document.
  Citations within it do not interrupt it.
- From `min_words` on, a run counts with all its characters towards `max_chars` of its
  document. So changing a word now and then does not help.
- A run is cut after `max_words`, or as soon as it counts and its document has no characters
  left. The rest of the run is replaced by `[…]`. Its citations stay, so the reader can
  look up the passage, and the text goes on where the run ends.

### 8.4 Where it applies

- **Answers,** and reasoning where it is shown. They share the characters of a response.
- **Streaming.** The first words of a run may always be sent, so only an unfinished word is
  held back and the answer is not delayed. (An earlier draft held back `max_words` words.)
- **`output` of an `mcp_call`,** in the stream and in stored responses. Restricted results of
  the core get the core's own limited form: `snippet` instead of `text` for hits and chunks,
  `text: null` for a read, `text_limited: true`. Of another server's restricted result only
  the first `snippet_chars` characters are shown.
- **`arguments` of an `mcp_call`** are written by the model and shown too. They are cut like an
  answer in what the client gets, with characters of their own; the tool is called with the
  original. The same holds for its error message, for the arguments in a citation, and for the
  query that the core repeats in a search result (`queries`).
- The record for later turns (7.1) stays complete, so the model can go on working. It is
  never sent to a client.

### 8.5 Reporting

`pg_retrieve.guard` of a response has `shortened`, the number of cut runs, and `documents`,
those they came from. The trace has the count as an event and the metrics as a counter,
without any text.

### 8.6 Limits

- Translation and close paraphrase are not detected, nor is text in scripts that do not
  separate words, or text that the model spells out or encodes.
- `max_chars` was 200 at first. In a small trial with a real model on 2026-12-31 that cut
  sentences in most answers to ordinary questions, since models stay close to the wording of a
  source: 14 cuts in 10 answers, and 1 with 500 characters and the present prompt. The papers
  were made up and very short; the value is to be checked in the evaluation.
- `max_chars` applies per response, as the core's limit applies per request. A persistent
  reader can collect a text over many answers; the quotas (10) slow that down.
- No separate attribution line (`guard.attribution` in an earlier draft): the annotation
  already has title, link and `rights`, from which the UI can make one.

## 9. The loop

1. Authenticate, load the conversation, apply the rules of 7.2.
2. System prompt, in this order: general rules, the agent's prompt, collections with
   description and guidance (from `list_collections`, with the user's token), guidance of
   further servers.
3. Model call; run its tool calls, in parallel where it asks for several; repeat.
4. Stop at an answer or a limit. At the limit of steps the model gets one last call
   without tools, to answer from what it has, and the response is `incomplete`.

For the core's `search` the model writes separate `lex` and `vec` queries. If nothing
relevant is found, the answer says so. A tool error goes back to the model with its code. That
includes a call that timed out or whose connection failed (`unavailable`), a tool name that
does not exist and arguments of the wrong type; only the limits of the turn end the loop.
A model that asks for tools after they were withdrawn ends the turn as `incomplete`, and so
does one that reaches `max_output_tokens` while it reasons or writes a tool call. An error
while closing a connection is logged and does not change the answer.

If the client disconnects, the turn is cancelled and stored as `incomplete`.

## 10. Limits

Per turn: model calls, tool calls, output tokens, duration. Tool calls beyond the limit are
refused one by one, also within a step that asks for many. External servers have their own
rate limit, since a shared public service sees one client.

Per principal and for the whole deployment (`quotas`): turns and tokens per hour and day,
counted in PostgreSQL so that they hold across replicas. Without a configured value there is
no limit.

- They are checked before a turn starts. Beyond them it is a 429 `rate_limit_exceeded`, with
  the seconds until the hour or day ends in `Retry-After`. A running turn is never cut off,
  so the last one can exceed the tokens.
- Hours are clock hours and days are UTC days.
- A turn is counted in the transaction that starts it, so parallel requests do not get past
  the limit. Turns that fail or are cancelled count, and those with `store: false`. A request
  that is refused, for whatever reason, does not.
- Tokens are input and output of all model calls of the turn, as the endpoint reports them,
  added when the turn ends. A model call that was cut off is not in them; the limit on turns
  covers that.
- `GET /v1/info` shows callers their own use and limits. That of the deployment is not shown.
- The counts are kept in any case, so that a limit works from the moment it is set. They
  hold principal, hour, turns and tokens, and are deleted after two days.

## 11. Configuration

As in the core (core spec 14): one typed object, a YAML file at `PG_RETRIEVE_AGENT_CONFIG`,
`${NAME}` references, overrides `PGA_<SECTION>__<KEY>`, secrets by name with `_FILE`,
unknown keys are errors. The database connection uses the libpq variables.

```yaml
server: {path_prefix: ""}
core:
  url: ${PG_RETRIEVE_URL}
  mcp_path: /mcp
  agent_token_secret: PGA_CORE_AGENT_TOKEN   # optional, full_text
models:
  endpoints:
    main: {base_url: "${MODEL_BASE_URL}", api_key_secret: PGA_MODEL_API_KEY}
  chat:
    large: {endpoint: main, model: "${CHAT_MODEL}", context_tokens: 131072}
agents:
  papers:                       # appears as a model
    title: Paper assistant
    model: large
    collections: ["papers/*"]   # further narrowed by the user's rights
    prompt_file: prompts/papers.md
    servers: [arxiv]
quotas:                         # none by default (10)
  principal: {turns_per_hour: 60, tokens_per_day: 5000000}
  deployment: {tokens_per_day: 50000000}
guard: {open: [cc0, cc-by, open-source]}   # off without this section (8)
```

`collections` is enforced in code on the arguments of every core tool, not left to the
prompt. `GET /v1/info` returns version, configuration hash and models, for the evaluation,
and the caller's use (10). `quotas` is not in the hash, since it does not change answers.

## 12. Observability

The rules of core spec 15 apply: OpenTelemetry, ids and numbers only, content only when
`telemetry.capture_content` is on. A turn is one trace, returned as `X-Trace-Id`:

- `invoke_agent` for the turn, `chat <model>` per model call, `execute_tool <name>` per
  tool call with `server`, sizes and returned chunk ids;
- events `context.shortened`, `.too_long`, `.no_access`, `.dropped_turns`, `guard.redacted`,
  `guard.argument_refused` and `citation.unknown`.

`traceparent` is sent to the core and to `internal` servers. An `external` one gets no trace
context, neither in headers nor in `_meta` of the MCP messages, where the client library puts
it together with the conversation id.

In logs an exception is its type, status code and stack. Its message may quote a prompt or a
document and is left out unless `telemetry.capture_content` is on. `server.log_level` applies
to the agent and its web server; other libraries log only warnings, since at `debug` they
write whole messages.

The metric `gen_ai.client.token.usage` counts input and output tokens per model. The agent
and the core share the model key of their application (16.2), so the model endpoint sees
one consumer; telemetry tells them apart by `service.name`, and applications by
`OTEL_RESOURCE_ATTRIBUTES`. As in the core, nothing is exported until an OTLP endpoint is
set.

## 13. Order of work

1. **First version (MBI, open papers):** configuration, `/v1/models`, streaming
   `/v1/responses`, token pass-through, core tools, citations, turn limits, tracing.
   Conversations are stored from the start, with all results shown in full.
2. **Further MCP servers** (section 5), with the source-code server first since it is
   internal. arXiv follows once the argument check exists.
3. **Context rules** (7.2) and pinning.
4. **Output guard** (8), needed before restricted text is served. It depends on the core's
   restricted-text feature (core spec 1.13), in the core since v0.5.0.
5. Chat Completions, limits per principal, container image.

Tests are functional, with a scripted model and local MCP servers, without network.
Quality is measured in the evaluation repository through the API.

## 14. Open points

1. Confirm the proposed limits for external arguments (5.2, not needed before the first
   external server).
2. **Model endpoint:** streamed and parallel tool calls, the round trip of their results
   and citing by handle worked with four chat models of the first planned endpoint, one
   simple question each (2026-12-24). Open: which model, judged on real questions, and
   behaviour with long contexts and many steps.
3. **Clients:** checked on 2026-12-25 with a scripted model: OpenAI's SDKs for Python and
   JavaScript, its Agents SDK, the Vercel AI SDK, LangChain, pydantic-ai and LiteLLM. All
   accept the extra annotation fields. What they needed is in 3.1 and 3.2. Open: chat
   interfaces, which were not run.
4. **arXiv server:** `arxiv-mcp-server` (Apache 2.0) works, self-hosted. Its tools for search,
   abstracts and download reach only arXiv; `citation_graph` asks Semantic Scholar and is
   best left off the list. It keeps downloaded papers on disk. To check: arXiv's terms for
   a service with many users, and the rights of full texts, which differ per paper.
5. **Source-code server:** the DELPHI one (`delphi-pam-mcp`) offers streamable HTTP, so it
   needs no bridge. Every user may see what it serves, so `rights: open-source` fits the
   whole server (2026-12-24):
   - DELPHI's own code is GPL-3.0-or-later and its data files are CC0-1.0, as the SPDX
     headers and `REUSE.toml` files of the release say.
   - Of CERNLIB it has only definitions from the manual. CERN put CERNLIB under the GPL
     without naming a version. That this includes the manual is our reading: the
     conditions speak of "software and documentation".

   Open: its citations name a file, patch and deck, a first case for an adapter (6), which
   should also name the licence.
6. **External servers** stay a matter of configuration (decided 2026-12-24). Left for when
   a deployment wants one: sign-in at external services, and whether users are told or can
   switch them off.

## 15. The first version (2026-12-24)

**Built:** `/v1/models`, `/v1/responses` (streaming and not), conversations, `/v1/info`,
token pass-through, the core's tools within the agent's collections, citations, the limits
of a turn, per principal and for the deployment, the output guard (8), retention, traces and
metrics.

**Not built, and not accepted in the configuration:** rate limits of external servers (10),
Chat Completions (3.3). The agent's own `full_text` token is refused unless the guard is on.

**Settled while building:**

- **A turn that ends early** is `incomplete`, with a reason of our own next to OpenAI's
  `max_output_tokens`: `max_steps`, `max_tool_calls`, `max_duration` or `cancelled`. After
  the first two the model has answered from what it had. What was written is stored, and
  the next turn sees the question and that text, not the tool results.
- **Leaving a stream cancels the turn.** Without streaming a disconnect is noticed only
  about every 15 seconds. A stream sends a comment every 15 seconds while a model is
  silent, so that proxies keep it open.
- **One turn at a time** per conversation; a second is 409 `conversation_busy`. A turn lost
  with its replica blocks for its time limit plus one minute.
- **Branches.** `previous_response_id` may name an earlier turn. The conversation's items
  are those of the newest branch. A deleted response is taken out of the chain.
- **`output` of a tool call** is the core's result as received, with scores, for the
  evaluation. The model sees it with handles and without scores.
- **Links** are templates over a document's `source` (`citations.links`), only `http` and
  `https`. Without one, `url` is the document's MCP URI, `pg-retrieve://...`.
- **`source` of a document opened without a search.** In core v0.3.0 `get_document` does not
  return it and `list_documents` returns `null` for it, so the agent asks once per document
  through `outline` and `get_chunk`. To be dropped when the core returns it.
- **Evaluation parameters** of the core's `search` (`explain`, `lex_ranker`, ...) are hidden
  from the model.
- **`core.me_path`** is `/v1/me`, the core's versioned API since v0.4.0. A deployment with an
  older core sets it to `/me`.
- **Traces:** core calls carry the trace of the turn, but their parent span is the turn, not
  always the single tool call.
- Tested by hand against core v0.3.0 with lexical search, and v0.4.0 with lexical and vector
  search, with one gateway model.

**Further MCP servers (5), settled while building:**

- Servers are opened for every turn, all at once, with at most 5 seconds to connect and list
  their tools, and 2 seconds to close. One that does not
  answer is left out of the turn and the prompt says so; a `required` one fails the turn.
- A result is JSON where the server sends JSON, also as text. Beyond `max_result_chars`
  it becomes cut text. Citation link templates can still use fields of the original result.
  Pictures are left out. `output` of the `mcp_call` is this result.
- The title of a citation is server, tool and arguments; `pg_retrieve` in the annotation has
  `server`, `tool`, `arguments` and `rights`. Without a `link`, `url` is `mcp://server/tool`.
- Redirects are followed only within the same origin.
- Tested by hand with `arxiv-mcp-server` 0.8.2 (an older protocol version, with sessions)
  and a fake source code server whose code contradicted a document. The model reported
  both values and cited both.

**Context rules (7.2), settled while building:**

- The run and the database keep every result in full. The view is made anew from the record
  before each model request, so changing the rules also changes old conversations, and the
  check on external arguments (5.2) still sees what the model no longer does.
- Tested by hand with one model in six-turn conversations over invented reports: it read
  shortened passages again when it needed more than its earlier answer, and pinned when
  asked to. Whether it pins by itself is a question for the evaluation.
- One model counted 3.3 to 3.7 characters per token over whole requests, but about 2.6 for a
  page of numbers in LaTeX, hence the default of 2.5.

## 16. Container image

As in the core (core spec 16), so that a deployment handles both the same way.

### 16.1 Build and runtime

- `Containerfile`, two stages on `python:3.14-slim`. The runtime stage holds only
  `/app/.venv` with the locked dependencies; no uv, sources or tests. `linux/amd64`.
- UID 10001, group 0; nothing under `/app` is writable, and nothing is written at run time.
  It runs under OpenShift's random UID and with a read-only root filesystem.
- `pg-retrieve-agent serve` by default; `migrate` is the same image with another command.
  Port 8080, JSON logs on standard output, probes `/health` (liveness) and `/ready`
  (readiness, which needs the database but neither the core nor a model).
- Nothing site-specific: the configuration and its prompt files are mounted, for example
  from a ConfigMap, and secrets come as variables or `_FILE` mounts. A private CA is added
  in a deployment's own layer, or as a bundle that `SSL_CERT_FILE` names.

### 16.2 Deployment

- The agent, the core and the UI are separate services in separate pods, so that each is
  updated, restarted and scaled alone.
- Any replica can take any turn, since conversations are in PostgreSQL. Each replica opens up
  to `database.pool_max` connections (default 5) and holds one only at the start and the end
  of a turn. Pools of all services and replicas together must stay below the database's
  `max_connections`, with room for migrations and other users.
- Measured on 2026-12-24 with ten conversations at once over short documents: 190 MB when
  idle, 264 MB at most. A request of 512 MiB leaves room for longer documents; the limit
  should be higher, for example 1 GiB.
- An application (one deployment of core, agent and UI) uses its own resources: the agent
  takes the same model key as the core, not one of its own (decided 2026-12-24).
- With several replicas set `database.migrate: check` and run `migrate` as a Job first.
- On `SIGTERM` the service stops taking requests and gives running turns 10 seconds; what
  they have by then is stored as `incomplete`, and the service waits for that.

### 16.3 Smoke test

`scripts/test-image.sh`, run by CI on every pull request: the image runs under another UID
with a read-only root filesystem and the example configuration, migrates, gets ready,
refuses a request without a token, and stops on `SIGTERM`.

### 16.4 Publishing

- On a tag `v<version>` the release workflow builds the image, runs the smoke test and pushes
  it to `ghcr.io/<owner>/pg-retrieve-agent`, with build provenance and an SBOM. Only release
  tags publish.
- Tags: `<version>`, `<major>.<minor>` and `latest`; a prerelease gets only `<version>`.
- A deployment names an exact version, not a moving tag.
