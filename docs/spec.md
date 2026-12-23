# pg-retrieve-agent: specification

Status: draft of 2026-12-24. Nothing here is implemented. Paragraphs marked **Proposed**
are choices made in this draft that still need confirmation; section 14 lists what is open.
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
             ├────► core: MCP (tools), HTTP (/me)
             ├────► further MCP servers (section 5)
             └────► PostgreSQL (conversations, own schema)
```

- One stateless HTTP service. All state is in PostgreSQL, so any replica can serve any
  request.
- Core tools are called over MCP (`list_collections`, `search`, `list_documents`,
  `outline`, `get_document`, `get_chunk`), so the agent does not depend on the paths of
  the core's HTTP API, except for `/me`.
- **Proposed framework: PydanticAI**, used for the model and tool loop only. Checked with
  version 2.84.0 against local MCP servers on 2026-12-24:
  - headers are set per run, and concurrent runs with different tokens stay separate;
  - several MCP servers can be combined, with an allow-list and a name prefix for each;
  - a history processor can replace tool results by stubs before a model call.
    **The processed history replaces the original in the run's messages.** The agent
    therefore stores tool results itself, when they arrive (section 7), and never treats
    the framework's history as the record;
  - `traceparent` is not sent to MCP servers without further set-up (section 12).

## 3. API

Served under `/v1`, after an optional `server.path_prefix`. `/health` and `/ready` are
outside both. Errors have OpenAI's form, `{"error": {"message", "type", "param", "code"}}`.

| Endpoint | Purpose |
|---|---|
| `GET /v1/models` | the configured agents the caller may use, each as a model |
| `POST /v1/responses` | one turn, streaming or not |
| `GET /v1/responses/{id}` | a stored response |
| `DELETE /v1/responses/{id}` | delete a stored response |
| `POST /v1/conversations`, `GET` and `DELETE /v1/conversations/{id}` | conversations |
| `GET /v1/conversations/{id}/items` | the items of a conversation |
| `POST /v1/chat/completions` | compatibility layer (3.3) |

OpenAI's API has no call that lists a user's conversations, which a chat UI needs.
**Proposed:** `GET /v1/conversations` as a documented extension, paged, own ones only.

### 3.1 Requests

Accepted in `/v1/responses`: `model`, `input` (text, or user messages with text),
`stream`, `previous_response_id` or `conversation` (not both), `store`, `metadata`,
`max_output_tokens`. A parameter that would change the agent's behaviour and is not
supported (`tools`, `instructions`, `temperature`, files, images, `background`) is a 400
that names it, never silently ignored.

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

`output` of an `mcp_call` obeys the rights rule of section 8. Events of our own (guard,
context) have the prefix `pg_retrieve.` and can be ignored by any client; whether common
clients do ignore unknown types is to be checked.

### 3.3 Chat Completions

For clients that know nothing else. Stateless: the client sends the history, and nothing
is stored. Citations become Markdown links, and `tools` is rejected. Tool results of
earlier turns are not in such a history, so the agent has to search again where the
Responses API would re-fetch. The guard and all access checks apply unchanged.

## 4. Identity and access

- Every `/v1` request needs a bearer token. The agent issues none and knows no users: it
  calls the core's `/me` with the token and takes the principal from the answer, cached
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
| `auth` | `none` (default), `secret` (a bearer token of its own, by secret name) or `user_token` (the caller's token is passed on) |
| `tools` | allow-list, required. Other tools of the server are not shown to the model |
| `prefix` | put before tool names, default the server's name: `arxiv_search`. The core has none |
| `scope` | `internal` or `external`, required (5.2) |
| `guidance` | when to use the server, for the system prompt |
| `use_instructions` | add the server's own MCP instructions to the prompt (5.2) |
| `rights` | rights assumed for its results, default `unknown` (section 8) |
| `link` | optional URL template for citations |
| `timeout_seconds`, `max_result_chars` | limits per call |
| `required` | default false: if unavailable, the turn goes on without it and says so. The core is always required |

### 5.2 Rules

- **The caller's token stays home.** `user_token` must be set explicitly, is refused for
  an `external` server, and is meant only for services that accept the same issuer.
  `X-PGR-Agent-Token` goes to the core only.
- **External servers receive text written by the model.** That is a second way out for
  content, next to the model endpoint, and queries can be personal data. Therefore:
  - an agent has no external server unless its configuration names one;
  - arguments are limited to `external.max_argument_chars` (**proposed** 500) and checked
    like an answer (section 8): a call that repeats a longer run of a restricted source
    is refused with a tool error, and the model can rephrase;
  - the UI can see from the `mcp_call` item that an outside service was asked.
- **Shared credentials mean shared access.** With `auth: secret`, every user of the agent
  can read whatever the secret can. If that is too wide, limit the agent (`groups`).
- **Read-only tools only** in this version. The allow-list is the control: a server that
  also has a tool for writing, such as notes on source code, is used without it. Annotations
  such as `readOnlyHint` are claims of the server and only checked for contradiction.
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
    auth: secret
    token_secret: PGA_SOURCE_TOKEN
    use_instructions: true
    tools: [search_code, read_file]        # as the server names them
    guidance: Source code of the experiment's software. Use it for how a quantity is computed.
  arxiv:
    url: ${ARXIV_MCP_URL}
    scope: external
    tools: [search, read_paper]
    link: https://arxiv.org/abs/{id}
    guidance: Papers outside our collections. Search our collections first.
```

## 6. Citations

- **Proposed:** the agent gives every source it shows the model a short handle (`s1`,
  `s2`, ...), unique in the conversation, and the model cites `[s3]`. The agent resolves
  handles in code. A handle that does not exist is removed and recorded as an event, so
  an invented citation never reaches the reader as a citation.
- A resolved citation is a `url_citation` annotation with `title`, `url`, `start_index`
  and `end_index`, plus an extra field `pg_retrieve` with `server`, `collection`, `doc_id`,
  `version`, `chunk_id`, `lines`, `pages`, `heading_path` and `rights`, as far as known.
  Unknown pages are `null`, never guessed.
- `url` comes from the document's `source` field, or the server's `link` template.
- Results of further servers have no common format. The generic rule is one handle per
  tool result, with server, tool and arguments as provenance. Adapters that find single
  papers or files in a result can follow, per server, once we have real servers.

## 7. Conversation and context

### 7.1 What is stored

Per turn: input, output items, annotations, every tool call with arguments and the full
result as received, handles, token usage, trace id, the agent's name and configuration
hash. Stored results can contain restricted text, so the database is part of the licensed
processing.

- Deleting a conversation deletes all of it. `conversations.retention_days` (**proposed**
  default 90) removes conversations unused for that long.
- `store: false` keeps nothing after the response.
- A change of rights must not be bypassed by stored text: a re-read goes to the core
  again. Stubs contain no document text beyond the facts of the answer.

### 7.2 What the model sees

Deterministic rules, applied in code before each turn; no model writes summaries.

| Age of a tool result | Shown as |
|---|---|
| the current turn and the one before | in full |
| older | a stub |
| pinned, any age | in full |

- **Stub:** handle, document id, title, pages or section, chunk ids, and the sentences
  of the answer that cite the handle, copied verbatim. They hold the value, uncertainty,
  energy and period that were used, without a parser for physics quantities
  (**proposed**; the notes ask for "exact facts" and leave the extraction open).
- **Re-fetch:** for a stub the model calls `get_chunk` with the same id instead of
  searching again. A `superseded` answer is passed on, so the model knows that the text
  has changed.
- **Pinning:** the tools `pin(handle)` and `unpin(handle)` of the agent itself, with a
  limit on pinned tokens.
- `context.full_turns` (default 2) is configurable, so the evaluation can compare rules.
- If the context still exceeds the model's budget, the oldest unpinned results become
  stubs earlier, and then the oldest turns are dropped, with an event. Nothing is cut
  silently.

## 8. Output guard

The guard limits verbatim text from sources that are not open. It is code, not a prompt.

- Each source has `rights`: from the core's hit, or the server's `rights` setting. The
  values that count as open are configuration (`guard.open`); a missing value is
  restricted.
- The answer is compared with all restricted text shown to the model in the conversation,
  on normalised words. A run longer than `guard.max_words` (**proposed** 25) or, summed
  per document, more than `guard.max_chars` (**proposed** 200) is shortened, and the
  citation remains.
- For open sources that require attribution (`guard.attribution`), the annotation carries
  the attribution line.
- **Streaming.** Text cannot be recalled once sent, so the guard holds back the last
  `guard.max_words` words until they are checked. The delay is about one sentence.
- **Tool results.** `output` of an `mcp_call` shows only metadata and a short snippet for
  restricted sources, in the stream and in stored responses. The full text stays inside.
- Translation and close paraphrase are not detected. This is a known limit.

## 9. The loop

1. Authenticate, load the conversation, apply the rules of 7.2.
2. System prompt, in this order: general rules, the agent's prompt, collections with
   description and guidance (from `list_collections`, with the user's token), guidance of
   further servers.
3. Model call; run its tool calls, in parallel where it asks for several; repeat.
4. Stop at an answer or a limit. At the limit of steps the model gets one last call
   without tools, to answer from what it has, and the response is `incomplete`.

For the core's `search` the model writes separate `lex` and `vec` queries. If nothing
relevant is found, the answer says so. A tool error goes back to the model with its code.

If the client disconnects, the turn is cancelled and stored as `incomplete`.

## 10. Limits

Per turn: model calls, tool calls, output tokens, duration. Per principal and for the
whole deployment: turns and tokens per hour and day, counted in PostgreSQL so that they
hold across replicas; beyond them 429 with `Retry-After`. External servers have their own
rate limit, since a shared public service sees one client.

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
guard: {open: [cc0, cc-by]}
```

`collections` is enforced in code on the arguments of every core tool, not left to the
prompt. `GET /v1/info` returns version, configuration hash and models, for the evaluation.

## 12. Observability

The rules of core spec 15 apply: OpenTelemetry, ids and numbers only, content only when
`telemetry.capture_content` is on. A turn is one trace, returned as `X-Trace-Id`:

- `invoke_agent` for the turn, `chat <model>` per model call, `execute_tool <name>` per
  tool call with `server`, sizes and returned chunk ids;
- events `context.stubbed`, `.refetched`, `.pinned`, `.truncated`, `guard.redacted`,
  `guard.argument_refused` and `citation.unknown`.

`traceparent` is sent to the core and to `internal` servers, not to `external` ones.

## 13. Order of work

1. **First version (MBI, open papers):** configuration, `/v1/models`, streaming
   `/v1/responses`, token pass-through, core tools, citations, turn limits, tracing.
   Conversations are stored from the start, with all results shown in full.
2. **Further MCP servers** (section 5), with the source-code server first since it is
   internal. arXiv follows once the argument check exists.
3. **Context rules** (7.2) and pinning.
4. **Output guard** (8), needed before restricted text is served. It depends on the core's
   restricted-text feature (core spec 1.13), which core v0.3.0 does not have.
5. Chat Completions, limits per principal, container image.

Tests are functional, with a scripted model and local MCP servers, without network.
Quality is measured in the evaluation repository through the API.

## 14. Open points

1. Confirm the proposals: PydanticAI (2), listing conversations (3), limits for external
   arguments (5.2), citation handles (6), retention and stub facts (7), guard thresholds (8).
2. **Model endpoint:** tool calling, parallel calls and streaming of tool calls have not
   been tested on the endpoints of the planned deployments.
3. **Clients:** which parts of the Responses API do common clients support, and do they
   accept extra annotation fields and event types?
4. **arXiv server:** self-hosted or a hosted service? Self-hosting keeps the choice of
   what is sent, and reaches only arXiv. To check: arXiv's terms and rate limits, and the
   rights of full texts, which differ per paper.
5. **Source-code server:** the DELPHI one (`delphi-pam-mcp`) offers streamable HTTP, so it
   needs no bridge. Open: authentication, and whether every user of the agent may see the
   code. Its citations name a file, patch and deck, a first case for an adapter (6).
6. **External services and personal data:** may questions of users lead to requests to
   outside services in each deployment, and must users be told or be able to switch it
   off per request?
7. **Collections of an agent and `/me`:** core v0.3.0 serves `/me` without `/v1`; the path
   is configuration until the core has its versioned API.
