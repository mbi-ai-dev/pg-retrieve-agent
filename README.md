# pg-retrieve-agent

An agent service on top of [pg-retrieve](https://github.com/mbi-ai-dev/pg-retrieve). It
answers questions from document collections with citations and offers an
OpenAI-compatible API. Further MCP servers, such as one for source code or for arXiv, can
be added as sources.

**Status:** first version, not released. The specification is in
[docs/spec.md](docs/spec.md); its section 15 says what is built.

## Run

It needs a pg-retrieve service, an OpenAI-compatible chat model with tool calling, and a
PostgreSQL database for the conversations.

```sh
export PG_RETRIEVE_URL=https://search.example.org MODEL_BASE_URL=https://models.example.org/v1
export CHAT_MODEL=some-model PGA_MODEL_API_KEY=...
export PGHOST=... PGUSER=... PGPASSWORD=... PGDATABASE=...
export PG_RETRIEVE_AGENT_CONFIG=config.example.yaml
uv run pg-retrieve-agent migrate
uv run pg-retrieve-agent serve
```

Any OpenAI client can use it. The API key is the user's pg-retrieve token:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="<pg-retrieve token>")
answer = client.responses.create(model="papers", input="What limits the resolution?")
print(answer.output_text)
```

## Container image

```sh
podman build -t pg-retrieve-agent .
eval "$(scripts/test-db.sh start)"
scripts/test-image.sh pg-retrieve-agent   # runs it as OpenShift would
```

It holds no configuration: mount the YAML file and its prompts, and name the file in
`PG_RETRIEVE_AGENT_CONFIG`. Releases publish the image as
`ghcr.io/mbi-ai-dev/pg-retrieve-agent:<version>`; there is no release yet.

## Development

```sh
uv sync
eval "$(scripts/test-db.sh start)"   # a disposable PostgreSQL, for the database tests
uv run pytest
```

Licensed under the Apache License 2.0.
