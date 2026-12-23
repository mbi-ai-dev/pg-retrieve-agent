# pg-retrieve-agent

An agent service on top of [pg-retrieve](https://github.com/mbi-ai-dev/pg-retrieve). It
answers questions from document collections with citations, can use further MCP servers,
and offers an OpenAI-compatible API.

**Status:** design phase. The draft specification is in [docs/spec.md](docs/spec.md);
the service is not implemented yet.

## Development

```sh
uv sync
uv run pytest
```

Licensed under the Apache License 2.0.
