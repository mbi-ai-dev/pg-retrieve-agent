## v0.1.0rc6 (2026-12-31)

### Feat

- allow 500 copied characters and ask for new sentences
- limit copied text of restricted sources with an output guard

### Fix

- cut copied wording in the query a search result repeats

## v0.1.0rc5 (2026-12-31)

### Fix

- end a turn when the core refuses its MCP connection

## v0.1.0rc4 (2026-12-30)

### Feat

- limit turns and tokens per principal and deployment

## v0.1.0rc3 (2026-12-26)

### Feat

- work with common Responses API clients

### Fix

- hold limits within a step, and cite and report errors correctly
- end, store and release turns properly when something fails
- keep citation links for truncated MCP results
- keep text and ids within their limits

## v0.1.0rc2 (2026-12-24)

### Feat

- cite the page of the passage

### Fix

- use the core's /v1/me by default

## v0.1.0rc1 (2026-12-24)

### Feat

- container image, built and tested in CI
- context rules and pinned sources
- further MCP servers as sources
- first version of the agent service
- scaffold pg-retrieve-agent with a draft specification
