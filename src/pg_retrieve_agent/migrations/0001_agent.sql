-- Conversations and their turns (docs/spec.md 7.1). Until the first release this file is
-- edited in place; after it, changes are new numbered files.

CREATE TABLE conversations (
    id          text PRIMARY KEY,
    principal   text NOT NULL,                       -- the core's subject
    metadata    jsonb NOT NULL DEFAULT '{}',
    next_handle integer NOT NULL DEFAULT 1,          -- handles are never reused
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX conversations_of_principal ON conversations (principal, updated_at DESC, id);
CREATE INDEX conversations_by_age ON conversations (updated_at);

CREATE TABLE responses (
    id              text PRIMARY KEY,
    seq             bigint GENERATED ALWAYS AS IDENTITY,
    conversation_id text NOT NULL REFERENCES conversations ON DELETE CASCADE,
    previous_id     text REFERENCES responses ON DELETE SET NULL,
    status          text NOT NULL
        CHECK (status IN ('in_progress', 'completed', 'incomplete', 'failed')),
    body            jsonb NOT NULL,                  -- the response object as sent
    input           jsonb NOT NULL,                  -- its input items
    messages        jsonb NOT NULL DEFAULT '[]',     -- what the model saw and wrote
    config_hash     text NOT NULL,
    trace_id        text,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX responses_of_conversation ON responses (conversation_id, seq DESC);
CREATE INDEX responses_previous ON responses (previous_id);

CREATE TABLE sources (
    conversation_id text NOT NULL REFERENCES conversations ON DELETE CASCADE,
    handle          integer NOT NULL,
    key             text NOT NULL,
    data            jsonb NOT NULL,
    PRIMARY KEY (conversation_id, handle),
    UNIQUE (conversation_id, key)
);
