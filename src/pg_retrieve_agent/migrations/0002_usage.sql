-- Turns and tokens per principal and clock hour, for the quotas (docs/spec.md 10).

CREATE TABLE usage (
    hour      timestamptz NOT NULL,
    principal text NOT NULL,
    turns     bigint NOT NULL DEFAULT 0,
    tokens    bigint NOT NULL DEFAULT 0,
    PRIMARY KEY (hour, principal)
);
