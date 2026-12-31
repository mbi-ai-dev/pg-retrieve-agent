"""Service configuration (docs/spec.md section 11).

One typed object, read once at start-up. Sources, in increasing priority: defaults in
this module, the YAML file named by PG_RETRIEVE_AGENT_CONFIG (with ${NAME} references to
the environment), and PGA_<SECTION>__<KEY> environment overrides. Secrets are referred to
by name and read with `read_secret`; they never enter the configuration object. The
loader is the same as in pg-retrieve.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urljoin

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

CONFIG_FILE_VAR = "PG_RETRIEVE_AGENT_CONFIG"
ENV_PREFIX = "PGA_"
ENV_DELIMITER = "__"


class ConfigError(ValueError):
    """The configuration cannot be loaded or is invalid."""


class Section(BaseModel):
    """Base of every section: unknown keys are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ServerConfig(Section):
    host: str = "0.0.0.0"
    port: int = Field(8080, ge=1, le=65535)
    path_prefix: str = Field("", pattern=r"^(/[A-Za-z0-9_-]+)*$")
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    log_format: Literal["json", "text"] = "json"


class DatabaseConfig(Section):
    """The connection itself comes from the libpq variables."""

    schema_: str = Field("agent", alias="schema", pattern=r"^[a-z_][a-z0-9_]*$")
    migrate: Literal["auto", "check"] = "auto"
    pool_min: int = Field(1, ge=0)
    pool_max: int = Field(5, ge=1)  # a turn needs one only at its start and end
    statement_timeout_ms: int = Field(10000, ge=1)

    @field_validator("schema_")
    @classmethod
    def _not_reserved(cls, v: str) -> str:
        if v.startswith("pg_"):
            raise ValueError("PostgreSQL reserves the prefix pg_")
        return v


class CoreConfig(Section):
    """The pg-retrieve service. `me_path` follows `url`; `mcp_path` is a full path."""

    url: str = Field(pattern=r"^https?://")
    mcp_path: str = Field("/mcp", pattern=r"^/")
    me_path: str = Field("/v1/me", pattern=r"^/")  # core 0.3 and older: /me
    timeout_seconds: float = Field(30, gt=0)
    agent_token_secret: str | None = None  # a `full_text` token; only together with the guard

    @property
    def mcp_url(self) -> str:
        return urljoin(self.url, self.mcp_path)

    @property
    def me_url(self) -> str:
        return self.url.rstrip("/") + self.me_path


class AuthConfig(Section):
    cache_seconds: float = Field(60, ge=0)
    cache_size: int = Field(10000, ge=0)


class EndpointConfig(Section):
    base_url: str = Field(pattern=r"^https?://")
    api_key_secret: str | None = None


class ChatModel(Section):
    endpoint: str
    model: str
    temperature: float | None = Field(None, ge=0)
    context_tokens: int | None = Field(None, ge=1)  # None: never shortened for its size
    timeout_seconds: float = Field(120, gt=0)
    extra_body: dict[str, Any] = {}  # merged into every request, e.g. to switch reasoning


class ModelsConfig(Section):
    endpoints: dict[str, EndpointConfig] = {}
    chat: dict[str, ChatModel] = {}

    @model_validator(mode="after")
    def _endpoints(self) -> ModelsConfig:
        for name, model in self.chat.items():
            if model.endpoint not in self.endpoints:
                raise ValueError(f"chat.{name}: unknown endpoint {model.endpoint!r}")
        return self


class McpServerConfig(Section):
    """A further MCP server, a source next to the core."""

    url: str = Field(pattern=r"^https?://")
    scope: Literal["internal", "external"]
    tools: list[str] = Field(min_length=1)  # the allow-list; others are not shown
    auth: Literal["none", "secret", "user_token"] = "none"
    token_secret: str | None = None
    prefix: str | None = Field(None, pattern=r"^[a-z][a-z0-9-]*$")  # None: the server's name
    guidance: str = ""
    use_instructions: bool = False
    rights: str | None = None
    link: str | None = Field(None, pattern=r"^https?://")  # over arguments and result fields
    timeout_seconds: float = Field(30, gt=0)
    max_result_chars: int = Field(20000, ge=100)
    required: bool = False

    @model_validator(mode="after")
    def _access(self) -> McpServerConfig:
        if (self.auth == "secret") != (self.token_secret is not None):
            raise ValueError("token_secret belongs to auth: secret, and is needed there")
        if self.scope == "external":
            if self.auth == "user_token":
                raise ValueError("an external server never gets the user's token")
            if self.use_instructions:
                raise ValueError("the instructions of an external server are not used")
        return self


class ExternalConfig(Section):
    """What may leave in the arguments of an external server's tools."""

    max_argument_chars: int = Field(500, ge=1)
    max_copied_words: int = Field(25, ge=3)


class AgentConfig(Section):
    """One agent, which clients see as a model."""

    title: str = ""
    model: str
    prompt: str = ""  # or prompt_file in the file, read by the loader
    collections: list[str] | None = Field(None, min_length=1)  # names or prefix/*; None: all
    groups: list[str] | None = None  # core groups that may use it; None: everyone
    show_reasoning: bool = False
    servers: list[str] = []  # further MCP servers, next to the core

    @field_validator("collections")
    @classmethod
    def _patterns(cls, v: list[str] | None) -> list[str] | None:
        for p in v or []:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*(/\*)?", p):
                raise ValueError(f"{p!r}: a collection name, or a prefix followed by /*")
        return v


class LimitsConfig(Section):
    """Limits of one turn."""

    max_steps: int = Field(12, ge=1)
    max_tool_calls: int = Field(40, ge=1)
    max_output_tokens: int = Field(8192, ge=1)  # of one model call
    turn_seconds: float = Field(300, gt=0)
    max_input_chars: int = Field(50000, ge=1)  # of the question
    max_request_bytes: int = Field(4_000_000, ge=1)  # of a body, with a history in it


class QuotaConfig(Section):
    """Without a value there is no limit."""

    turns_per_hour: int | None = Field(None, ge=1)
    turns_per_day: int | None = Field(None, ge=1)
    tokens_per_hour: int | None = Field(None, ge=1)  # input and output
    tokens_per_day: int | None = Field(None, ge=1)

    @property
    def limited(self) -> bool:
        return any(v is not None for v in self.model_dump().values())


class QuotasConfig(Section):
    """Checked before a turn starts."""

    principal: QuotaConfig = QuotaConfig()  # each one
    deployment: QuotaConfig = QuotaConfig()  # all together


class ContextConfig(Section):
    """What the model is shown of earlier turns."""

    full_turns: int = Field(2, ge=1)  # with tool results in full, the current one included
    pinned_tokens: int = Field(8000, ge=0)  # 0: no pinning
    chars_per_token: float = Field(2.5, gt=0)  # to estimate sizes; low is careful


class CitationsConfig(Section):
    links: list[str] = ["{url}"]
    """Templates over the fields of a document's `source`; the first complete one is used."""


class GuardConfig(Section):
    """How much wording of restricted sources a reader gets (docs/spec.md 8)."""

    open: list[str]  # rights that are not limited; not wider than the core's own list
    min_words: int = Field(8, ge=3)  # a shorter run is ordinary wording
    max_words: int = Field(25, ge=3)  # longest run that is let through
    max_chars: int = Field(200, ge=0)  # copied text per document and response
    snippet_chars: int = Field(200, ge=0)  # of a restricted source in a tool call's output

    @model_validator(mode="after")
    def _order(self) -> GuardConfig:
        if self.min_words > self.max_words:
            raise ValueError("min_words must not exceed max_words")
        return self


class ConversationsConfig(Section):
    retention_days: int = Field(90, ge=0)  # after the last turn; 0 keeps them


class TelemetryConfig(Section):
    capture_content: bool = False
    metrics: bool = True


CORE_PREFIXES = ("core", "search", "list", "get", "outline")
"""Not for other servers, so that no prefixed name looks like a tool of the core."""

HASHED_SECTIONS = ("models", "servers", "external", "agents", "limits", "context", "citations")
"""The sections that can change answers, and so enter the config hash."""


class Config(Section):
    """The effective configuration. Build it with `load_config`."""

    core: CoreConfig
    server: ServerConfig = ServerConfig()
    database: DatabaseConfig = DatabaseConfig()
    auth: AuthConfig = AuthConfig()
    models: ModelsConfig = ModelsConfig()
    servers: dict[str, McpServerConfig] = {}
    external: ExternalConfig = ExternalConfig()
    agents: dict[str, AgentConfig] = Field(min_length=1)
    limits: LimitsConfig = LimitsConfig()
    quotas: QuotasConfig = QuotasConfig()
    context: ContextConfig = ContextConfig()
    citations: CitationsConfig = CitationsConfig()
    guard: GuardConfig | None = None  # None: off
    conversations: ConversationsConfig = ConversationsConfig()
    telemetry: TelemetryConfig = TelemetryConfig()

    @model_validator(mode="after")
    def _references(self) -> Config:
        if self.core.agent_token_secret and self.guard is None:
            raise ValueError("core.agent_token_secret needs the output guard, section guard")
        for name, agent in self.agents.items():
            if agent.model not in self.models.chat:
                raise ValueError(f"agents.{name}: unknown chat model {agent.model!r}")
            for server in agent.servers:
                if server not in self.servers:
                    raise ValueError(f"agents.{name}: unknown server {server!r}")
        needed = self.limits.max_output_tokens + self.context.pinned_tokens
        for name, model in self.models.chat.items():
            if model.context_tokens is not None and model.context_tokens <= needed:
                raise ValueError(
                    f"models.chat.{name}: context_tokens must exceed limits.max_output_tokens"
                    " and context.pinned_tokens together"
                )
        prefixes = [self.prefix(name) for name in self.servers]
        for name, prefix in zip(self.servers, prefixes, strict=True):
            if prefixes.count(prefix) > 1 or prefix in CORE_PREFIXES or name in ("core", "agent"):
                raise ValueError(f"servers.{name}: the prefix {prefix!r} is taken")
            if not re.fullmatch(r"[a-z][a-z0-9-]*", prefix):
                raise ValueError(f"servers.{name}: give a prefix of a-z, 0-9 and -")
        return self

    def prefix(self, server: str) -> str:
        return self.servers[server].prefix or server

    @property
    def config_hash(self) -> str:
        """Over what can change answers; no URLs and no secrets."""
        dumped = self.model_dump(mode="json", by_alias=True)
        out = {name: dumped[name] for name in HASHED_SECTIONS}
        if self.guard is not None:
            out["guard"] = dumped["guard"]
        out["models"].pop("endpoints")
        for server in out["servers"].values():
            server.pop("url")
            server.pop("token_secret")
        canonical = json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


# loading -----------------------------------------------------------------------------

_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _interpolate(value: Any, env: Mapping[str, str], where: str = "") -> Any:
    """Replace ${NAME} and ${NAME:-default} in string values of the parsed YAML."""
    if isinstance(value, dict):
        return {
            k: _interpolate(v, env, f"{where}.{k}" if where else str(k)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_interpolate(v, env, f"{where}[{i}]") for i, v in enumerate(value)]
    if not isinstance(value, str):
        return value

    def sub(m: re.Match[str]) -> str:
        name, default = m.group(1), m.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        raise ConfigError(f"{where}: ${{{name}}} is not set and has no default")

    return _REF.sub(sub, value)


def _read_file(path: str, env: Mapping[str, str]) -> dict[str, Any]:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{CONFIG_FILE_VAR}={path}: {exc.strerror}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    result = _interpolate(data, env)
    assert isinstance(result, dict)
    return result


def _overrides(env: Mapping[str, str]) -> dict[str, Any]:
    """PGA_A__B__C=value becomes {"a": {"b": {"c": value}}}, value read as YAML."""
    known = set(Config.model_fields)
    result: dict[str, Any] = {}
    for var in sorted(env):
        if not var.startswith(ENV_PREFIX) or ENV_DELIMITER not in var:
            continue
        path = var[len(ENV_PREFIX) :].lower().split(ENV_DELIMITER)
        if not all(path):
            raise ConfigError(f"{var}: empty key in the path")
        if path[0] not in known:
            raise ConfigError(f"{var}: there is no section {path[0]!r}")
        try:
            value = yaml.safe_load(env[var])
        except yaml.YAMLError as exc:
            raise ConfigError(f"{var}: not a valid value: {exc}") from exc
        node = result
        for key in path[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise ConfigError(f"{var}: conflicts with another override")
        node[path[-1]] = value
    return result


def _merge(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """Read the configuration from the file and the overrides in `env` (default os.environ)."""
    env = os.environ if env is None else env
    data: dict[str, Any] = {}
    if env.get(CONFIG_FILE_VAR):
        data = _read_file(env[CONFIG_FILE_VAR], env)
        _read_prompts(data, Path(env[CONFIG_FILE_VAR]).parent)
    data = _merge(data, _overrides(env))
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_describe(exc)) from exc


def _describe(exc: ValidationError) -> str:
    lines = ["invalid configuration:"]
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"] if not str(p).startswith("function-"))
        lines.append(f"  {loc or '(top level)'}: {err['msg']}")
    return "\n".join(lines)


def read_secret(name: str, env: Mapping[str, str] | None = None) -> str:
    """A secret by name: the variable itself, or the file named by <name>_FILE."""
    env = os.environ if env is None else env
    if name in env:
        return env[name]
    file_var = f"{name}_FILE"
    if file_var in env:
        try:
            return Path(env[file_var]).read_text(encoding="utf-8").rstrip("\r\n")
        except OSError as exc:
            raise ConfigError(f"secret {name}: cannot read {env[file_var]}") from exc
    raise ConfigError(f"secret {name} is not set (neither {name} nor {file_var})")


def _read_prompts(data: dict[str, Any], base: Path) -> None:
    """Replace `prompt_file` of an agent by `prompt`; relative to the configuration file."""
    agents = data.get("agents")
    for name, agent in agents.items() if isinstance(agents, dict) else ():
        if not isinstance(agent, dict) or "prompt_file" not in agent:
            continue
        if "prompt" in agent:
            raise ConfigError(f"agents.{name}: give prompt or prompt_file, not both")
        path = base / str(agent.pop("prompt_file"))
        try:
            agent["prompt"] = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"agents.{name}.prompt_file: {path}: {exc.strerror}") from exc
