from __future__ import annotations

from pathlib import Path

import pytest
from conftest import configuration

from pg_retrieve_agent.config import ConfigError, load_config

EXAMPLE = Path(__file__).parent.parent / "config.example.yaml"
ENV = {
    "PG_RETRIEVE_AGENT_CONFIG": str(EXAMPLE),
    "PG_RETRIEVE_URL": "https://search.example.org/api",
    "MODEL_BASE_URL": "https://models.example.org/v1",
    "CHAT_MODEL": "some-model",
}


def test_the_example_is_valid_and_reads_its_prompt() -> None:
    config = load_config(ENV)
    assert config.core.mcp_url == "https://search.example.org/mcp"
    assert config.core.me_url == "https://search.example.org/api/v1/me"
    assert "papers" in config.agents["papers"].prompt


def test_overrides_and_unknown_keys() -> None:
    assert load_config({**ENV, "PGA_LIMITS__MAX_STEPS": "3"}).limits.max_steps == 3
    with pytest.raises(ConfigError, match=r"limits\.max_step"):
        load_config({**ENV, "PGA_LIMITS__MAX_STEP": "3"})


def test_an_agent_needs_a_known_model() -> None:
    with pytest.raises(ValueError, match="unknown chat model"):
        configuration("http://core", agents={"a": {"model": "nope"}})


def test_the_hash_follows_what_changes_answers() -> None:
    base = configuration("http://core").config_hash
    assert configuration("http://other").config_hash == base
    assert configuration("http://core", limits={"max_steps": 2}).config_hash != base


def test_the_agent_token_needs_the_guard() -> None:
    core = {"agent_token_secret": "PGA_CORE_AGENT_TOKEN"}
    with pytest.raises(ValueError, match="guard"):
        configuration("http://core", core={"url": "http://core", **core})
    with pytest.raises(ValueError, match="open"):
        configuration("http://core", guard={})
    with pytest.raises(ValueError, match="min_words"):
        configuration("http://core", guard={"open": [], "min_words": 9, "max_words": 8})
    config = configuration("http://core", core={"url": "http://core", **core}, guard={"open": []})
    assert config.config_hash != configuration("http://core").config_hash
