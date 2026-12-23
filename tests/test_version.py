from importlib.metadata import version

import pytest

from pg_retrieve_agent import __version__
from pg_retrieve_agent.cli import main


def test_version_matches_the_package() -> None:
    assert __version__ == version("pg-retrieve-agent")


def test_cli_prints_the_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_:
        main(["--version"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out.strip() == f"pg-retrieve-agent {__version__}"
