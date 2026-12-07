from pathlib import Path

from ostra.cli.commands import apply_database_override
from ostra.cli.parser import build_parser
from ostra.models.app_config import AppConfig


def testbuild_parser__database_option__parsed_for_every_command() -> None:
    """Accept --database on the index and search commands."""
    parser = build_parser()

    for command in (["index"], ["search", "q"]):
        assert parser.parse_args([*command, "--database", "x.db"]).database == Path("x.db")


def test_build_parser__binary_search_option__parsed_as_on_off_or_unset() -> None:
    """Leave --binary-search unset by default, so that the setting applies, and accept both forms."""
    parser = build_parser()

    assert parser.parse_args(["search", "q"]).binary_search is None
    assert parser.parse_args(["search", "q", "--binary-search"]).binary_search is True
    assert parser.parse_args(["search", "q", "--no-binary-search"]).binary_search is False


def test_apply_database_override__path_given__replaces_configured_path(tmp_path: Path) -> None:
    """Use the database of the option instead of the configured one."""
    config = AppConfig(database_path=tmp_path / "config.db")

    assert apply_database_override(config, tmp_path / "other.db").database_path == tmp_path / "other.db"


def test_apply_database_override__tilde__expands_home_directory(tmp_path: Path) -> None:
    """Expand a leading tilde in the option."""
    config = AppConfig(database_path=tmp_path / "config.db")

    assert apply_database_override(config, Path("~/other.db")).database_path == Path.home() / "other.db"


def test_apply_database_override__none__keeps_configured_path(tmp_path: Path) -> None:
    """Keep the configured database when the option is missing."""
    config = AppConfig(database_path=tmp_path / "config.db")

    assert apply_database_override(config, None) is config
