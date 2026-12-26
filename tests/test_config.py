"""Tests for config loading and duration parsing."""

from datetime import timedelta
from pathlib import Path

import pytest

from menage import config


def _write_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = tmp_path / "menage" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(text)


def test_defaults_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert config.load() == config.Config()


def test_human_readable_durations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(
        tmp_path,
        monkeypatch,
        'verify_cache_ttl = "1d 12h"\nreview_cooldown = "2 weeks"\n',
    )
    loaded = config.load()
    assert loaded.verify_cache_ttl == timedelta(days=1, hours=12)
    assert loaded.review_cooldown == timedelta(weeks=2)


def test_zero_disables_durations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(
        tmp_path,
        monkeypatch,
        'verify_cache_ttl = "0"\nreview_cooldown = "0s"\n',
    )
    loaded = config.load()
    assert loaded.verify_cache_ttl == timedelta(0)
    assert loaded.review_cooldown == timedelta(0)


@pytest.mark.parametrize("raw", ['""', '"not a duration"', "6"])
def test_invalid_duration_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    _write_config(tmp_path, monkeypatch, f"verify_cache_ttl = {raw}\n")
    with pytest.raises(ValueError, match="verify_cache_ttl"):
        config.load()


def test_example_config_matches_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    example = Path(__file__).resolve().parent.parent / "config.example.toml"
    _write_config(tmp_path, monkeypatch, example.read_text())
    assert config.load() == config.Config()
