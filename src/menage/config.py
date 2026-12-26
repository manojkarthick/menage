"""Tool settings, read from $XDG_CONFIG_HOME/menage/config.toml.

preverify = true          # verify every queued memory in the background
model = "sonnet"          # model for amend and verify; default is Claude Code's
effort = "medium"         # effort for amend and verify (low … max); default is Claude Code's
verify_cache_ttl = "6h"   # reuse cached verification results within this duration ("0" disables)
review_cooldown = "7d"    # dim and skip recently reviewed memories for this duration ("0" disables)
"""

import os
import tomllib
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pytimeparse2

_DURATION_FIELDS = ("verify_cache_ttl", "review_cooldown")


@dataclass
class Config:
    preverify: bool = True
    model: str | None = None
    effort: str | None = None
    verify_cache_ttl: timedelta = timedelta(hours=6)
    review_cooldown: timedelta = timedelta(days=7)


def _parse_duration(key: str, value: object) -> timedelta:
    if isinstance(value, str):
        parsed = pytimeparse2.parse(value, as_timedelta=True)
        if isinstance(parsed, timedelta):
            return parsed
    raise ValueError(f"invalid duration for {key!r}: {value!r}")


def path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()
    return base / "menage" / "config.toml"


def load(config_path: Path | None = None) -> Config:
    try:
        data = tomllib.loads((config_path or path()).read_text())
    except FileNotFoundError:
        return Config()
    for key in _DURATION_FIELDS:
        if key in data:
            data[key] = _parse_duration(key, data[key])
    return Config(**data)
