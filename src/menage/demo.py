"""Offline demo environment and deterministic FakeLLM for testing and UI development."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import config
from .db import CommitAction, Database
from .llm import Harness, Proposal, Verdict
from .store import IndexEntry, Memory, Project, build_text, discover

MARKER = ".menage-demo"
AGO_PART = re.compile(r"(\d+)([dhm])")


def fixtures_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "demo" / "projects"


def demo_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "demo" / "config.toml"


def parse_ago(spec: str) -> timedelta:
    matches = AGO_PART.findall(spec)
    if not matches or "".join(f"{n}{u}" for n, u in matches) != spec:
        raise ValueError(f"invalid ago spec: {spec!r}")
    delta = timedelta()
    for amount, unit in matches:
        n = int(amount)
        if unit == "d":
            delta += timedelta(days=n)
        elif unit == "h":
            delta += timedelta(hours=n)
        elif unit == "m":
            delta += timedelta(minutes=n)
    return delta


def _encode_cwd(cwd: Path) -> str:
    return "-" + str(cwd).lstrip("/").replace("/", "-").replace(".", "-")


class FakeLLM:
    """Offline LLM backend returning scripted verdicts and deterministic edits."""

    def __init__(
        self,
        verdicts: dict[str, Verdict] | None = None,
        delay: float = 0.0,
        on_verify: Callable[[Memory, Harness], Verdict] | None = None,
        on_amend: Callable[[Memory, list[str], Proposal | None, Harness], Proposal]
        | None = None,
    ) -> None:
        self.verdicts = verdicts or {}
        self.delay = delay
        self.on_verify = on_verify
        self.on_amend = on_amend
        self.verify_calls: list[Path] = []
        self.amend_calls: list[tuple[Path, list[str]]] = []

    async def verify(self, memory: Memory, harness: Harness) -> Verdict:
        self.verify_calls.append(memory.path)
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.on_verify is not None:
            return self.on_verify(memory, harness)
        scripted = self.verdicts.get(memory.path.name)
        if scripted is not None:
            return Verdict(
                scripted.verdict,
                scripted.summary,
                list(scripted.evidence),
                scripted.suggestion,
                verified_at=datetime.now(UTC),
            )
        return Verdict(
            "unknown",
            "Offline demo verifier: no scripted verdict for this entry.",
            [],
            None,
            verified_at=datetime.now(UTC),
        )

    async def amend(
        self,
        memory: Memory,
        instructions: list[str],
        base: Proposal | None,
        harness: Harness,
    ) -> Proposal:
        self.amend_calls.append((memory.path, list(instructions)))
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.on_amend is not None:
            return self.on_amend(memory, instructions, base, harness)
        current_entry = base.entry if base else memory.default_entry()
        current_text = base.text if base else memory.text
        current_body = Memory(
            memory.project, memory.path, current_text, current_entry
        ).body
        notes = "\n".join(f"- {ins}" for ins in instructions)
        new_body = f"{current_body}\n\n**Updated:**\n{notes}"
        new_text = build_text(current_text, current_entry.hook, new_body)
        return Proposal(
            new_text,
            IndexEntry(current_entry.title, memory.path.name, current_entry.hook),
        )


@dataclass
class DemoEnv:
    dir: Path
    root: Path
    db_path: Path
    config: config.Config
    projects: list[Project]
    llm: FakeLLM


def prepare_demo(
    dir: Path,
    *,
    harness: Harness | None = None,
    delay: float = 0.0,
    now: datetime | None = None,
    source_dir: Path | None = None,
    config_path: Path | None = None,
) -> DemoEnv:
    """Materialize demo fixtures into ``dir`` with an isolated SQLite DB and FakeLLM."""
    target = dir.expanduser().resolve()
    if target.exists():
        if not (target / MARKER).exists() and any(target.iterdir()):
            raise RuntimeError(
                f"{target} is not empty and was not created by `menage demo`"
            )
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    (target / MARKER).write_text("")

    cfg_src = config_path or demo_config_path()
    cfg_dst = target / "config.toml"
    shutil.copyfile(cfg_src, cfg_dst)
    settings = config.load(cfg_dst)

    harness = harness or Harness(settings.model, settings.effort)
    ts_now = now or datetime.now(UTC)
    root = target / "projects"
    root.mkdir()
    db_path = target / "menage.db"

    fixture_root = source_dir or fixtures_dir()
    fixture_files = sorted(fixture_root.glob("*.toml"))
    if not fixture_files:
        raise RuntimeError(f"No demo fixtures found in {fixture_root}")

    # Track per-file metadata to seed SQLite and FakeLLM after discover().
    seeded_verdicts: dict[str, tuple[dict, datetime | None]] = {}
    seeded_reviews: dict[str, datetime] = {}

    for fixture_file in fixture_files:
        data = tomllib.loads(fixture_file.read_text())
        cwd_path = target / data["cwd"]
        cwd_gone = bool(data.get("cwd_gone", False))
        if not cwd_gone:
            cwd_path.mkdir(parents=True, exist_ok=True)

        project_dir = root / _encode_cwd(cwd_path)
        memory_dir = project_dir / "memory"
        memory_dir.mkdir(parents=True, exist_ok=True)

        if not cwd_gone:
            transcript = project_dir / "session.jsonl"
            transcript.write_text(json.dumps({"cwd": str(cwd_path)}) + "\n")

        index_lines: list[str] = []
        for mem in data.get("memories", []):
            filename = mem["file"]
            title = mem["title"]
            hook = mem["hook"]
            mem_type = mem.get("type", "feedback")
            body = mem["body"].strip()
            indexed = bool(mem.get("indexed", True))

            text = (
                f"---\n"
                f"name: {title}\n"
                f"description: {hook}\n"
                f"type: {mem_type}\n"
                f"---\n\n"
                f"{body}\n"
            )
            mem_path = memory_dir / filename
            mem_path.write_text(text)

            if "modified_ago" in mem:
                mtime = (ts_now - parse_ago(mem["modified_ago"])).timestamp()
                os.utime(mem_path, (mtime, mtime))

            if indexed:
                index_lines.append(f"- [{title}]({filename}) — {hook}")

            if "verdict" in mem:
                v = mem["verdict"]
                verified_at = (
                    ts_now - parse_ago(v["verified_ago"])
                    if "verified_ago" in v
                    else None
                )
                seeded_verdicts[filename] = (v, verified_at)

            if "reviewed_ago" in mem:
                seeded_reviews[filename] = ts_now - parse_ago(mem["reviewed_ago"])

        for dang in data.get("dangling", []):
            index_lines.append(f"- [{dang['title']}]({dang['file']}) — {dang['hook']}")

        if index_lines:
            (memory_dir / "MEMORY.md").write_text("\n".join(index_lines) + "\n")

    projects = discover(root)
    scripted: dict[str, Verdict] = {}

    with Database(db_path) as db:
        db.sync(root, projects, now=ts_now)
        for project in projects:
            for mem in project.memories:
                if mem.path.name in seeded_verdicts:
                    raw_v, verified_at = seeded_verdicts[mem.path.name]
                    suggestion = None
                    if raw_s := raw_v.get("suggestion"):
                        suggestion = Proposal(
                            build_text(mem.text, raw_s["description"], raw_s["body"]),
                            IndexEntry(raw_s["title"], mem.path.name, raw_s["hook"]),
                        )
                    verdict = Verdict(
                        raw_v["verdict"],
                        raw_v["summary"],
                        list(raw_v.get("evidence", [])),
                        suggestion,
                        verified_at=verified_at or ts_now,
                    )
                    scripted[mem.path.name] = verdict
                    if verified_at is not None:
                        db.put_verdict(mem, harness, verdict)

                if reviewed_at := seeded_reviews.get(mem.path.name):
                    db.commit([CommitAction(mem, "keep", "keep")], now=reviewed_at)

    return DemoEnv(
        dir=target,
        root=root,
        db_path=db_path,
        config=settings,
        projects=projects,
        llm=FakeLLM(verdicts=scripted, delay=delay),
    )
