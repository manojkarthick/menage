"""SQLite backing store: snapshot of Claude Code memories, verification cache, and review log."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Self

from .llm import Harness, Proposal, Verdict
from .store import Change, Dangling, IndexEntry, Memory, Project, apply, content_hash

SCHEMA_VERSION = 2

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    dir TEXT PRIMARY KEY,
    cwd TEXT,
    name TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    path TEXT PRIMARY KEY,
    project_dir TEXT NOT NULL REFERENCES projects(dir) ON DELETE CASCADE,
    file TEXT NOT NULL,
    title TEXT NOT NULL,
    hook TEXT NOT NULL,
    type TEXT NOT NULL,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    indexed INTEGER NOT NULL,
    modified_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memories_project ON memories(project_dir);

CREATE TABLE IF NOT EXISTS dangling (
    project_dir TEXT NOT NULL REFERENCES projects(dir) ON DELETE CASCADE,
    file TEXT NOT NULL,
    title TEXT NOT NULL,
    hook TEXT NOT NULL,
    PRIMARY KEY (project_dir, file)
);

CREATE TABLE IF NOT EXISTS verdicts (
    path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    effort TEXT NOT NULL,
    verdict TEXT NOT NULL,
    summary TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    suggestion_json TEXT,
    verified_at TEXT NOT NULL,
    PRIMARY KEY (path, content_hash, model, effort)
);
CREATE INDEX IF NOT EXISTS verdicts_verified_at ON verdicts(verified_at);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    project_dir TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    action TEXT NOT NULL,
    reviewed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_path_hash ON reviews(path, content_hash, reviewed_at);
"""


def default_path() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser()
    return base / "menage" / "menage.db"


def _key(path: Path) -> str:
    return str(path.resolve())


@dataclass
class CommitAction:
    item: Memory | Dangling
    kind: str  # "keep" | "delete" | "rewrite" | "unindex"
    label: str
    proposal: Proposal | None = None


class Database:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version < 2:
            # v2 added effort to the verdict cache key; the cache is safe to drop.
            self.conn.execute("DROP TABLE IF EXISTS verdicts")
        self.conn.executescript(SCHEMA)
        self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def cached_cwds(self) -> dict[Path, Path]:
        rows = self.conn.execute(
            "SELECT dir, cwd FROM projects WHERE cwd IS NOT NULL"
        ).fetchall()
        return {Path(r["dir"]): Path(r["cwd"]) for r in rows}

    def sync(
        self, root: Path, projects: list[Project], now: datetime | None = None
    ) -> None:
        """Mirror the startup snapshot of projects, memories, and dangling links into SQLite."""
        ts = (now or datetime.now(UTC)).isoformat()
        resolved_root = root.resolve()
        seen_projects = {_key(p.dir) for p in projects}

        with self.conn:
            # Prune projects under this root that disappeared from disk without
            # disturbing rows from another --root.
            existing = self.conn.execute("SELECT dir FROM projects").fetchall()
            gone = [
                r["dir"]
                for r in existing
                if Path(r["dir"]).parent == resolved_root
                and r["dir"] not in seen_projects
            ]
            if gone:
                self.conn.executemany(
                    "DELETE FROM projects WHERE dir = ?", [(d,) for d in gone]
                )

            for project in projects:
                pdir = _key(project.dir)
                self.conn.execute(
                    """
                    INSERT INTO projects (dir, cwd, name, last_seen_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(dir) DO UPDATE SET
                        cwd = excluded.cwd,
                        name = excluded.name,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        pdir,
                        str(project.cwd) if project.cwd else None,
                        project.name,
                        ts,
                    ),
                )

                seen_memories = {_key(m.path) for m in project.memories}
                existing_mems = self.conn.execute(
                    "SELECT path FROM memories WHERE project_dir = ?", (pdir,)
                ).fetchall()
                gone_mems = [
                    (r["path"],)
                    for r in existing_mems
                    if r["path"] not in seen_memories
                ]
                if gone_mems:
                    self.conn.executemany(
                        "DELETE FROM memories WHERE path = ?", gone_mems
                    )

                for m in project.memories:
                    self._upsert_memory(m, ts)

                self.conn.execute("DELETE FROM dangling WHERE project_dir = ?", (pdir,))
                if project.dangling:
                    self.conn.executemany(
                        """
                        INSERT INTO dangling (project_dir, file, title, hook)
                        VALUES (?, ?, ?, ?)
                        """,
                        [
                            (pdir, d.entry.file, d.entry.title, d.entry.hook)
                            for d in project.dangling
                        ],
                    )

    def _upsert_memory(self, memory: Memory, ts: str) -> None:
        self.conn.execute(
            """
            INSERT INTO memories (
                path, project_dir, file, title, hook, type,
                text, content_hash, indexed, modified_at, last_seen_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                project_dir = excluded.project_dir,
                file = excluded.file,
                title = excluded.title,
                hook = excluded.hook,
                type = excluded.type,
                text = excluded.text,
                content_hash = excluded.content_hash,
                indexed = excluded.indexed,
                modified_at = excluded.modified_at,
                last_seen_at = excluded.last_seen_at
            """,
            (
                _key(memory.path),
                _key(memory.project.dir),
                memory.path.name,
                memory.title,
                memory.hook,
                memory.type,
                memory.text,
                content_hash(memory),
                1 if memory.entry is not None else 0,
                memory.modified.isoformat(),
                ts,
            ),
        )

    # --- verdicts -----------------------------------------------------------------

    def prune_verdicts(self, ttl: timedelta, now: datetime | None = None) -> None:
        if ttl <= timedelta(0):
            return
        cutoff = ((now or datetime.now(UTC)) - ttl).isoformat()
        with self.conn:
            self.conn.execute("DELETE FROM verdicts WHERE verified_at < ?", (cutoff,))

    def get_verdict(
        self,
        memory: Memory,
        harness: Harness,
        ttl: timedelta,
        now: datetime | None = None,
    ) -> Verdict | None:
        if ttl <= timedelta(0):
            return None
        row = self.conn.execute(
            """
            SELECT verdict, summary, evidence_json, suggestion_json, verified_at
            FROM verdicts
            WHERE path = ? AND content_hash = ? AND model = ? AND effort = ?
            """,
            (
                _key(memory.path),
                content_hash(memory),
                harness.model or "",
                harness.effort or "",
            ),
        ).fetchone()
        if row is None:
            return None
        try:
            verified_at = datetime.fromisoformat(row["verified_at"])
        except ValueError:
            return None
        if (now or datetime.now(UTC)) - verified_at > ttl:
            return None

        suggestion = None
        if row["suggestion_json"]:
            raw_s = json.loads(row["suggestion_json"])
            e = raw_s["entry"]
            suggestion = Proposal(
                raw_s["text"], IndexEntry(e["title"], e["file"], e["hook"])
            )
        return Verdict(
            row["verdict"],
            row["summary"],
            json.loads(row["evidence_json"]),
            suggestion,
            verified_at=verified_at,
        )

    def put_verdict(self, memory: Memory, harness: Harness, verdict: Verdict) -> None:
        suggestion_json = None
        if verdict.suggestion:
            e = verdict.suggestion.entry
            suggestion_json = json.dumps(
                {
                    "text": verdict.suggestion.text,
                    "entry": {"title": e.title, "file": e.file, "hook": e.hook},
                }
            )
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO verdicts (
                    path, content_hash, model, effort, verdict, summary,
                    evidence_json, suggestion_json, verified_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _key(memory.path),
                    content_hash(memory),
                    harness.model or "",
                    harness.effort or "",
                    verdict.verdict,
                    verdict.summary,
                    json.dumps(verdict.evidence),
                    suggestion_json,
                    verdict.verified_at.isoformat(),
                ),
            )

    def drop_verdicts(self, paths: Iterable[Path]) -> None:
        rows = [(_key(p),) for p in paths]
        if not rows:
            return
        with self.conn:
            self.conn.executemany("DELETE FROM verdicts WHERE path = ?", rows)

    # --- reviews ------------------------------------------------------------------

    def get_reviewed(
        self,
        memory: Memory,
        cooldown: timedelta,
        now: datetime | None = None,
    ) -> datetime | None:
        if cooldown <= timedelta(0):
            return None
        row = self.conn.execute(
            """
            SELECT MAX(reviewed_at) AS reviewed_at
            FROM reviews
            WHERE path = ? AND content_hash = ?
            """,
            (_key(memory.path), content_hash(memory)),
        ).fetchone()
        if row is None or row["reviewed_at"] is None:
            return None
        try:
            reviewed_at = datetime.fromisoformat(row["reviewed_at"])
        except ValueError:
            return None
        if (now or datetime.now(UTC)) - reviewed_at > cooldown:
            return None
        return reviewed_at

    # --- commit -------------------------------------------------------------------

    def commit(self, actions: list[CommitAction], now: datetime | None = None) -> None:
        """Apply disk changes, then update the snapshot, verdicts, and review log atomically."""
        ts = (now or datetime.now(UTC)).isoformat()
        changes = [_to_change(a) for a in actions if a.kind != "keep"]
        rewritten = apply(changes) if changes else {}

        with self.conn:
            for a in actions:
                if isinstance(a.item, Dangling):
                    if a.kind == "unindex":
                        self.conn.execute(
                            "DELETE FROM dangling WHERE project_dir = ? AND file = ?",
                            (_key(a.item.project.dir), a.item.entry.file),
                        )
                    continue

                mem = a.item
                mkey = _key(mem.path)
                pdir = _key(mem.project.dir)

                if a.kind == "keep":
                    self._insert_review(mkey, pdir, content_hash(mem), a.label, ts)
                elif a.kind == "delete":
                    self.conn.execute("DELETE FROM memories WHERE path = ?", (mkey,))
                    self.conn.execute("DELETE FROM verdicts WHERE path = ?", (mkey,))
                    self._insert_review(mkey, pdir, content_hash(mem), a.label, ts)
                elif a.kind == "rewrite":
                    assert a.proposal is not None
                    new_text = rewritten.get(mem.path, a.proposal.text)
                    updated = Memory(mem.project, mem.path, new_text, a.proposal.entry)
                    self._upsert_memory(updated, ts)
                    self.conn.execute("DELETE FROM verdicts WHERE path = ?", (mkey,))
                    self._insert_review(mkey, pdir, content_hash(updated), a.label, ts)

    def _insert_review(
        self,
        path: str,
        project_dir: str,
        chash: str,
        action: str,
        reviewed_at: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO reviews (path, project_dir, content_hash, action, reviewed_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (path, project_dir, chash, action, reviewed_at),
        )


def _to_change(a: CommitAction) -> Change:
    item = a.item
    if isinstance(item, Dangling):
        return Change("unindex", item.project, item.entry.file)
    if a.kind == "delete":
        return Change("delete", item.project, item.path.name)
    assert a.proposal is not None
    return Change(
        "rewrite", item.project, item.path.name, a.proposal.text, a.proposal.entry
    )
