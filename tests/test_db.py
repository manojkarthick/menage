"""Tests for the SQLite backing store and disk sync/commit lifecycle."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from menage.db import CommitAction, Database
from menage.llm import Harness, Proposal, Verdict
from menage.store import IndexEntry, discover


def _write_memory(
    project_dir: Path,
    filename: str,
    title: str,
    hook: str,
    body: str,
    *,
    indexed: bool = True,
    mem_type: str = "feedback",
) -> Path:
    memory_dir = project_dir / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    text = f"---\nname: {title}\ndescription: {hook}\ntype: {mem_type}\n---\n\n{body}\n"
    path = memory_dir / filename
    path.write_text(text)
    if indexed:
        index_path = memory_dir / "MEMORY.md"
        existing = index_path.read_text() if index_path.exists() else ""
        index_path.write_text(existing + f"- [{title}]({filename}) — {hook}\n")
    return path


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "projects"
        self.root.mkdir()
        self.db = Database(self.tmp / "menage.db")

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_sync_and_prune_scoped_to_root(self) -> None:
        p1 = self.root / "-tmp-app-one"
        _write_memory(p1, "a.md", "Alpha", "hook a", "body a")
        _write_memory(p1, "orphan.md", "Orphan", "hook o", "body o", indexed=False)
        (p1 / "memory" / "MEMORY.md").write_text(
            (p1 / "memory" / "MEMORY.md").read_text() + "- [Ghost](missing.md) — gone\n"
        )

        other_root = self.tmp / "other-projects"
        other_root.mkdir()
        p_other = other_root / "-tmp-other"
        _write_memory(p_other, "o.md", "Other", "hook", "body")

        self.db.sync(other_root, discover(other_root))
        self.db.sync(self.root, discover(self.root))

        mems = self.db.conn.execute(
            "SELECT file, indexed FROM memories ORDER BY file"
        ).fetchall()
        self.assertEqual(
            [(r["file"], r["indexed"]) for r in mems],
            [("a.md", 1), ("o.md", 1), ("orphan.md", 0)],
        )
        dangling = self.db.conn.execute("SELECT file FROM dangling").fetchall()
        self.assertEqual([r["file"] for r in dangling], ["missing.md"])

        # Remove p1's orphan file and re-sync self.root; other_root must stay untouched.
        (p1 / "memory" / "orphan.md").unlink()
        self.db.sync(self.root, discover(self.root))
        mems = self.db.conn.execute(
            "SELECT file FROM memories ORDER BY file"
        ).fetchall()
        self.assertEqual([r["file"] for r in mems], ["a.md", "o.md"])

    def test_verdict_cache_model_isolation_and_ttl(self) -> None:
        p1 = self.root / "-tmp-app"
        _write_memory(p1, "a.md", "Alpha", "hook", "body")
        projects = discover(self.root)
        mem = projects[0].memories[0]

        now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
        suggestion = Proposal(
            mem.text + "\nupdated\n",
            IndexEntry("Alpha 2", "a.md", "new hook"),
        )
        v_sonnet = Verdict(
            "outdated", "stale", ["git log"], suggestion, verified_at=now
        )
        v_opus = Verdict("accurate", "still good", [], None, verified_at=now)

        self.db.put_verdict(mem, Harness("sonnet"), v_sonnet)
        self.db.put_verdict(mem, Harness("opus", "high"), v_opus)

        got_sonnet = self.db.get_verdict(
            mem, Harness("sonnet"), ttl=timedelta(hours=6), now=now + timedelta(hours=1)
        )
        got_opus = self.db.get_verdict(
            mem,
            Harness("opus", "high"),
            ttl=timedelta(hours=6),
            now=now + timedelta(hours=1),
        )
        self.assertIsNotNone(got_sonnet)
        assert got_sonnet is not None
        self.assertEqual(got_sonnet.verdict, "outdated")
        self.assertIsNotNone(got_sonnet.suggestion)
        assert got_sonnet.suggestion is not None
        self.assertEqual(got_sonnet.suggestion.entry.title, "Alpha 2")

        self.assertIsNotNone(got_opus)
        assert got_opus is not None
        self.assertEqual(got_opus.verdict, "accurate")
        self.assertIsNone(
            self.db.get_verdict(
                mem,
                Harness("opus"),
                ttl=timedelta(hours=6),
                now=now + timedelta(hours=1),
            )
        )

        # Expired beyond TTL
        self.assertIsNone(
            self.db.get_verdict(
                mem,
                Harness("sonnet"),
                ttl=timedelta(hours=6),
                now=now + timedelta(hours=7),
            )
        )
        self.db.prune_verdicts(ttl=timedelta(hours=6), now=now + timedelta(hours=7))
        count = self.db.conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
        self.assertEqual(count, 0)

    def test_commit_updates_disk_snapshot_verdicts_and_reviews(self) -> None:
        p1 = self.root / "-tmp-app"
        _write_memory(p1, "keep.md", "Keep", "hook k", "body k")
        _write_memory(p1, "del.md", "Delete", "hook d", "body d")
        _write_memory(p1, "fix.md", "Fix", "hook f", "old body")
        (p1 / "memory" / "MEMORY.md").write_text(
            (p1 / "memory" / "MEMORY.md").read_text()
            + "- [Ghost](ghost.md) — missing\n"
        )

        projects = discover(self.root)
        self.db.sync(self.root, projects)
        project = projects[0]
        by_name = {m.path.name: m for m in project.memories}

        now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
        self.db.put_verdict(
            by_name["fix.md"],
            Harness(),
            Verdict("outdated", "old", [], None, verified_at=now),
        )
        self.db.put_verdict(
            by_name["del.md"],
            Harness(),
            Verdict("wrong", "bad", [], None, verified_at=now),
        )

        new_text = by_name["fix.md"].text.replace("old body", "new body")
        proposal = Proposal(new_text, IndexEntry("Fixed", "fix.md", "hook f"))

        self.db.commit(
            [
                CommitAction(by_name["keep.md"], "keep", "keep"),
                CommitAction(by_name["del.md"], "delete", "delete"),
                CommitAction(by_name["fix.md"], "rewrite", "fix", proposal),
                CommitAction(project.dangling[0], "unindex", "remove line"),
            ],
            now=now,
        )

        # Disk checks
        self.assertFalse((p1 / "memory" / "del.md").exists())
        self.assertIn("new body", (p1 / "memory" / "fix.md").read_text())
        index_text = (p1 / "memory" / "MEMORY.md").read_text()
        self.assertNotIn("del.md", index_text)
        self.assertNotIn("ghost.md", index_text)
        self.assertIn("- [Fixed](fix.md) — hook f", index_text)

        # DB snapshot checks
        mem_files = [
            r["file"]
            for r in self.db.conn.execute("SELECT file FROM memories ORDER BY file")
        ]
        self.assertEqual(mem_files, ["fix.md", "keep.md"])
        self.assertEqual(
            self.db.conn.execute("SELECT COUNT(*) FROM dangling").fetchone()[0], 0
        )
        self.assertEqual(
            self.db.conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0], 0
        )

        # Review log & cooldown checks
        actions = [
            r["action"]
            for r in self.db.conn.execute("SELECT action FROM reviews ORDER BY id")
        ]
        self.assertEqual(actions, ["keep", "delete", "fix"])

        reloaded = {m.path.name: m for m in discover(self.root)[0].memories}
        self.assertEqual(
            self.db.get_reviewed(
                reloaded["keep.md"],
                cooldown=timedelta(days=7),
                now=now + timedelta(days=1),
            ),
            now,
        )
        self.assertEqual(
            self.db.get_reviewed(
                reloaded["fix.md"],
                cooldown=timedelta(days=7),
                now=now + timedelta(days=1),
            ),
            now,
        )
        self.assertIsNone(
            self.db.get_reviewed(
                reloaded["keep.md"],
                cooldown=timedelta(days=7),
                now=now + timedelta(days=8),
            )
        )

    def test_cached_cwds_reuse_and_invalidation(self) -> None:
        repo = self.tmp / "real-repo"
        repo.mkdir()
        p1 = self.root / "-unencoded-name"
        _write_memory(p1, "a.md", "Alpha", "hook", "body")
        (p1 / "session.jsonl").write_text(f'{{"cwd": "{repo}"}}\n')

        projects = discover(self.root)
        self.assertEqual(projects[0].cwd, repo)
        self.db.sync(self.root, projects)

        # Remove transcript; cached_cwds should still resolve repo without rescanning.
        (p1 / "session.jsonl").unlink()
        reloaded = discover(self.root, cached_cwds=self.db.cached_cwds())
        self.assertEqual(reloaded[0].cwd, repo)

        # If the cached directory disappears, discover ignores the stale cache entry.
        repo.rmdir()
        missing = discover(self.root, cached_cwds=self.db.cached_cwds())
        self.assertIsNone(missing[0].cwd)


if __name__ == "__main__":
    unittest.main()
