"""Tests that every demo fixture parses, materializes, discovers, and syncs cleanly."""

from __future__ import annotations

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from menage.config import Config
from menage.db import Database
from menage.demo import MARKER, parse_ago, prepare_demo
from menage.llm import Harness


class DemoFixtureTests(unittest.TestCase):
    def test_parse_ago(self) -> None:
        self.assertEqual(
            parse_ago("2d4h30m").total_seconds(), 2 * 86400 + 4 * 3600 + 1800
        )
        with self.assertRaises(ValueError):
            parse_ago("not-a-duration")

    def test_prepare_demo_loads_all_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp) / "demo"
            env = prepare_demo(demo_dir)

            self.assertTrue((demo_dir / MARKER).exists())
            self.assertTrue((demo_dir / "config.toml").exists())
            self.assertNotEqual(env.config, Config())
            self.assertEqual(env.config.model, "sonnet")
            self.assertEqual(env.config.effort, "low")
            self.assertEqual(
                env.config.verify_cache_ttl, timedelta(hours=2, minutes=30)
            )
            self.assertEqual(env.config.review_cooldown, timedelta(hours=12))
            names = {p.name for p in env.projects}
            self.assertIn("widgets", names)
            self.assertIn("billing", names)

            no_repo = [p for p in env.projects if p.cwd is None]
            self.assertEqual(len(no_repo), 1)

            with Database(env.db_path) as db:
                mem_count = db.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[
                    0
                ]
                dangling_count = db.conn.execute(
                    "SELECT COUNT(*) FROM dangling"
                ).fetchone()[0]
                verdict_count = db.conn.execute(
                    "SELECT COUNT(*) FROM verdicts"
                ).fetchone()[0]
                review_count = db.conn.execute(
                    "SELECT COUNT(*) FROM reviews"
                ).fetchone()[0]

            self.assertGreaterEqual(mem_count, 7)
            self.assertEqual(dangling_count, 1)
            self.assertGreaterEqual(verdict_count, 4)
            self.assertEqual(review_count, 1)

            # Rerunning into the same demo dir replaces it cleanly.
            env2 = prepare_demo(demo_dir, harness=Harness("sonnet"))
            self.assertEqual(len(env2.projects), len(env.projects))

    def test_refuses_to_overwrite_non_demo_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            non_demo = Path(tmp) / "existing"
            non_demo.mkdir()
            (non_demo / "keep.txt").write_text("do not delete")
            with self.assertRaises(RuntimeError):
                prepare_demo(non_demo)
            self.assertTrue((non_demo / "keep.txt").exists())


if __name__ == "__main__":
    unittest.main()
