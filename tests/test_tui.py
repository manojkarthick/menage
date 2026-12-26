"""Headless Textual TUI tests running fully offline against demo fixtures + FakeLLM."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from menage.app import (
    Menage,
    ProposalScreen,
    ReviewScreen,
    StartScreen,
    SummaryScreen,
)
from menage.db import Database
from menage.demo import FakeLLM, prepare_demo
from menage.llm import ClaudeError, Harness, Verdict
from menage.store import Memory, discover


class TuiFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.demo_dir = Path(self._tmp.name) / "demo"
        self.env = prepare_demo(self.demo_dir, delay=0.0)
        self.harness = Harness(self.env.config.model, self.env.config.effort)
        self.db = Database(self.env.db_path)

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def _app(
        self, *, preverify: bool = False, llm_client: FakeLLM | None = None
    ) -> Menage:
        return Menage(
            self.db,
            self.env.projects,
            self.harness,
            preverify=preverify,
            verify_cache_ttl=self.env.config.verify_cache_ttl,
            review_cooldown=self.env.config.review_cooldown,
            llm_client=llm_client or self.env.llm,
        )

    async def test_start_screen_filter_sort_and_recent_skip(self) -> None:
        app = self._app(preverify=False)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            start = app.screen
            self.assertIsInstance(start, StartScreen)
            assert isinstance(start, StartScreen)

            # Recently reviewed memory (user_release_notes.md, 6h ago < 12h cooldown)
            # should be loaded into app.reviewed.
            reviewed_names = {p.name for p in app.reviewed}
            self.assertIn("user_release_notes.md", reviewed_names)

            # Demo verify_cache_ttl is 2h 30m: 3h-old verdict expires, newer ones load.
            verdict_names = {p.name for p in app.verdicts}
            self.assertNotIn("user_pr_style.md", verdict_names)
            self.assertIn("feedback_table_tests.md", verdict_names)

            # Filter narrows visible items.
            await pilot.press("slash")
            await pilot.press(*"Buildkite")
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(len(start.visible_items), 1)
            self.assertEqual(
                start.visible_items[0].entry.file, "reference_ci_dashboard.md"
            )  # type: ignore[union-attr]

            # Clear filter and toggle sort order.
            await pilot.press("escape")
            await pilot.pause()
            self.assertGreater(len(start.visible_items), 1)
            self.assertEqual(start.order, "oldest")
            await pilot.press("o")
            self.assertEqual(start.order, "project")

    async def test_review_actions_and_apply_commits_to_disk_and_sqlite(self) -> None:
        app = self._app(preverify=False)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            # Focus widgets project in sidebar and press enter to review its due items.
            widgets_idx = next(
                i + 1 for i, p in enumerate(app.projects) if p.name == "widgets"
            )
            scope_list = app.screen.query_one("#scope-list")
            scope_list.highlighted = widgets_idx  # type: ignore[attr-defined]
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()

            self.assertIsInstance(app.screen, ReviewScreen)
            # Recently reviewed user_release_notes.md should be skipped in the due queue.
            queued_files = [
                i.path.name if isinstance(i, Memory) else i.entry.file
                for i in app.items
            ]
            self.assertNotIn("user_release_notes.md", queued_files)
            self.assertIn("removed_feature.md", queued_files)

            # Drive each item in the widgets queue by its filename.
            while isinstance(app.screen, ReviewScreen):
                item = app.screen.item
                if isinstance(item, Memory):
                    name = item.path.name
                    if name == "reference_ci_dashboard.md":
                        await pilot.press("d")
                    elif name == "project_api_v1_freeze.md":
                        await pilot.press("f")
                        await pilot.pause()
                        self.assertIsInstance(app.screen, ProposalScreen)
                        await pilot.press("y")
                    elif name == "orphan_notes.md":
                        await pilot.press("i")
                        await pilot.pause()
                        self.assertIsInstance(app.screen, ProposalScreen)
                        await pilot.press("y")
                    else:
                        await pilot.press("k")
                else:
                    # Dangling entry: remove line
                    await pilot.press("d")
                await pilot.pause()

            self.assertIsInstance(app.screen, SummaryScreen)
            await pilot.press("enter")
            await pilot.pause()

        # Verify disk + SQLite after apply.
        reloaded = {p.name: p for p in discover(self.env.root)}
        widgets = reloaded["widgets"]
        mem_by_file = {m.path.name: m for m in widgets.memories}

        self.assertNotIn("reference_ci_dashboard.md", mem_by_file)
        self.assertIn(
            "API v1 deprecated", mem_by_file["project_api_v1_freeze.md"].title
        )
        self.assertIsNotNone(mem_by_file["orphan_notes.md"].entry)
        self.assertEqual(widgets.dangling, [])

        # SQLite should reflect the applied state and audit log.
        db_files = {
            r["file"]
            for r in self.db.conn.execute(
                "SELECT file FROM memories WHERE project_dir = ?",
                (str(widgets.dir.resolve()),),
            )
        }
        self.assertNotIn("reference_ci_dashboard.md", db_files)
        self.assertEqual(
            self.db.conn.execute("SELECT COUNT(*) FROM dangling").fetchone()[0], 0
        )
        actions = {
            r["action"]
            for r in self.db.conn.execute("SELECT action FROM reviews").fetchall()
        }
        self.assertTrue({"keep", "delete", "fix", "index"}.issubset(actions))

    async def test_live_verify_error_retry_and_agentic_amend(self) -> None:
        attempts = 0

        def flaky_verify(memory: Memory, harness: Harness) -> Verdict:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ClaudeError("simulated offline error")
            return Verdict(
                "accurate",
                "Verified on retry.",
                ["src/billing/tax.py:42"],
                None,
                verified_at=datetime.now(UTC),
            )

        fake = FakeLLM(on_verify=flaky_verify)
        app = self._app(preverify=False, llm_client=fake)

        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            billing_idx = next(
                i + 1 for i, p in enumerate(app.projects) if p.name == "billing"
            )
            scope_list = app.screen.query_one("#scope-list")
            scope_list.highlighted = billing_idx  # type: ignore[attr-defined]
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()

            review = app.screen
            assert isinstance(review, ReviewScreen)
            first_mem = review.item
            assert isinstance(first_mem, Memory)

            # First verify raises ClaudeError.
            await pilot.press("v")
            await pilot.pause()
            self.assertIsInstance(app.verdicts.get(first_mem.path), ClaudeError)

            # Retry succeeds and caches the verdict in SQLite.
            await pilot.press("v")
            await pilot.pause()
            verdict = app.verdicts.get(first_mem.path)
            self.assertIsInstance(verdict, Verdict)
            self.assertIsNotNone(
                self.db.get_verdict(
                    first_mem, self.harness, ttl=self.env.config.verify_cache_ttl
                )
            )

            # Agentic edit + refine offline via FakeLLM.
            await pilot.press("a")
            await pilot.pause()
            self.assertIsInstance(app.screen, ProposalScreen)
            await pilot.press(*"mention currency precision")
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press("r")
            await pilot.press(*"keep it under two lines")
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()

            self.assertEqual(len(fake.amend_calls), 2)
            self.assertEqual(
                fake.amend_calls[-1][1],
                ["mention currency precision", "keep it under two lines"],
            )

            # Finish and quit without saving -> disk file should stay untouched.
            original_text = first_mem.path.read_text()
            await pilot.press("q")
            await pilot.pause()
            self.assertIsInstance(app.screen, SummaryScreen)
            await pilot.press("q")
            await pilot.pause()

        self.assertEqual(first_mem.path.read_text(), original_text)


if __name__ == "__main__":
    unittest.main()
