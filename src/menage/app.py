"""Textual UI: pick projects, review memories one at a time, apply on the summary screen."""

from __future__ import annotations

import asyncio
import difflib
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar, Literal, cast

from rich.console import Group
from rich.markup import escape
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Footer,
    Input,
    Markdown,
    OptionList,
    Static,
)
from textual.widgets.option_list import Option

from .db import CommitAction, Database
from .llm import LLM, ClaudeError, ClaudeLLM, Harness, Proposal, Verdict
from .store import Dangling, IndexEntry, Memory, Project

Item = Memory | Dangling

VERIFY_CONCURRENCY = 3
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

VERDICT_STYLE = {
    "accurate": ("✓", "green"),
    "outdated": ("⚠", "yellow"),
    "wrong": ("✗", "red"),
    "unknown": ("?", "cyan"),
}


@dataclass
class Decision:
    item: Item
    kind: str  # "keep" | "delete" | "rewrite" | "unindex"
    label: str  # what the summary shows: keep, delete, agentic edit, manual edit, fix, index, remove line
    proposal: Proposal | None = None


# Order labels appear in on the summary; keep first, then the changes.
LABEL_ORDER = (
    "keep",
    "delete",
    "remove line",
    "fix",
    "agentic edit",
    "manual edit",
    "index",
)
UNDECIDED = ("skipped", "not reached")


def age(dt: datetime) -> str:
    days = (datetime.now(UTC) - dt).days
    return "today" if days < 1 else f"{days}d"


def time_ago(dt: datetime) -> str:
    seconds = max(0, int((datetime.now(UTC) - dt).total_seconds()))
    if seconds < 60:
        return "just now"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours}h ago"
    return f"{hours // 24}d ago"


def key(item: Item) -> tuple:
    if isinstance(item, Memory):
        return ("memory", item.path)
    return ("dangling", item.project.dir, item.entry.file)


def item_path(item: Item) -> str:
    file = item.path.name if isinstance(item, Memory) else "MEMORY.md"
    return f"{item.project.name}/{file}"


def diff(memory: Memory, proposal: Proposal) -> str:
    old_entry = memory.entry.render() if memory.entry else ""
    parts = []
    if old_entry != proposal.entry.render():
        parts += [
            "--- MEMORY.md",
            "+++ MEMORY.md",
            *([f"-{old_entry}"] if old_entry else []),
            f"+{proposal.entry.render()}",
        ]
    lines = difflib.unified_diff(
        memory.text.splitlines(),
        proposal.text.splitlines(),
        f"a/{memory.path.name}",
        f"b/{memory.path.name}",
        lineterm="",
    )
    parts += list(lines)
    return "\n".join(parts) or "(no changes)"


def open_in_editor(app: App, text: str) -> str:
    editor = shlex.split(os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi")
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(text)
    path = Path(f.name)
    try:
        with app.suspend():
            subprocess.run([*editor, str(path)], check=False)
        return path.read_text()
    finally:
        path.unlink()


class AuditScreen:
    @property
    def audit(self) -> Menage:
        return cast("Menage", cast("Screen", self).app)


# --- start screen -----------------------------------------------------------------


def project_items(project: Project) -> list[Item]:
    return [*project.memories, *project.dangling]


def sort_items(
    items: list[Item],
    order: Literal["oldest", "project"],
    project_order: dict[Path, int],
    reviewed: set[Path] | None = None,
) -> list[Item]:
    reviewed = reviewed or set()
    due_memories = [
        i for i in items if isinstance(i, Memory) and i.path not in reviewed
    ]
    recent_memories = [i for i in items if isinstance(i, Memory) and i.path in reviewed]
    dangling = [i for i in items if isinstance(i, Dangling)]
    mem_key = (
        (lambda m: m.modified)
        if order == "oldest"
        else (lambda m: (project_order.get(m.project.dir, 0), m.modified))
    )
    due_memories.sort(key=mem_key)
    recent_memories.sort(key=mem_key)
    dangling.sort(key=lambda d: project_order.get(d.project.dir, 0))
    return [*due_memories, *dangling, *recent_memories]


def item_matches(item: Item, query: str) -> bool:
    if not query:
        return True
    q = query.lower()
    if isinstance(item, Dangling):
        haystack = f"{item.project.name} {item.entry.title} {item.entry.file} {item.entry.hook} missing file"
    else:
        status = "not in memory.md" if item.entry is None else ""
        haystack = (
            f"{item.project.name} {item.title} {item.hook} {item.type} "
            f"{item.path.name} {status}"
        )
    return q in haystack.lower()


def selection_mark(selected: int, total: int) -> str:
    if total == 0 or selected == 0:
        return "[dim][ ][/]"
    if selected == total:
        return "[green][✓][/]"
    return "[cyan][-][/]"


class NavOptionList(OptionList):
    """OptionList where Enter triggers review instead of mouse-click-equivalent select."""

    BINDINGS: ClassVar = [
        Binding("enter", "screen.review_highlighted", "review", show=False),
    ]


class StartScreen(AuditScreen, Screen):
    BINDINGS: ClassVar = [
        Binding("space", "toggle_select", "select"),
        Binding("enter", "review_highlighted", "review from here"),
        Binding("r", "review_selected", "review selected"),
        Binding("a", "toggle_all_visible", "select all"),
        Binding("o", "toggle_order", "order"),
        Binding("slash", "open_filter", "filter"),
        Binding("escape", "clear_filter", "clear filter", show=False),
        Binding("left", "focus_sidebar", "projects", show=False),
        Binding("right", "focus_memories", "memories", show=False),
        Binding("q", "app.quit", "quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.selected_keys: set[tuple] = set()
        self.active_scope: Project | None = None
        self.order: Literal["oldest", "project"] = "oldest"
        self.filter_text = ""
        self.visible_items: list[Item] = []
        self.column_widths: list[int] = []

    def _project_order(self) -> dict[Path, int]:
        return {p.dir: i for i, p in enumerate(self.audit.projects)}

    def _all_items(self) -> list[Item]:
        return [i for p in self.audit.projects for i in project_items(p)]

    def _scope_items(self, scope: Project | None) -> list[Item]:
        return project_items(scope) if scope is not None else self._all_items()

    def _is_recent(self, item: Item) -> bool:
        return isinstance(item, Memory) and item.path in self.audit.reviewed

    def _due_items(self, items: list[Item]) -> list[Item]:
        return [i for i in items if not self._is_recent(i)]

    def compose(self) -> ComposeResult:
        yield Static(id="title")
        with Horizontal(id="workspace"):
            with Vertical(id="sidebar"):
                yield Static("[b]Projects[/]", id="sidebar-header")
                yield NavOptionList(id="scope-list")
            with Vertical(id="main-pane"):
                with Horizontal(id="list-header"):
                    yield Static(id="scope-title")
                    yield Static(id="order-label")
                yield Input(
                    placeholder="Filter memories… (Enter to browse, Esc to clear)",
                    id="filter-input",
                )
                yield NavOptionList(id="memory-list")
                with VerticalScroll(id="preview"):
                    yield Static(id="preview-header")
                    yield Markdown(id="preview-body")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#filter-input").display = False
        self._refresh_title()
        self._populate_sidebar()
        self._refresh_memories()
        scope_list = self.query_one("#scope-list", NavOptionList)
        scope_list.highlighted = 0
        scope_list.focus()

    def _refresh_title(self) -> None:
        projects = self.audit.projects
        total = sum(len(p.memories) for p in projects)
        due = sum(
            1 for p in projects for m in p.memories if m.path not in self.audit.reviewed
        )
        due_part = f"[yellow]{due} due[/]" if due else "[dim]0 due[/]"
        verify = "on" if self.audit.preverify else "off"
        selected = len(self.selected_keys)
        badge = f"   [cyan]{selected} selected[/]" if selected else ""
        self.query_one("#title", Static).update(
            f"[b]ménage[/]  {len(projects)} projects · {total} memories · {due_part}"
            f"   [dim]pre-verify {verify}[/]{badge}"
        )

    def _scope_prompt(self, scope: Project | None) -> str:
        items = self._scope_items(scope)
        due = self._due_items(items)
        sel = sum(1 for i in items if key(i) in self.selected_keys)
        mark = selection_mark(sel, len(items))
        if len(due) < len(items):
            due_part = f"[yellow]{len(due)}[/]" if due else "[dim]0[/]"
            count = f"{due_part}[dim]/{len(items)}[/]"
        else:
            count = f"[dim]{len(items)}[/]"
        if scope is None:
            return f"{mark} [b]All projects[/]  {count}"
        name = escape(scope.name)
        warn = " [yellow]⚠[/]" if scope.issues else ""
        no_repo = " [dim](no repo)[/]" if not scope.cwd else ""
        return f"{mark} {name}  {count}{warn}{no_repo}"

    def _populate_sidebar(self) -> None:
        scope_list = self.query_one("#scope-list", NavOptionList)
        options = [Option(self._scope_prompt(None), id="all")]
        for i, p in enumerate(self.audit.projects):
            options.append(Option(self._scope_prompt(p), id=f"project-{i}"))
        scope_list.set_options(options)

    def _refresh_sidebar_prompts(self) -> None:
        scope_list = self.query_one("#scope-list", NavOptionList)
        scope_list.replace_option_prompt_at_index(0, self._scope_prompt(None))
        for i, p in enumerate(self.audit.projects):
            scope_list.replace_option_prompt_at_index(i + 1, self._scope_prompt(p))

    def _memory_cells(self, item: Item) -> tuple[Text, ...]:
        """Fixed columns after mark, verdict and title: type, age, [project], status."""
        project = (
            (Text(item.project.name, style="dim"),) if self.active_scope is None else ()
        )
        if isinstance(item, Dangling):
            return (Text(), Text(), *project, Text("missing file", style="yellow"))
        status = Text(style="dim")
        if (reviewed_at := self.audit.reviewed.get(item.path)) is not None:
            status.append(f"reviewed {time_ago(reviewed_at)}")
        if item.entry is None:
            status.append(" · " if status else "")
            status.append("not in MEMORY.md", style="not dim yellow")
        return (
            Text(item.type, style="dim"),
            Text(age(item.modified), style="dim"),
            *project,
            status,
        )

    def _memory_prompt(self, item: Item) -> Table:
        # Each option is its own one-row grid; the shared widths from
        # _refresh_memories line the fixed columns up, and the title takes the rest.
        mark = "[green][✓][/]" if key(item) in self.selected_keys else "[dim][ ][/]"
        badge = ""
        if isinstance(item, Dangling):
            title = Text(f"Missing file: {item.entry.file}", style="yellow")
        else:
            title = Text(
                item.title, style="dim" if item.path in self.audit.reviewed else ""
            )
            if isinstance(state := self.audit.verdicts.get(item.path), Verdict):
                icon, color = VERDICT_STYLE[state.verdict]
                badge = f"[{color}]{icon}[/]"
        row = Table.grid(expand=True, padding=(0, 2))
        row.add_column(width=5)
        row.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        for i, width in enumerate(self.column_widths):
            row.add_column(
                width=width,
                no_wrap=True,
                overflow="ellipsis",
                justify="right" if i == 1 else "left",
            )
        row.add_row(f"{mark} {badge}", title, *self._memory_cells(item))
        return row

    def _refresh_memories(self, preserve_key: tuple | None = None) -> None:
        raw = self._scope_items(self.active_scope)
        filtered = [i for i in raw if item_matches(i, self.filter_text)]
        self.visible_items = sort_items(
            filtered, self.order, self._project_order(), set(self.audit.reviewed)
        )

        scope_name = (
            escape(self.active_scope.name) if self.active_scope else "All projects"
        )
        count_text = (
            f"{len(self.visible_items)}/{len(raw)}"
            if self.filter_text
            else str(len(raw))
        )
        self.query_one("#scope-title", Static).update(
            f"[b]{scope_name}[/]  [dim]{count_text}[/]"
        )
        order_name = "oldest first" if self.order == "oldest" else "by project"
        self.query_one("#order-label", Static).update(f"[dim]order: {order_name}[/]")

        cells = [self._memory_cells(item) for item in self.visible_items]
        self.column_widths = [max(map(len, column)) for column in zip(*cells)]
        mem_list = self.query_one("#memory-list", NavOptionList)
        mem_list.set_options(
            [Option(self._memory_prompt(item)) for item in self.visible_items]
        )
        if self.visible_items:
            target = 0
            if preserve_key is not None:
                for idx, item in enumerate(self.visible_items):
                    if key(item) == preserve_key:
                        target = idx
                        break
            mem_list.highlighted = target
            self._update_preview(self.visible_items[target])
        else:
            self._update_preview(None)

    def _update_preview(self, item: Item | None) -> None:
        header = self.query_one("#preview-header", Static)
        body = self.query_one("#preview-body", Markdown)
        if item is None:
            header.update("[dim]No matching memories.[/]")
            body.update("")
            return
        if isinstance(item, Dangling):
            header.update(
                f"[b]Missing file: {escape(item.entry.file)}[/]  "
                f"[dim]{escape(item.project.name)}[/]\n"
                "[yellow]MEMORY.md links to this file, but it doesn't exist on disk.[/]"
            )
            body.update(f"```\n{item.entry.render()}\n```")
        else:
            title = escape(item.title)
            meta = f"{escape(item.project.name)} · {escape(item.type)} · {age(item.modified)} old"
            lines = [f"[b]{title}[/]  [dim]{meta}[/]"]
            if item.entry is None:
                lines.append(
                    "[yellow]Not in MEMORY.md — Claude won't load this file automatically.[/]"
                )
            if item.hook:
                lines.append(f"[dim]{escape(item.hook)}[/]")
            header.update("\n".join(lines))
            body.update(item.body)
        self.query_one("#preview").scroll_home(animate=False)

    def _highlighted_scope(self) -> Project | None:
        scope_list = self.query_one("#scope-list", NavOptionList)
        idx = scope_list.highlighted
        if idx is None or idx == 0:
            return None
        return self.audit.projects[idx - 1]

    def _highlighted_memory(self) -> Item | None:
        mem_list = self.query_one("#memory-list", NavOptionList)
        idx = mem_list.highlighted
        if idx is None or idx >= len(self.visible_items):
            return None
        return self.visible_items[idx]

    @on(OptionList.OptionHighlighted, "#scope-list")
    def on_scope_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        idx = event.option_index
        new_scope = None if idx == 0 else self.audit.projects[idx - 1]
        if new_scope is not self.active_scope:
            self.active_scope = new_scope
            self._refresh_memories()

    @on(OptionList.OptionHighlighted, "#memory-list")
    def on_memory_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        idx = event.option_index
        if 0 <= idx < len(self.visible_items):
            self._update_preview(self.visible_items[idx])

    @on(Input.Changed, "#filter-input")
    def on_filter_changed(self, event: Input.Changed) -> None:
        self.filter_text = event.value.strip()
        self._refresh_memories()

    @on(Input.Submitted, "#filter-input")
    def on_filter_submitted(self) -> None:
        if self.visible_items:
            self.query_one("#memory-list", NavOptionList).focus()
        else:
            self.query_one("#scope-list", NavOptionList).focus()

    def action_focus_sidebar(self) -> None:
        self.query_one("#scope-list", NavOptionList).focus()

    def action_focus_memories(self) -> None:
        if self.visible_items:
            self.query_one("#memory-list", NavOptionList).focus()

    def action_open_filter(self) -> None:
        flt = self.query_one("#filter-input", Input)
        flt.display = True
        flt.focus()

    def action_clear_filter(self) -> None:
        flt = self.query_one("#filter-input", Input)
        if flt.display or self.filter_text:
            flt.value = ""
            self.filter_text = ""
            flt.display = False
            self._refresh_memories()
            if self.visible_items:
                self.query_one("#memory-list", NavOptionList).focus()
            else:
                self.query_one("#scope-list", NavOptionList).focus()

    def action_toggle_order(self) -> None:
        current = self._highlighted_memory()
        self.order = "project" if self.order == "oldest" else "oldest"
        self._refresh_memories(preserve_key=key(current) if current else None)

    def action_toggle_select(self) -> None:
        focused = self.focused
        scope_list = self.query_one("#scope-list", NavOptionList)
        mem_list = self.query_one("#memory-list", NavOptionList)

        if focused is scope_list:
            items = self._scope_items(self._highlighted_scope())
            targets = self._due_items(items) or items
            keys = {key(i) for i in targets}
            if keys and keys.issubset(self.selected_keys):
                self.selected_keys -= keys
            else:
                self.selected_keys |= keys
            self._refresh_title()
            self._refresh_sidebar_prompts()
            for idx, item in enumerate(self.visible_items):
                mem_list.replace_option_prompt_at_index(idx, self._memory_prompt(item))
        elif focused is mem_list:
            idx = mem_list.highlighted
            if idx is None or idx >= len(self.visible_items):
                return
            item = self.visible_items[idx]
            k = key(item)
            if k in self.selected_keys:
                self.selected_keys.remove(k)
            else:
                self.selected_keys.add(k)
            mem_list.replace_option_prompt_at_index(idx, self._memory_prompt(item))
            self._refresh_title()
            self._refresh_sidebar_prompts()

    def action_toggle_all_visible(self) -> None:
        if not self.visible_items:
            return
        targets = self._due_items(self.visible_items) or self.visible_items
        keys = {key(i) for i in targets}
        if keys.issubset(self.selected_keys):
            self.selected_keys -= keys
        else:
            self.selected_keys |= keys
        self._refresh_title()
        self._refresh_sidebar_prompts()
        mem_list = self.query_one("#memory-list", NavOptionList)
        for idx, item in enumerate(self.visible_items):
            mem_list.replace_option_prompt_at_index(idx, self._memory_prompt(item))

    def action_review_highlighted(self) -> None:
        focused = self.focused
        scope_list = self.query_one("#scope-list", NavOptionList)
        mem_list = self.query_one("#memory-list", NavOptionList)

        if focused is mem_list:
            idx = mem_list.highlighted
            if idx is not None and idx < len(self.visible_items):
                item = self.visible_items[idx]
                if self._is_recent(item):
                    self.start([item])
                else:
                    # Start at the highlighted due memory and wrap around remaining
                    # due visible items, skipping recently reviewed ones.
                    due = self._due_items(self.visible_items)
                    pos = due.index(item)
                    self.start(due[pos:] + due[:pos])
        elif focused is scope_list:
            items = sort_items(
                self._due_items(self._scope_items(self._highlighted_scope())),
                self.order,
                self._project_order(),
            )
            if not items:
                self.notify(
                    "All memories here were recently reviewed. Press enter on one to re-review.",
                    severity="information",
                )
                return
            self.start(items)

    def action_review_selected(self) -> None:
        if self.selected_keys:
            chosen = [i for i in self._all_items() if key(i) in self.selected_keys]
            items = sort_items(
                chosen, self.order, self._project_order(), set(self.audit.reviewed)
            )
        else:
            items = self._due_items(self.visible_items)
            if not items and self.visible_items:
                self.notify(
                    "All visible memories were recently reviewed. Press enter on one to re-review.",
                    severity="information",
                )
                return
        self.start(items)

    def start(self, items: list[Item]) -> None:
        if not items:
            self.notify("Nothing to review.", severity="warning")
            return
        self.audit.items = items
        if self.audit.preverify:
            for item in items:
                if isinstance(item, Memory):
                    self.audit.start_verify(item)
        self.app.push_screen(ReviewScreen())


# --- review screen ----------------------------------------------------------------


class ReviewScreen(AuditScreen, Screen):
    BINDINGS: ClassVar = [
        Binding("k", "keep", "keep"),
        Binding("d", "delete", "delete"),
        Binding("e", "edit", "manual edit"),
        Binding("a", "amend", "agentic edit"),
        Binding("v", "verify", "verify"),
        Binding("f", "fix", "review fix"),
        Binding("i", "index", "add to index"),
        Binding("s", "skip", "skip"),
        Binding("left", "back", "previous"),
        Binding("b,escape", "home", "home"),
        Binding("q", "finish", "finish"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.pos = 0
        self._spin = 0

    @property
    def item(self) -> Item:
        return self.audit.items[self.pos]

    def compose(self) -> ComposeResult:
        yield Static(id="status")
        with VerticalScroll(id="card"):
            yield Static(id="heading")
            yield Static(id="banner")
            yield Markdown(id="body")
            # Sits in the card's flow, right under the memory, rather than docked at
            # the bottom, so short memories don't leave a gap between the two.
            with Vertical(id="verify"):
                yield Static(id="verify-body")
                yield Static(id="fix-cta")
        yield Footer()

    def on_mount(self) -> None:
        self.set_interval(0.15, self._tick_verify)
        self.show()
        # is_mounted turns true only after on_mount returns, so show() skipped the
        # panel; draw it now in case the verdict came in before the review opened.
        self.call_after_refresh(self.refresh_verify)

    def _tick_verify(self) -> None:
        item = self.item
        result = (
            self.audit.verdicts.get(item.path) if isinstance(item, Memory) else None
        )
        if result in ("queued", "running"):
            self._spin = (self._spin + 1) % len(SPINNER)
            self.refresh_verify()

    def _verify_progress(self) -> tuple[int, int, int]:
        """Return (done, active, total) counts for memories in the current review."""
        memories = [i for i in self.audit.items if isinstance(i, Memory)]
        done = 0
        active = 0
        for m in memories:
            state = self.audit.verdicts.get(m.path)
            if state == "running":
                active += 1
            elif state not in (None, "queued"):
                done += 1
        return done, active, len(memories)

    def _update_status(self) -> None:
        item = self.item
        decision = self.audit.decisions.get(key(item))
        status = f"{escape(item.project.name)} · {self.pos + 1}/{len(self.audit.items)}"
        if isinstance(item, Memory):
            status += f"   {item.type} · {age(item.modified)} old"
            state = self.audit.verdicts.get(item.path)
            if state == "running":
                elapsed = int(
                    time.monotonic()
                    - self.audit.verify_started.get(item.path, time.monotonic())
                )
                status += f"   [cyan]{SPINNER[self._spin]} verifying ({elapsed}s)[/]"
            elif state == "queued":
                status += f"   [yellow]{SPINNER[self._spin]} verify queued[/]"
            elif isinstance(state, Verdict):
                icon, color = VERDICT_STYLE[state.verdict]
                status += f"   [{color}]{icon} {state.verdict}[/]"
        done, active, total = self._verify_progress()
        if total > 1 and (active > 0 or (0 < done < total)):
            status += f"   [dim]verified {done}/{total}[/]"
        if decision:
            status += f"   [reverse] staged: {decision.label} [/]"
        self.query_one("#status", Static).update(status)

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        item = self.item
        if isinstance(item, Dangling):
            return action not in {"edit", "amend", "verify", "fix", "index"}
        if action == "index":
            return item.entry is None
        if action == "fix":
            result = self.audit.verdicts.get(item.path)
            return isinstance(result, Verdict) and result.suggestion is not None
        return True

    def show(self) -> None:
        item = self.item
        decision = self.audit.decisions.get(key(item))
        self._update_status()

        banner = self.query_one("#banner", Static)
        body = self.query_one("#body", Markdown)
        if isinstance(item, Dangling):
            self.query_one("#heading", Static).update("[b]Dangling index line[/]")
            banner.update(
                "[yellow]MEMORY.md links to a file that doesn't exist.[/]  "
                "[b]d[/] removes the line."
            )
            body.update(f"```\n{item.entry.render()}\n```")
        else:
            proposal = decision.proposal if decision else None
            entry = proposal.entry if proposal else item.default_entry()
            text = proposal.text if proposal else item.text
            self.query_one("#heading", Static).update(
                f"[b]{escape(entry.title)}[/]\n[dim]index:[/] {escape(entry.hook)}"
            )
            if item.entry is None and not (decision and decision.kind == "rewrite"):
                banner.update(
                    "[yellow]Not in MEMORY.md, so Claude never loads it.[/]  "
                    "[b]i[/] adds it to the index."
                )
            else:
                banner.update("")
            body.update(Memory(item.project, item.path, text, entry).body)
        self.query_one("#card").scroll_home(animate=False)
        self.refresh_verify()
        self.refresh_bindings()

    def refresh_verify(self) -> None:
        if not self.is_mounted:
            return  # on_mount draws the panel once the screen is up
        self._update_status()
        box = self.query_one("#verify", Vertical)
        panel = self.query_one("#verify-body", Static)
        cta = self.query_one("#fix-cta", Static)
        item = self.item
        if not isinstance(item, Memory):
            box.display = False
            self.refresh_bindings()
            return
        box.display = True
        result = self.audit.verdicts.get(item.path)
        frame = SPINNER[self._spin]
        box.remove_class(*(f"-{v}" for v in VERDICT_STYLE))
        box.border_title = "verification"
        cta.display = False
        if result is None:
            panel.update("[dim]Not verified · press [b]v[/b] to verify[/]")
        elif result == "queued":
            done, active, total = self._verify_progress()
            panel.update(
                f"[yellow]{frame} Queued for verification…[/]  "
                f"[dim]({active} active · {done}/{total} done)[/]"
            )
        elif result == "running":
            elapsed = int(
                time.monotonic()
                - self.audit.verify_started.get(item.path, time.monotonic())
            )
            panel.update(
                f"[cyan]{frame} Verifying against codebase…[/]  [dim]({elapsed}s)[/]"
            )
        elif isinstance(result, Exception):
            panel.update(
                f"[red]✗ verify failed:[/] {escape(str(result))}  [dim](v to retry)[/]"
            )
        else:
            icon, color = VERDICT_STYLE[result.verdict]
            box.add_class(f"-{result.verdict}")
            box.border_title = (
                f"[{color}]{icon} {result.verdict}[/]  "
                f"[dim]verified {time_ago(result.verified_at)} · v to re-verify[/]"
            )
            parts: list = [Text(result.summary)]
            if result.evidence:
                # A grid gives each evidence line a hanging indent under its bullet.
                evidence = Table.grid(padding=(0, 1))
                evidence.add_column(style="dim")
                evidence.add_column()
                for e in result.evidence:
                    evidence.add_row("•", Text(e))
                parts += [Text("\nEvidence", style="bold"), evidence]
            panel.update(Group(*parts))
            if result.suggestion:
                cta.update("[b reverse] f [/] Review suggested fix  →")
                cta.display = True
        self.refresh_bindings()

    def decide(self, decision: Decision) -> None:
        self.audit.decisions[key(self.item)] = decision
        self.audit.skipped.discard(key(self.item))
        self.advance()

    def advance(self) -> None:
        if self.pos + 1 < len(self.audit.items):
            self.pos += 1
            self.show()
        else:
            self.app.push_screen(SummaryScreen())

    def action_keep(self) -> None:
        self.decide(Decision(self.item, "keep", "keep"))

    def action_delete(self) -> None:
        if isinstance(self.item, Dangling):
            self.decide(Decision(self.item, "unindex", "remove line"))
        else:
            self.decide(Decision(self.item, "delete", "delete"))

    def action_skip(self) -> None:
        # Skipping an item that already has a decision keeps that decision.
        if key(self.item) not in self.audit.decisions:
            self.audit.skipped.add(key(self.item))
        self.advance()

    def action_back(self) -> None:
        if self.pos > 0:
            self.pos -= 1
            self.show()

    def action_home(self) -> None:
        # Staged decisions live on the app, so they survive and reach the summary later.
        self.app.pop_screen()

    def action_finish(self) -> None:
        self.app.push_screen(SummaryScreen())

    def action_verify(self) -> None:
        assert isinstance(self.item, Memory)
        self.audit.start_verify(self.item, force=True)

    def current_proposal(self) -> Proposal | None:
        decision = self.audit.decisions.get(key(self.item))
        return decision.proposal if decision else None

    def propose(self, label: str, proposal: Proposal | None = None) -> None:
        memory = self.item
        assert isinstance(memory, Memory)

        def done(result: Proposal | None) -> None:
            if result:
                self.decide(Decision(memory, "rewrite", label, result))

        self.app.push_screen(
            ProposalScreen(memory, label, self.current_proposal(), proposal), done
        )

    def action_amend(self) -> None:
        self.propose("agentic edit")

    @on(events.Click, "#fix-cta")
    def _click_fix(self) -> None:
        self.action_fix()

    def action_fix(self) -> None:
        assert isinstance(self.item, Memory)
        result = self.audit.verdicts.get(self.item.path)
        assert isinstance(result, Verdict) and result.suggestion
        self.propose("fix", result.suggestion)

    def action_edit(self) -> None:
        memory = self.item
        assert isinstance(memory, Memory)
        base = self.current_proposal() or Proposal(memory.text, memory.default_entry())
        text = open_in_editor(self.app, base.text)
        if text == base.text:
            self.notify("No changes.")
            return
        self.propose("manual edit", Proposal(text, base.entry))

    def action_index(self) -> None:
        memory = self.item
        assert isinstance(memory, Memory)
        self.propose("index", Proposal(memory.text, memory.default_entry()))


# --- proposal modal: agentic edit, manual edit, fix, index ------------------------


class ProposalScreen(AuditScreen, ModalScreen[Proposal | None]):
    """Shows a proposed rewrite as a diff. For an agentic edit, asks Claude for the proposal first."""

    # Focus is moved by hand: the screen's keys must reach it unless an input is open.
    AUTO_FOCUS = ""

    BINDINGS: ClassVar = [
        Binding("y", "accept", "accept"),
        Binding("r", "refine", "refine"),
        Binding("e", "edit", "manual edit"),
        Binding("i", "edit_index", "edit index line"),
        Binding("n,escape", "discard", "discard"),
    ]

    def __init__(
        self,
        memory: Memory,
        label: str,
        base: Proposal | None,
        proposal: Proposal | None,
    ) -> None:
        super().__init__()
        self.memory = memory
        self.label = label
        self.base = base  # a staged rewrite that the amend builds on
        self.proposal = proposal
        self.agentic = proposal is None  # no proposal yet: Claude writes it
        self.instructions: list[str] = []
        self.busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(f"[b]{self.label}[/] · {escape(item_path(self.memory))}")
            yield Input(placeholder="What should change?", id="ask")
            yield Input(id="index-line")
            yield Static(id="state")
            with VerticalScroll(id="diff-scroll"):
                yield Static(id="diff")
            yield Footer()

    def on_mount(self) -> None:
        self.query_one("#index-line").display = False
        if self.proposal:
            self.query_one("#ask").display = False
            self.show_diff()
        else:
            self.query_one("#ask", Input).focus()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action in {"accept", "edit", "edit_index"}:
            return self.proposal is not None and not self.busy
        if action == "refine":
            return self.agentic and self.proposal is not None and not self.busy
        return True

    def show_diff(self) -> None:
        assert self.proposal
        self.query_one("#state", Static).update("")
        self.query_one("#diff", Static).update(
            Syntax(
                diff(self.memory, self.proposal),
                "diff",
                theme="ansi_dark",
                word_wrap=True,
            )
        )
        self.set_focus(None)
        self.refresh_bindings()

    @on(Input.Submitted, "#ask")
    def asked(self, event: Input.Submitted) -> None:
        if not event.value.strip():
            return
        self.instructions.append(event.value.strip())
        event.input.value = ""
        event.input.display = False
        self.set_focus(None)
        self.run_amend()

    @work(exclusive=True)
    async def run_amend(self) -> None:
        self.busy = True
        self.refresh_bindings()
        self.query_one("#state", Static).update("[dim]⠋ asking claude…[/]")
        try:
            self.proposal = await self.audit.llm.amend(
                self.memory, self.instructions, self.base, self.audit.harness
            )
        except ClaudeError as e:
            self.instructions.pop()
            self.query_one("#state", Static).update(
                f"[red]amend failed:[/] {escape(str(e))}"
            )
            self.query_one("#ask", Input).display = True
            self.query_one("#ask", Input).focus()
            return
        finally:
            self.busy = False
        self.show_diff()

    @on(Input.Submitted, "#index-line")
    def index_edited(self, event: Input.Submitted) -> None:
        assert self.proposal
        entry = IndexEntry.parse(event.value)
        if not entry or entry.file != self.memory.path.name:
            self.notify(
                f"Use the form: - [Title]({self.memory.path.name}) — hook",
                severity="error",
            )
            return
        self.proposal = Proposal(self.proposal.text, entry)
        event.input.display = False
        self.show_diff()

    def action_accept(self) -> None:
        self.dismiss(self.proposal)

    def action_discard(self) -> None:
        self.dismiss(None)

    def action_refine(self) -> None:
        ask = self.query_one("#ask", Input)
        ask.placeholder = "What else should change?"
        ask.display = True
        ask.focus()

    def action_edit(self) -> None:
        assert self.proposal
        text = open_in_editor(self.app, self.proposal.text)
        self.proposal = Proposal(text, self.proposal.entry)
        self.show_diff()

    def action_edit_index(self) -> None:
        assert self.proposal
        line = self.query_one("#index-line", Input)
        line.value = self.proposal.entry.render()
        line.display = True
        line.focus()


# --- summary screen ---------------------------------------------------------------


class SummaryScreen(AuditScreen, Screen):
    BINDINGS: ClassVar = [
        Binding("enter", "apply", "apply"),
        Binding("b,escape", "back", "back to review"),
        Binding("q", "quit_unsaved", "quit without saving"),
    ]

    def compose(self) -> ComposeResult:
        audit = self.audit
        tally = audit.tally()
        counts = " · ".join(
            f"[dim]{n} {label}[/]" if label in UNDECIDED else f"[b]{n}[/] {label}"
            for label, n in tally.items()
        )
        lines = ["[b]Review summary[/]", f"  {counts or '[dim]nothing reviewed[/]'}"]
        flagged = sum(
            d.kind == "keep"
            and isinstance(v := audit.verdicts.get(key_path(d.item)), Verdict)
            and v.verdict in ("outdated", "wrong")
            for d in audit.decisions.values()
        )
        if flagged:
            lines.append(
                f"  [yellow]⚠ {flagged} kept {plural(flagged, 'memory', 'memories')}"
                " flagged outdated or wrong by verify[/]"
            )
        changes = audit.pending()
        if changes:
            lines += ["", f"[b]Changes to write ({len(changes)})[/]"]
            project = None
            for d in changes:
                if d.item.project is not project:
                    project = d.item.project
                    lines += ["", f"  [b]{escape(project.name)}[/]"]
                lines.append(
                    f"    {self._badge(d.item)} {d.label:<14} {self._title(d)}"
                )
        elif "keep" in tally:
            lines += [
                "",
                "[dim]Nothing to write; enter marks kept memories as reviewed and exits.[/]",
            ]
        else:
            lines += ["", "[dim]Nothing to write; enter exits.[/]"]
        yield VerticalScroll(Static("\n".join(lines)))
        yield Footer()

    def _badge(self, item: Item) -> str:
        verdict = self.audit.verdicts.get(key_path(item))
        if not isinstance(verdict, Verdict):
            return " "
        icon, color = VERDICT_STYLE[verdict.verdict]
        return f"[{color}]{icon}[/]"

    def _title(self, d: Decision) -> str:
        if isinstance(d.item, Dangling):
            return f"{escape(d.item.entry.title)} [dim](file missing)[/]"
        title = escape(d.item.title)
        if d.proposal and d.proposal.entry.title != d.item.title:
            title += f" [dim]→[/] {escape(d.proposal.entry.title)}"
        return title

    def action_apply(self) -> None:
        changes = self.audit.pending()
        actions = [
            CommitAction(d.item, d.kind, d.label, d.proposal)
            for d in self.audit.decisions.values()
        ]
        self.audit.db.commit(actions)
        self.app.exit(exit_message(changes, self.audit.tally()))

    def action_back(self) -> None:
        self.app.pop_screen()

    def action_quit_unsaved(self) -> None:
        self.app.exit("Quit without saving.")


def plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def key_path(item: Item) -> Path | None:
    return item.path if isinstance(item, Memory) else None


def exit_message(changes: list[Decision], tally: dict[str, int]) -> str:
    """One line for the terminal scrollback, since the summary screen goes away."""
    breakdown = ", ".join(
        f"{n} {label}" for label, n in tally.items() if label in LABEL_ORDER[1:]
    )
    head = (
        f"Applied {len(changes)} {plural(len(changes), 'change', 'changes')} ({breakdown})."
        if changes
        else "Nothing changed."
    )
    rest = [
        text
        for label, text in (
            ("keep", f"kept {tally.get('keep')}"),
            ("skipped", f"skipped {tally.get('skipped')}"),
            ("not reached", f"{tally.get('not reached')} not reached"),
        )
        if label in tally
    ]
    return f"{head} {', '.join(rest).capitalize()}." if rest else head


# --- app --------------------------------------------------------------------------


class Menage(App[str]):
    CSS = """
    #title { padding: 1 1 0 1; }
    #workspace { height: 1fr; margin-top: 1; }
    #sidebar { width: 32; border-right: solid $panel; padding: 0 1; }
    #sidebar-header { padding: 0 0 1 1; }
    #scope-list { height: 1fr; border: none; background: $background; }
    #main-pane { width: 1fr; padding: 0 1; }
    #list-header { height: auto; padding: 0 1 1 1; }
    #scope-title { width: 1fr; }
    #order-label { width: auto; }
    #filter-input { margin: 0 0 1 0; }
    #memory-list { height: 1fr; border: none; background: $background; }
    #preview { height: 1fr; min-height: 7; border-top: solid $primary; padding: 1 1 0 1; }
    #preview-header { margin-bottom: 1; }
    #status { padding: 0 1; background: $boost; }
    #card { height: 1fr; padding: 1 2; }
    #banner { margin: 1 0 0 0; }
    #verify { height: auto; margin-top: 2; padding: 1 2; border: round $primary; border-title-style: bold; background: $surface; }
    #verify.-accurate { border: round $success; }
    #verify.-outdated { border: round $warning; }
    #verify.-wrong { border: round $error; }
    #verify.-unknown { border: round $accent; }
    #fix-cta { width: auto; margin-top: 1; padding: 0 1; background: $warning 25%; color: $text; }
    #fix-cta:hover { background: $warning 45%; }
    ProposalScreen { align: center middle; }
    #dialog { width: 90%; height: 85%; border: thick $primary; background: $surface; padding: 1; }
    #state { height: auto; }
    #diff-scroll { height: 1fr; }
    """

    def __init__(
        self,
        db: Database,
        projects: list[Project],
        harness: Harness,
        preverify: bool,
        verify_cache_ttl: timedelta = timedelta(hours=6),
        review_cooldown: timedelta = timedelta(days=7),
        llm_client: LLM | None = None,
    ) -> None:
        super().__init__()
        self.db = db
        self.projects = projects
        self.harness = harness
        self.preverify = preverify
        self.verify_cache_ttl = verify_cache_ttl
        self.review_cooldown = review_cooldown
        self.llm: LLM = llm_client or ClaudeLLM()
        self.items: list[Item] = []
        # Decisions and skips cover the whole session, not just the current queue:
        # going home and starting another review keeps what was staged before.
        self.decisions: dict[tuple, Decision] = {}
        self.skipped: set[tuple] = set()
        self.verdicts: dict[
            Path, Verdict | Exception | Literal["queued", "running"]
        ] = {}
        self.reviewed: dict[Path, datetime] = {}
        for project in projects:
            for memory in project.memories:
                if cached := self.db.get_verdict(memory, harness, verify_cache_ttl):
                    self.verdicts[memory.path] = cached
                if reviewed_at := self.db.get_reviewed(memory, review_cooldown):
                    self.reviewed[memory.path] = reviewed_at
        self.verify_started: dict[Path, float] = {}
        self.verify_slots = asyncio.Semaphore(VERIFY_CONCURRENCY)

    def on_mount(self) -> None:
        self.push_screen(StartScreen())

    def pending(self) -> list[Decision]:
        """Staged changes, grouped by project in sidebar order."""
        order = {p.dir: n for n, p in enumerate(self.projects)}
        changes = [d for d in self.decisions.values() if d.kind != "keep"]
        return sorted(changes, key=lambda d: order[d.item.project.dir])

    def tally(self) -> dict[str, int]:
        """Count of each decision label, then skipped and not reached, zeros left out."""
        counts: dict[str, int] = {}
        for d in self.decisions.values():
            counts[d.label] = counts.get(d.label, 0) + 1
        result = {label: counts[label] for label in LABEL_ORDER if label in counts}
        result["skipped"] = len(self.skipped)
        result["not reached"] = sum(
            key(i) not in self.decisions and key(i) not in self.skipped
            for i in self.items
        )
        return {label: n for label, n in result.items() if n}

    def start_verify(self, memory: Memory, force: bool = False) -> None:
        if self.verdicts.get(memory.path) in ("queued", "running"):
            return
        if memory.path in self.verdicts and not force:
            return
        self.verdicts[memory.path] = "queued"
        self.refresh_verify()
        self.run_worker(self.verify(memory), group="verify")

    async def verify(self, memory: Memory) -> None:
        async with self.verify_slots:
            self.verdicts[memory.path] = "running"
            self.verify_started[memory.path] = time.monotonic()
            self.refresh_verify()
            try:
                verdict = await self.llm.verify(memory, self.harness)
                self.verdicts[memory.path] = verdict
                if self.verify_cache_ttl > timedelta(0):
                    self.db.put_verdict(memory, self.harness, verdict)
            except ClaudeError as e:
                self.verdicts[memory.path] = e
            finally:
                self.verify_started.pop(memory.path, None)
        self.refresh_verify()

    def refresh_verify(self) -> None:
        for screen in self.screen_stack:
            if isinstance(screen, ReviewScreen):
                screen.refresh_verify()
