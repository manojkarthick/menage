"""Reading and writing Claude Code's auto memory on disk.

Each project keeps its memory in ``<root>/<encoded-cwd>/memory/``: one markdown file
per memory, with YAML frontmatter, and a ``MEMORY.md`` index that Claude Code loads at
session start. A memory file that the index doesn't link to is never loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

INDEX_FILE = "MEMORY.md"

# Claude Code writes index entries as "- [Title](file.md) — hook".
INDEX_LINE = re.compile(
    r"^- \[(?P<title>.+?)\]\((?P<file>[^)\s]+)\)(?:\s+[—–-]\s+(?P<hook>.*))?$"
)
FRONTMATTER = re.compile(r"\A---\n(?P<fm>.*?)\n---\n", re.DOTALL)


@dataclass
class IndexEntry:
    title: str
    file: str
    hook: str

    def render(self) -> str:
        line = f"- [{self.title}]({self.file})"
        return f"{line} — {self.hook}" if self.hook else line

    @classmethod
    def parse(cls, line: str) -> IndexEntry | None:
        m = INDEX_LINE.match(line.strip())
        if not m:
            return None
        return cls(m["title"], m["file"], (m["hook"] or "").strip())


@dataclass
class Project:
    dir: Path
    cwd: Path | None
    memories: list[Memory] = field(default_factory=list)
    dangling: list[Dangling] = field(default_factory=list)

    @property
    def memory_dir(self) -> Path:
        return self.dir / "memory"

    @property
    def name(self) -> str:
        return self.cwd.name if self.cwd else self.dir.name

    @property
    def issues(self) -> int:
        return len(self.dangling) + sum(m.entry is None for m in self.memories)


@dataclass
class Memory:
    project: Project
    path: Path
    text: str
    # None when MEMORY.md doesn't link to this file (an orphan).
    entry: IndexEntry | None

    @property
    def meta(self) -> dict:
        return parse_meta(self.text)

    @property
    def body(self) -> str:
        return FRONTMATTER.sub("", self.text, count=1).strip()

    @property
    def title(self) -> str:
        return self.entry.title if self.entry else self.meta.get("name", self.path.stem)

    @property
    def hook(self) -> str:
        return self.entry.hook if self.entry else self.meta.get("description", "")

    @property
    def type(self) -> str:
        meta = self.meta
        nested = meta.get("metadata")
        if isinstance(nested, dict) and "type" in nested:
            return nested["type"]
        return meta.get("type", "?")

    @property
    def modified(self) -> datetime:
        nested = self.meta.get("metadata")
        if isinstance(nested, dict) and "modified" in nested:
            try:
                return datetime.fromisoformat(nested["modified"])
            except ValueError:
                pass
        return datetime.fromtimestamp(self.path.stat().st_mtime, UTC)

    def default_entry(self) -> IndexEntry:
        return self.entry or IndexEntry(self.title, self.path.name, self.hook)


def content_hash(memory: Memory) -> str:
    entry = memory.default_entry()
    h = hashlib.sha256()
    h.update(entry.title.encode())
    h.update(b"\0")
    h.update(entry.hook.encode())
    h.update(b"\0")
    h.update(memory.text.encode())
    return h.hexdigest()


def parse_meta(text: str) -> dict:
    m = FRONTMATTER.match(text)
    if not m:
        return {}
    try:
        # BaseLoader keeps every value a string, so timestamps aren't reparsed.
        data = yaml.load(m["fm"], Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


@dataclass
class Dangling:
    """A MEMORY.md line that links to a file that doesn't exist."""

    project: Project
    entry: IndexEntry


def default_root() -> Path:
    return (
        Path(os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")).expanduser() / "projects"
    )


def decode_dir_name(name: str) -> Path | None:
    """Find the existing directory a project folder name encodes.

    The encoding turns "/" and "." into "-", so "-Users-me-code-my-app" could be
    /Users/me/code/my-app or /Users/me/code/my/app. Walk the filesystem, trying the
    longest segment that exists first.
    """
    parts = name.removeprefix("-").split("-")

    def walk(base: Path, i: int) -> Path | None:
        if i == len(parts):
            return base
        for j in range(len(parts), i, -1):
            segment = "-".join(parts[i:j])
            # An empty part means "-" came from a "." that started a name (".claude").
            if segment.startswith("-"):
                segment = "." + segment[1:]
            path = base / segment
            if segment and path.is_dir() and (found := walk(path, j)):
                return found
        return None

    return walk(Path("/"), 0)


def project_cwd(project_dir: Path) -> Path | None:
    # Prefer the cwd a transcript records; every transcript in the folder shares one.
    # Transcripts are cleaned up after cleanupPeriodDays while memory stays, so fall
    # back to decoding the folder name.
    transcripts = sorted(
        project_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for transcript in transcripts:
        with transcript.open() as f:
            for _, line in zip(range(50), f):
                try:
                    cwd = json.loads(line).get("cwd")
                except json.JSONDecodeError:
                    continue
                if cwd:
                    path = Path(cwd)
                    return path if path.is_dir() else None
    return decode_dir_name(project_dir.name)


def load_project(project_dir: Path, cached_cwd: Path | None = None) -> Project | None:
    memory_dir = project_dir / "memory"
    files = sorted(p for p in memory_dir.glob("*.md") if p.name != INDEX_FILE)
    index_path = memory_dir / INDEX_FILE
    index_lines = index_path.read_text().splitlines() if index_path.exists() else []
    entries = [e for e in map(IndexEntry.parse, index_lines) if e]
    if not files and not entries:
        return None

    cwd = (
        cached_cwd
        if cached_cwd is not None and cached_cwd.is_dir()
        else project_cwd(project_dir)
    )
    project = Project(project_dir, cwd)
    by_file = {e.file: e for e in entries}
    for path in files:
        project.memories.append(
            Memory(project, path, path.read_text(), by_file.get(path.name))
        )
    existing = {p.name for p in files}
    project.dangling = [Dangling(project, e) for e in entries if e.file not in existing]
    return project


def discover(root: Path, cached_cwds: dict[Path, Path] | None = None) -> list[Project]:
    cwds = cached_cwds or {}
    projects = (
        load_project(d, cwds.get(d.resolve()))
        for d in sorted(root.iterdir())
        if (d / "memory").is_dir()
    )
    return [p for p in projects if p]


def with_description(text: str, description: str) -> str:
    """Return the memory file text with its frontmatter description replaced."""
    if (
        Memory(Project(Path(), None), Path(), text, None).meta.get("description")
        == description
    ):
        return text  # keep its original quoting
    line = yaml.safe_dump(
        {"description": description}, allow_unicode=True, width=10_000
    ).strip()
    m = FRONTMATTER.match(text)
    if not m:
        return f"---\n{line}\n---\n\n{text}"
    fm = m["fm"]
    if re.search(r"^description:.*$", fm, flags=re.MULTILINE):
        fm = re.sub(
            r"^description:.*$", lambda _: line, fm, count=1, flags=re.MULTILINE
        )
    else:
        fm = f"{fm}\n{line}"
    return f"---\n{fm}\n---\n" + text[m.end() :]


def build_text(original: str, description: str, body: str) -> str:
    head = with_description(original, description)
    m = FRONTMATTER.match(head)
    assert m
    return head[: m.end()] + "\n" + body.strip() + "\n"


def touch_modified(text: str) -> str:
    now = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return re.sub(
        r"^(\s+modified:).*$",
        lambda m: f"{m[1]} {now}",
        text,
        count=1,
        flags=re.MULTILINE,
    )


# --- applying changes ---------------------------------------------------------------


@dataclass
class Change:
    kind: str  # "delete" | "rewrite" | "unindex"
    project: Project
    file: str
    text: str | None = None
    entry: IndexEntry | None = None


def apply(changes: list[Change]) -> dict[Path, str]:
    """Apply staged changes to disk. Returns rewritten file paths mapped to their written text."""
    by_project: dict[Path, list[Change]] = {}
    for c in changes:
        by_project.setdefault(c.project.memory_dir, []).append(c)

    rewritten: dict[Path, str] = {}
    for memory_dir, project_changes in by_project.items():
        index_path = memory_dir / INDEX_FILE
        # Re-read the index now and edit lines by the file they link to, so lines a
        # Claude session added since the tool started are kept.
        lines = index_path.read_text().splitlines() if index_path.exists() else []
        for c in project_changes:
            others = [
                ln
                for ln in lines
                if (e := IndexEntry.parse(ln)) is None or e.file != c.file
            ]
            if c.kind == "delete":
                (memory_dir / c.file).unlink(missing_ok=True)
                lines = others
            elif c.kind == "unindex":
                lines = others
            elif c.kind == "rewrite":
                assert c.text is not None and c.entry is not None
                target = memory_dir / c.file
                text = touch_modified(c.text)
                target.write_text(text)
                rewritten[target] = text
                if len(others) == len(lines):
                    lines.append(c.entry.render())
                else:
                    lines = [
                        c.entry.render()
                        if (e := IndexEntry.parse(ln)) and e.file == c.file
                        else ln
                        for ln in lines
                    ]
        index_path.write_text("\n".join(lines) + "\n" if lines else "")
    return rewritten
