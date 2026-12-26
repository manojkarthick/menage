"""Amend and verify memories by running ``claude -p`` with structured output."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol

from .store import IndexEntry, Memory, build_text

ENTRY_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "description": "Short title for the MEMORY.md index line",
        },
        "hook": {
            "type": "string",
            "description": "One-line summary for the MEMORY.md index line",
        },
        "description": {"type": "string", "description": "Frontmatter description"},
        "body": {"type": "string", "description": "Markdown body, without frontmatter"},
    },
    "required": ["title", "hook", "description", "body"],
}

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"enum": ["accurate", "outdated", "wrong", "unknown"]},
        "summary": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "suggestion": ENTRY_SCHEMA,
    },
    "required": ["verdict", "summary", "evidence"],
}

# What the verifier may do without a prompt. Anything else is denied, because -p has
# no one to approve a permission prompt. Bare Read/Grep/Glob also allow paths outside
# the repo, which memories often mention (worktrees, notes).
VERIFY_ALLOWED = [
    "Read",
    "Grep",
    "Glob",
    *(
        f"Bash(git {c}:*)"
        for c in [
            "log",
            "show",
            "status",
            "branch",
            "diff",
            "remote",
            "tag",
            "rev-parse",
            "ls-files",
            "worktree list",
        ]
    ),
    *(
        f"Bash(gh {c}:*)"
        for c in [
            "issue view",
            "issue list",
            "pr view",
            "pr list",
            "pr checks",
            "repo view",
            "release list",
        ]
    ),
    *(f"Bash({c}:*)" for c in ["ls", "head", "tail", "wc"]),
]

ENTRY_CONTEXT = """\
Current index title: {title}
Current index hook: {hook}
Current file:
<memory>
{text}
</memory>"""

AMEND_PROMPT = """\
You are editing one entry of Claude Code's auto memory. An entry is a markdown file with \
YAML frontmatter, plus a line in the MEMORY.md index made of a short title and a one-line hook.

Apply the requested changes. Keep the entry's style and structure (for example its \
**Why:** and **How to apply:** sections) and change only what the requests need. Keep \
absolute dates. Return the title, hook, frontmatter description and body (the markdown \
after the frontmatter).

{context}

Requested changes, in order:
{instructions}"""

VERIFY_PROMPT = """\
You are auditing one entry of Claude Code's auto memory for the project in the current \
directory. Today is {today}. Decide whether the entry is still accurate.

- Check facts about code, branches, files, issues and setup against the repository: read \
files, search, and use read-only git and gh commands. Don't modify anything. Commands \
run without approval only when they are plain: no pipes, `cd`, `&&` or `git -C`; the \
current directory is the repository.
- Entries that record the user's preferences or decisions can't be proven from code. Only \
check that nothing contradicts them; if nothing bears on them, the verdict is "unknown".
- A dated plan ("hold until <date>") is outdated once the date has passed and the \
repository shows the work moved on.
- Verdicts: "accurate" if the evidence supports it; "outdated" if it was true but is now \
partly or fully stale; "wrong" if the evidence contradicts it.
- If the entry is outdated or wrong and a corrected version is still worth keeping, \
return it as suggestion, keeping the entry's style and changing only what is needed. If \
it should be deleted instead, say so in the summary and leave out suggestion.
- Keep the summary to one or two sentences. Each evidence item is short and cites a file \
path, commit or command.
{no_repo}
{context}"""

NO_REPO = """\
- The project's directory could not be found, so you can't see the repository. Judge only \
from the entry and today's date."""


@dataclass(frozen=True)
class Harness:
    """Model and effort for ``claude -p``; None leaves Claude Code's default."""

    model: str | None = None
    effort: str | None = None

    def args(self) -> list[str]:
        args = []
        if self.model:
            args += ["--model", self.model]
        if self.effort:
            args += ["--effort", self.effort]
        return args


class ClaudeError(Exception):
    pass


class LLM(Protocol):
    async def verify(self, memory: Memory, harness: Harness) -> Verdict: ...

    async def amend(
        self,
        memory: Memory,
        instructions: list[str],
        base: Proposal | None,
        harness: Harness,
    ) -> Proposal: ...


class ClaudeLLM:
    async def verify(self, memory: Memory, harness: Harness) -> Verdict:
        return await verify(memory, harness)

    async def amend(
        self,
        memory: Memory,
        instructions: list[str],
        base: Proposal | None,
        harness: Harness,
    ) -> Proposal:
        return await amend(memory, instructions, base, harness)


@dataclass
class Proposal:
    text: str
    entry: IndexEntry


@dataclass
class Verdict:
    verdict: str
    summary: str
    evidence: list[str]
    suggestion: Proposal | None
    verified_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def _context(memory: Memory, proposal: Proposal | None = None) -> str:
    entry = proposal.entry if proposal else memory.default_entry()
    text = proposal.text if proposal else memory.text
    return ENTRY_CONTEXT.format(title=entry.title, hook=entry.hook, text=text)


def _proposal(memory: Memory, base_text: str, out: dict) -> Proposal:
    return Proposal(
        build_text(base_text, out["description"], out["body"]),
        IndexEntry(out["title"], memory.path.name, out["hook"]),
    )


async def _claude(
    prompt: str, schema: dict, cwd: Path, tools: list[str], harness: Harness
) -> dict:
    args = [
        "claude", "-p",
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
        "--no-session-persistence",
        # Skip user settings: their hooks and permission rules shouldn't apply here.
        "--setting-sources", "",
        "--permission-mode", "default",
        "--tools", ",".join(tools),
    ]  # fmt: skip
    if "Bash" in tools:
        args.append("--allowedTools=" + ",".join(VERIFY_ALLOWED))
    args += harness.args()
    # Keep the audit session from loading the memory it is judging, or writing new memory.
    env = {**os.environ, "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    try:
        proc = await asyncio.create_subprocess_exec(
            *args, cwd=cwd, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
    except OSError as e:
        raise ClaudeError(f"couldn't run claude: {e}") from e
    try:
        out, err = await proc.communicate(prompt.encode())
    except asyncio.CancelledError:
        # Cancelling communicate() leaves the child running; quitting the app shouldn't.
        proc.kill()
        raise
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        raise ClaudeError(
            err.decode().strip() or out.decode().strip() or f"exit {proc.returncode}"
        )
    if data.get("is_error") or "structured_output" not in data:
        raise ClaudeError(
            str(data.get("result") or data.get("subtype") or "no structured output")
        )
    return data["structured_output"]


async def amend(
    memory: Memory, instructions: list[str], base: Proposal | None, harness: Harness
) -> Proposal:
    prompt = AMEND_PROMPT.format(
        context=_context(memory, base),
        instructions="\n".join(f"{i}. {s}" for i, s in enumerate(instructions, 1)),
    )
    cwd = memory.project.cwd or Path.home()
    out = await _claude(prompt, ENTRY_SCHEMA, cwd, [], harness)
    return _proposal(memory, base.text if base else memory.text, out)


async def verify(memory: Memory, harness: Harness) -> Verdict:
    cwd = memory.project.cwd
    prompt = VERIFY_PROMPT.format(
        today=date.today().isoformat(),
        no_repo="" if cwd else NO_REPO,
        context=_context(memory),
    )
    tools = ["Read", "Grep", "Glob", "Bash"] if cwd else []
    out = await _claude(prompt, VERIFY_SCHEMA, cwd or Path.home(), tools, harness)
    suggestion = out.get("suggestion")
    return Verdict(
        out["verdict"],
        out["summary"],
        out.get("evidence", []),
        _proposal(memory, memory.text, suggestion) if suggestion else None,
    )
