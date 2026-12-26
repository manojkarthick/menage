# ménage

A terminal UI for auditing, verifying, and pruning Claude Code's auto memory (`~/.claude/projects/*/memory/`).

Claude Code accumulates project memories over time, and they quietly drift: branches get merged, conventions change, files move, or `MEMORY.md` falls out of sync with the files on disk. `ménage` lets you review those memories one at a time, check them against their repositories, and apply cleanups in one batch.

![Home screen with a live preview of the selected API v1 schema freeze memory](https://raw.githubusercontent.com/manojkarthick/menage/main/docs/screenshots/home.png)

## How it works

1. **Pick what to review.** Browse memories across all Claude Code projects, filter and/or sort them, and review either a specific memory, project, a subset or all projects. Recently reviewed entries are skipped during their cooldown window, while still allowing you to re-review. Orphaned and dangling memory files are surfaced alongside regular memories during the review.
2. **Verify against the repo.** While you review, `ménage` can check queued memories in the background or on-demand—against each project's repository. Each check produces a verdict (`accurate`, `outdated`, `wrong`, or `unknown`), cited evidence, and a suggested rewrite when a stale entry is still worth keeping. Verification results can be cached and re-used to skip re-verification on every run.
3. **Decide and edit.** Step through entries one at a time and decide whether to keep or delete them, re-index orphans, or remove dangling links. You can manually edit an entry, accept or refine a suggested fix, or ask Claude to revise an entry using custom instructions. Every edit shows you a diff of the changes before you accept it.
4. **Apply in one batch.** Nothing is written to disk while you review. At the end of a session, the summary screen lists every decision and pending change. Confirm to apply them, or quit without saving.

![Reviewing the proposed diff for the outdated API v1 schema freeze memory and its MEMORY.md entry](https://raw.githubusercontent.com/manojkarthick/menage/main/docs/screenshots/diff.png)

## Installation

```sh
uv tool install menage
```

Or for local development:

```sh
make install                                        # editable install on PATH via uv
```

## Usage

```sh
menage [--root DIR] [--model MODEL] [--effort LEVEL]
```

To try the UI without touching your real memories, run `menage demo` (runs offline against sample fixtures in `/tmp/menage-demo`).

## Settings

Copy [`config.example.toml`](https://github.com/manojkarthick/menage/blob/main/config.example.toml) to `~/.config/menage/config.toml` (or `$XDG_CONFIG_HOME/menage/config.toml`). See [`config.example.toml`](https://github.com/manojkarthick/menage/blob/main/config.example.toml) for all available options and defaults.

## Under the hood

- **Verification** runs `claude -p` in the project directory with read-only tools (`Read`, `Grep`, `Glob`, and plain read-only `git`/`gh`), auto memory disabled, and no user settings or hooks.
- **Agentic edits** run `claude -p` with no tools and structured output.
- **Safe writes:** `MEMORY.md` is re-read right before applying changes, so entries added by concurrent Claude sessions aren't overwritten.
