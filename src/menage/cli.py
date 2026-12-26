import argparse
from collections.abc import Sequence
from pathlib import Path

from . import config
from .db import Database
from .llm import Harness
from .store import default_root, discover


def _run_demo(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="menage demo",
        description="Run menage against offline demo fixtures in an isolated directory.",
    )
    parser.add_argument(
        "dir",
        nargs="?",
        type=Path,
        default=Path("/tmp/menage-demo"),
        help="demo directory (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    from .app import Menage
    from .demo import prepare_demo

    env = prepare_demo(args.dir, delay=0.4)
    settings = env.config
    harness = Harness(settings.model, settings.effort)
    with Database(env.db_path) as db:
        db.prune_verdicts(settings.verify_cache_ttl)
        message = Menage(
            db,
            env.projects,
            harness,
            settings.preverify,
            settings.verify_cache_ttl,
            settings.review_cooldown,
            llm_client=env.llm,
        ).run()
    if message:
        print(message)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line application."""
    import sys

    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "demo":
        return _run_demo(args_list[1:])

    settings = config.load()

    parser = argparse.ArgumentParser(
        description="Review and prune Claude Code's auto memory.",
        epilog=f"Settings: {config.path()}",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root(),
        help="projects folder (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=settings.model,
        help="model for amend and verify (default: config, else Claude Code's default)",
    )
    parser.add_argument(
        "--effort",
        default=settings.effort,
        help="effort for amend and verify: low, medium, high, xhigh or max "
        "(default: config, else Claude Code's default)",
    )
    args = parser.parse_args(args_list)

    root = args.root.expanduser()
    with Database() as db:
        projects = discover(root, cached_cwds=db.cached_cwds())
        if not projects:
            raise SystemExit(f"No auto memory found under {args.root}")

        db.sync(root, projects)
        db.prune_verdicts(settings.verify_cache_ttl)

        from .app import Menage

        message = Menage(
            db,
            projects,
            Harness(args.model, args.effort),
            settings.preverify,
            settings.verify_cache_ttl,
            settings.review_cooldown,
        ).run()
    if message:
        print(message)
    return 0
