"""Entry point: ``python -m viewer``."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="viewer",
        description="Local, read-only workbench for mlpipeline runs and ml_zoo results.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="port (default: 8765)")
    parser.add_argument("--root", type=Path, default=None, help="project root to browse")
    args = parser.parse_args(argv)

    import uvicorn

    from .app import PROJECT_ROOT, create_app

    root = args.root.resolve() if args.root else PROJECT_ROOT
    if not root.is_dir():
        parser.error(f"root does not exist: {root}")

    print(f"ML Workbench: http://{args.host}:{args.port}  (root: {root})")
    uvicorn.run(create_app(root), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
