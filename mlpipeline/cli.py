from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Config, load_config

logger = logging.getLogger("mlpipeline")


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _latest_run_dir(runs_dir: Path) -> Path:
    latest = runs_dir / "LATEST"
    if not latest.exists():
        raise FileNotFoundError(f"No trained model found: {latest} does not exist")
    return Path(latest.read_text(encoding="utf-8").strip())


def resolve_model_path(value: str | None, runs_dir: str | Path = "runs") -> Path:
    if value:
        path = Path(value)
    else:
        path = _latest_run_dir(Path(runs_dir)) / "model.joblib"
    if path.is_dir():
        path = path / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return path


def _load_config_or_defaults(path: str) -> Config:
    candidate = Path(path)
    if candidate.exists():
        return load_config(candidate)
    return Config()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlpipeline", description="End-to-end tabular ML training pipeline"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train", help="tune, train, evaluate, and export a model")
    train_parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")

    predict_parser = sub.add_parser("predict", help="score a CSV file in batch")
    predict_parser.add_argument("--model", default=None, help="model.joblib or run directory")
    predict_parser.add_argument("--input", required=True, help="CSV with feature columns")
    predict_parser.add_argument("--output", default=None, help="output CSV path")

    serve_parser = sub.add_parser("serve", help="start the inference HTTP API")
    serve_parser.add_argument("--model", default=None, help="model.joblib or run directory")
    serve_parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        if args.command == "train":
            from .train import run_training

            cfg = load_config(args.config)
            run_dir = run_training(cfg)
            model_path = resolve_model_path(str(run_dir))
            logger.info("Trained model ready: %s", model_path)
            return 0

        if args.command == "predict":
            from .predict import predict_csv

            cfg = _load_config_or_defaults("configs/default.yaml")
            model_path = resolve_model_path(args.model, cfg.output_dir)
            output = predict_csv(model_path, args.input, args.output)
            logger.info("Predictions written to %s", output)
            return 0

        if args.command == "serve":
            import uvicorn

            from .serve import create_app

            cfg = _load_config_or_defaults(args.config)
            model_path = resolve_model_path(args.model, cfg.output_dir)
            host = args.host or cfg.serve.host
            port = args.port or cfg.serve.port
            logger.info("Serving %s on http://%s:%d", model_path, host, port)
            uvicorn.run(create_app(model_path), host=host, port=port, log_level="info")
            return 0
    except (ValueError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
