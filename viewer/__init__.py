"""Local, read-only web console for the mlpipeline and ml_zoo artifacts."""

from .app import create_app

__all__ = ["create_app"]
