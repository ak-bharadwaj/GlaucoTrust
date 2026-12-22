"""Flask API package for GlaucoTrust WP1 (localhost-only, debug off)."""

from glaucotrust.api.app import create_app

__all__ = ["create_app"]
