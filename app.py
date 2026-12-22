"""Localhost-only Flask entrypoint for GlaucoTrust WP1 stub server.

Debug mode is always off and the server binds to 127.0.0.1 only (Master Plan §7).
"""

from __future__ import annotations

from glaucotrust.api.app import create_app

app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
