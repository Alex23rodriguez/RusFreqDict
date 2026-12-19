"""Entry point for the Russian frequency dictionary.

Dokploy runs this with ``python main.py``. It serves two things from one
process on one port:

* the **dashboard** at ``/`` -- a Streamlit app
* the **JSON API** under ``/api`` -- the FastAPI service

The dashboard is mounted rather than run as a second process because
Dokploy's Traefik expects a single container on a single port. Streamlit
1.68 ships ``st.App``, an ASGI-compatible wrapper, which is the supported
way to host it inside another ASGI server.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import asynccontextmanager

import uvicorn
from starlette.routing import Mount

from run import app as api_app

PROJECT_DIR = __import__("pathlib").Path(__file__).resolve().parent


def build_app() -> object:
    """The combined app: the dashboard at /, the API under /api."""
    import streamlit as st

    # st.App is the ASGI-compatible Streamlit application. Its lifespan has
    # to be handed to the parent ASGI server, otherwise the Streamlit
    # runtime never starts.
    streamlit_app = st.App(str(PROJECT_DIR / "dashboard" / "app.py"))

    @asynccontextmanager
    async def lifespan(app):
        async with streamlit_app.lifespan()(app):
            yield

    api_app.router.lifespan_context = lifespan

    # The API's own routes live under /api; the dashboard takes the root.
    #
    # The mount has to come *before* the API's own "/" route, because
    # FastAPI matches routes in registration order and the lookup page's
    # "@app.get('/')" would otherwise shadow the dashboard. Moving the
    # route to the end of the router is the other way round; mounting
    # first is simpler.
    api_app.router.routes.insert(0, Mount("/", app=streamlit_app))

    return api_app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RusFreqDict server")
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the server on (default: 8000)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Address to bind to (default: 0.0.0.0)",
    )
    args = parser.parse_args()

    uvicorn.run(
        build_app(),
        host=args.host,
        port=args.port,
        log_level="info",
    )
    sys.exit(0)
