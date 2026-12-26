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
import os
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from starlette.routing import Mount

from auth import PasswordMiddleware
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

    # Routes match in order and the dashboard's mount matches every path, so
    # the API has to come first. Its small lookup page at "/" is left out,
    # because the dashboard takes the root.
    app = FastAPI(lifespan=lifespan, openapi_url=None)
    app.router.routes.extend(
        route for route in api_app.router.routes if route.path.startswith("/api/")
    )
    app.router.routes.append(Mount("/", app=streamlit_app))
    app.add_middleware(PasswordMiddleware, password=os.environ.get("APP_PASSWORD", ""))
    return app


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
