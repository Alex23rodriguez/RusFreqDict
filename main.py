"""Entry point for the Russian frequency dictionary API.

Nixpacks runs ``python main.py``, so this file is the container's command.
"""

import argparse

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RusFreqDict server")
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the server on (default: 8000)",
    )

    args = parser.parse_args()

    uvicorn.run(
        "run:app",
        reload=True,
        # Must be 0.0.0.0, not 127.0.0.1: the container's loopback is not
        # reachable from Traefik, which runs as a separate container on the
        # dokploy-network overlay. Binding to 127.0.0.1 here is what makes
        # the public URL return a 502 Bad Gateway.
        host="0.0.0.0",  # if visible from the outside, else 127.0.0.1
        port=args.port,
    )
