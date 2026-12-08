"""Run the demo app: ``python -m demo.backend [--port 8000] [--preload t5-spider]``.

Serves the API, and the built frontend at / if demo/frontend/dist exists
(build it with ``npm run build`` in demo/frontend).
"""

from __future__ import annotations

import argparse
import logging

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-to-SQL demo app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--preload", metavar="MODEL_ID", action="append", default=[],
        help="load this model (and the ambiguity check) before serving, so the first question is fast",
    )
    parser.add_argument("--preload-dataset", default="spider", choices=["spider", "bird"])
    args = parser.parse_args()

    from demo.backend.app import app, frontend_built

    logger = logging.getLogger("demo")
    for model_id in args.preload:
        logger.info("Preloading %s for %s", model_id, args.preload_dataset)
        app.state.registry.get(model_id, args.preload_dataset)
    if args.preload and app.state.settings.ambiguity.enabled:
        app.state.warm_up_ambiguity()

    where = f"http://{args.host}:{args.port}"
    if frontend_built():
        logger.info("Open %s in your browser", where)
    else:
        logger.info("API at %s/api (frontend not built: run npm run build in demo/frontend)", where)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
