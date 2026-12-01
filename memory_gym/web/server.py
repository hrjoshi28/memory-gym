"""FastAPI server for the MemoryGym Interactive Laboratory.

Run via:
    uvicorn memory_gym.web.server:app --host 127.0.0.1 --port 8765
or:
    python -m memory_gym.web.server
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

WEB_DIR = Path(__file__).resolve().parent
RESULTS_PATH = WEB_DIR.parent / "results" / "benchmark_results.json"

app = FastAPI(
    title="MemoryGym Laboratory",
    description="Interactive mathematical laboratory and empirical benchmark dashboard for MemoryGym.",
)


def _sanitize_json(obj: Any) -> Any:
    """Replace any non-finite floats with None so JSON serialization never fails."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page laboratory interface."""
    return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/styles.css")
def serve_styles() -> FileResponse:
    """Serve the stylesheet."""
    return FileResponse(WEB_DIR / "styles.css", media_type="text/css; charset=utf-8")


@app.get("/app.js")
def serve_script() -> FileResponse:
    """Serve the client-side interactive application script."""
    return FileResponse(
        WEB_DIR / "app.js",
        media_type="application/javascript; charset=utf-8",
    )


@app.get("/api/health")
def api_health() -> JSONResponse:
    """Health check endpoint reporting whether benchmark results exist."""
    has_results = RESULTS_PATH.is_file() and RESULTS_PATH.stat().st_size > 0
    return JSONResponse({"status": "ok", "has_results": has_results})


@app.get("/api/results")
def api_results() -> JSONResponse:
    """Return benchmark_results.json if available, else a pending status payload."""
    if not RESULTS_PATH.is_file():
        return JSONResponse({"status": "pending", "data": None})
    try:
        raw_text = RESULTS_PATH.read_text(encoding="utf-8")
        if not raw_text.strip():
            return JSONResponse({"status": "pending", "data": None})
        data = json.loads(raw_text)
        return JSONResponse({"status": "ready", "data": _sanitize_json(data)})
    except (OSError, json.JSONDecodeError) as exc:
        return JSONResponse(
            {"status": "pending", "data": None, "detail": f"Results unreadable: {exc}"}
        )


def main() -> None:
    import uvicorn

    uvicorn.run(
        "memory_gym.web.server:app",
        host="127.0.0.1",
        port=8765,
        reload=False,
    )


if __name__ == "__main__":
    main()
