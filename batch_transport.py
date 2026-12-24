"""Fixed-file transport for offline PLE batch inference.

Protocol:
    batch_exchange/request.json
    batch_exchange/response.json

The request and response share a UUID request_id.
Only one request may be active at a time.
"""

import asyncio
import json
import os
import tempfile
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

_DEFAULT_BATCH_DIR = Path(__file__).resolve().parent / "batch_exchange"

BATCH_DIR = Path(
    os.environ.get("PLE_BATCH_DIR", str(_DEFAULT_BATCH_DIR))
).expanduser()

REQUEST_FILE = BATCH_DIR / "request.json"
RESPONSE_FILE = BATCH_DIR / "response.json"

POLL_INTERVAL = float(
    os.environ.get("BATCH_POLL_INTERVAL", "2")
)

REQUEST_TIMEOUT = float(
    os.environ.get("BATCH_REQUEST_TIMEOUT", "21600")
)

PROTOCOL_VERSION = 1

# Fixed-file transport supports one active request.
_submit_lock = asyncio.Lock()


# ---------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------

def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON atomically in the destination directory."""

    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    except Exception:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def _read_json(path: Path) -> dict:
    """Read a JSON object from disk."""

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object in {path}"
        )

    return data


def _remove_stale_response() -> None:
    """Remove a response left by a previous request."""

    try:
        RESPONSE_FILE.unlink()
    except FileNotFoundError:
        pass


# ---------------------------------------------------------
# Main transport interface
# ---------------------------------------------------------

async def submit(
    endpoint: str,
    payload: dict[str, Any],
    timeout: float | None = None,
) -> dict[str, Any]:
    """Submit a request and wait for its matching response.

    Preserves the existing serve.py interface:

        await batch_transport.submit(
            endpoint="chat.completions",
            payload={...},
        )

    Returns:
        The OpenAI-compatible completion object.
    """

    if not isinstance(payload, dict):
        raise TypeError("payload must be a dictionary")

    if not isinstance(endpoint, str) or not endpoint:
        raise ValueError("endpoint must be a non-empty string")

    effective_timeout = (
        REQUEST_TIMEOUT if timeout is None else float(timeout)
    )

    if effective_timeout <= 0:
        raise ValueError("timeout must be greater than zero")

    if POLL_INTERVAL <= 0:
        raise ValueError("BATCH_POLL_INTERVAL must be greater than zero")

    async with _submit_lock:

        # 1. Generate a unique ID for this request.
        request_id = uuid.uuid4().hex

        # 2. Build the complete request envelope.
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request_id,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "endpoint": endpoint,
            "payload": payload,
        }

        # 3. Ensure the exchange directory exists.
        BATCH_DIR.mkdir(parents=True, exist_ok=True)

        # 4. Remove any previous response.
        _remove_stale_response()

        # 5. Write the new request atomically.
        _atomic_write_json(REQUEST_FILE, request)

        print(
            f"[batch_transport] Submitted request: {request_id}",
            flush=True,
        )

        print(
            f"[batch_transport] Request file: {REQUEST_FILE}",
            flush=True,
        )

        # 6. Poll the fixed response file.
        start_time = time.monotonic()

        while True:

            elapsed = time.monotonic() - start_time

            if elapsed >= effective_timeout:
                raise TimeoutError(
                    "Batch inference timed out. "
                    f"request_id={request_id}, "
                    f"timeout={effective_timeout}s"
                )

            if RESPONSE_FILE.is_file():

                try:
                    response = _read_json(RESPONSE_FILE)

                except (
                    json.JSONDecodeError,
                    UnicodeDecodeError,
                ):
                    # The worker may still be writing the response.
                    await asyncio.sleep(POLL_INTERVAL)
                    continue

                # 7. Validate the request ID.
                response_id = response.get("request_id")

                if response_id != request_id:
                    raise RuntimeError(
                        "Batch response request_id mismatch. "
                        f"Expected={request_id}, "
                        f"Received={response_id}"
                    )

                # 8. Handle worker-reported errors.
                if "error" in response:
                    raise RuntimeError(
                        "Batch inference worker returned an error: "
                        f"{response['error']}"
                    )

                # 9. Validate the completion object.
                completion = response.get("completion")

                if not isinstance(completion, dict):
                    raise ValueError(
                        "Invalid batch response: "
                        "missing or invalid completion object"
                    )

                choices = completion.get("choices")

                if not isinstance(choices, list) or not choices:
                    raise ValueError(
                        "Invalid Chat Completions response: "
                        "completion.choices is missing or empty"
                    )

                print(
                    "[batch_transport] Received matching response: "
                    f"{request_id}",
                    flush=True,
                )

                # 10. Return the original completion to serve.py.
                return completion

            await asyncio.sleep(
                min(
                    POLL_INTERVAL,
                    max(0.01, effective_timeout - elapsed),
                )
            )
